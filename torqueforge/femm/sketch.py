"""FEMM-independent 2D model description: nodes, line segments, circular arcs and block labels.

Primitives can be added freely; :meth:`Sketch.finalize` merges coincident nodes, splits every
segment/arc at nodes lying on it and removes duplicates, so the result can be sent to FEMM
without overlapping or crossing entities.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

Point = tuple[float, float]


@dataclass
class Segment:
    a: Point
    b: Point
    boundary: str = ""
    group: int = 0


@dataclass
class Arc:
    """Counter-clockwise arc around ``center`` from ``a`` to ``b``."""

    a: Point
    b: Point
    center: Point
    max_seg_deg: float = 1.0
    boundary: str = ""
    group: int = 0

    @property
    def radius(self) -> float:
        return math.dist(self.a, self.center)

    @property
    def angle_deg(self) -> float:
        a0 = math.atan2(self.a[1] - self.center[1], self.a[0] - self.center[0])
        a1 = math.atan2(self.b[1] - self.center[1], self.b[0] - self.center[0])
        return math.degrees((a1 - a0) % (2 * math.pi))

    @property
    def midpoint(self) -> Point:
        a0 = math.atan2(self.a[1] - self.center[1], self.a[0] - self.center[0])
        m = a0 + math.radians(self.angle_deg) / 2
        return (self.center[0] + self.radius * math.cos(m), self.center[1] + self.radius * math.sin(m))


@dataclass
class Label:
    x: float
    y: float
    material: str
    mesh_size: float = 0.0  # 0 = FEMM automesh
    magdir: float | str = 0.0  # degrees or a FEMM formula string, e.g. "theta"
    group: int = 0
    circuit: str = ""
    turns: int = 1


@dataclass
class Sketch:
    tol: float = 1e-6
    nodes: list[Point] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    arcs: list[Arc] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    # (polygon, label arguments) of drawn parts: what a region is made of that was cut off from its label (repair)
    parts: list[tuple] = field(default_factory=list)

    # ------------------------------------------------------------------ building
    def node(self, p: Point) -> Point:
        """Return the existing node within ``tol`` of ``p`` or add ``p`` as a new node."""
        for q in self.nodes:
            if abs(q[0] - p[0]) <= self.tol and abs(q[1] - p[1]) <= self.tol:
                return q
        p = (float(p[0]), float(p[1]))
        self.nodes.append(p)
        return p

    def line(self, a: Point, b: Point, boundary: str = "", group: int = 0) -> None:
        a, b = self.node(a), self.node(b)
        if a != b:
            self.segments.append(Segment(a, b, boundary, group))

    def polyline(self, pts: list[Point], group: int = 0, closed: bool = False) -> None:
        for a, b in itertools.pairwise(pts):
            self.line(a, b, group=group)
        if closed:
            self.line(pts[-1], pts[0], group=group)

    def arc(self, center: Point, r: float, th0_deg: float, th1_deg: float, max_seg_deg: float = 1.0,
            boundary: str = "", group: int = 0) -> None:
        """CCW arc from ``th0`` to ``th1`` (degrees); split into pieces of at most 90°."""
        span = th1_deg - th0_deg
        if span <= 0:
            raise ValueError("Arc end angle must be larger than its start angle.")
        n = max(1, math.ceil(span / 90.0 - 1e-9))
        ths = np.linspace(th0_deg, th1_deg, n + 1)
        for t0, t1 in itertools.pairwise(ths):
            a = self.node(_polar(center, r, t0))
            b = self.node(_polar(center, r, t1))
            self.arcs.append(Arc(a, b, center, max_seg_deg, boundary, group))

    def label(self, x: float, y: float, material: str, **kw) -> None:
        self.labels.append(Label(x, y, material, **kw))

    # ------------------------------------------------------------------ cleanup
    def finalize(self) -> Sketch:
        """Split segments/arcs at nodes on them and drop duplicates (idempotent)."""
        pts = np.array(self.nodes)
        segs: dict[frozenset, Segment] = {}
        for s in self.segments:
            for piece in self._split_segment(s, pts):
                key = frozenset((piece.a, piece.b))
                old = segs.get(key)
                if old is None or (piece.boundary and not old.boundary):
                    segs[key] = piece
        arcs: dict[tuple, Arc] = {}
        for c in self.arcs:
            for piece in self._split_arc(c, pts):
                key = (piece.a, piece.b, _round_pt(piece.center))
                old = arcs.get(key)
                if old is None or (piece.boundary and not old.boundary) or piece.max_seg_deg < old.max_seg_deg:
                    arcs[key] = piece
        self.segments = list(segs.values())
        self.arcs = list(arcs.values())
        return self

    def _split_segment(self, s: Segment, pts: np.ndarray) -> list[Segment]:
        a, b = np.array(s.a), np.array(s.b)
        d = b - a
        length2 = float(d @ d)
        t = ((pts - a) @ d) / length2
        foot = a + np.outer(t, d)
        on = (np.linalg.norm(pts - foot, axis=1) <= self.tol) & (t > 1e-9) & (t < 1 - 1e-9)
        if not on.any():
            return [s]
        inner = sorted((float(ti), tuple(p)) for ti, p in zip(t[on], pts[on], strict=True))
        chain = [s.a, *(p for _, p in inner), s.b]
        return [Segment(p, q, s.boundary, s.group) for p, q in itertools.pairwise(chain)]

    def _split_arc(self, c: Arc, pts: np.ndarray) -> list[Arc]:
        ctr = np.array(c.center)
        r = c.radius
        rel = pts - ctr
        dist = np.hypot(rel[:, 0], rel[:, 1])
        a0 = math.atan2(c.a[1] - c.center[1], c.a[0] - c.center[0])
        span = math.radians(c.angle_deg)
        ang = (np.arctan2(rel[:, 1], rel[:, 0]) - a0) % (2 * math.pi)
        eps = self.tol / max(r, 1e-12)
        on = (np.abs(dist - r) <= self.tol) & (ang > eps) & (ang < span - eps)
        if not on.any():
            return [c]
        inner = sorted((float(x), tuple(p)) for x, p in zip(ang[on], pts[on], strict=True))
        chain = [c.a, *(p for _, p in inner), c.b]
        return [Arc(p, q, c.center, c.max_seg_deg, c.boundary, c.group) for p, q in itertools.pairwise(chain)]

    # ------------------------------------------------------------------ checks
    def faces(self, arc_step_deg: float = 0.5) -> list:
        """The closed regions the segments and arcs form (shapely polygons, arcs as polylines)."""
        from shapely.geometry import LineString
        from shapely.ops import polygonize, unary_union

        lines = [LineString([s.a, s.b]) for s in self.segments]
        for a in self.arcs:
            n = max(2, math.ceil(a.angle_deg / arc_step_deg))
            a0 = math.atan2(a.a[1] - a.center[1], a.a[0] - a.center[0])
            ts = a0 + np.radians(np.linspace(0.0, a.angle_deg, n + 1))
            pts = [(a.center[0] + a.radius * math.cos(t), a.center[1] + a.radius * math.sin(t)) for t in ts]
            pts[0], pts[-1] = a.a, a.b
            lines.append(LineString(pts))
        return list(polygonize(unary_union(lines)))

    def unlabeled_faces(self, arc_step_deg: float = 0.5) -> list:
        """Closed regions that contain no block label yet."""
        from shapely.geometry import Point as ShPoint

        faces = self.faces(arc_step_deg)
        hit = [False] * len(faces)
        for lb in self.labels:
            inside = [i for i, f in enumerate(faces) if f.contains(ShPoint(lb.x, lb.y))]
            if inside:
                hit[min(inside, key=lambda i: faces[i].area)] = True
        return [f for f, h in zip(faces, hit, strict=True) if not h and f.area >= 1e-6]

    def repair(self) -> bool:
        """Regions without a label (:meth:`region_report`): hair-thin ones are joined to their neighbour, a piece cut
        off from the rest of its part (a neck of no width) gets the label of that part. True: something changed."""
        changed = self.merge_slivers() > 0
        for f in self.unlabeled_faces():
            p = f.representative_point()
            for poly, kw in self.parts:
                if poly.contains(p):
                    self.label(p.x, p.y, **kw)
                    changed = True
                    break
        return changed

    def merge_slivers(self, max_area: float = 0.05, max_width: float = 0.02) -> int:
        """Join every hair-thin closed region without a label (area [mm²] and mean width 2·A/L [mm] below the limits:
        left between edges that all but coincide) to its neighbour, by removing the longest edge the two share. The
        number of regions joined. Call after :meth:`finalize`."""
        merged = 0
        for _ in range(50):  # (one at a time: two slivers can share an edge)
            for f in self.unlabeled_faces():
                if f.area < max_area and 2.0 * f.area / f.length < max_width and self._open_sliver(f):
                    merged += 1
                    break
            else:
                break
        return merged

    def _open_sliver(self, face) -> bool:
        key = lambda p: (round(p[0], 8), round(p[1], 8))
        ring = [key(p) for p in face.exterior.coords]
        sides = {frozenset(e) for e in itertools.pairwise(ring)}
        edges = [s for s in self.segments if not s.boundary and frozenset((key(s.a), key(s.b))) in sides]
        # an edge between two regions: its removal joins them (one on the outside of the model has no other side)
        inner = [s for s in edges if sum(g.covers(_midpoint(s)) or g.distance(_midpoint(s)) < 1e-9
                                         for g in self.faces()) > 1]
        if not inner:
            return False
        longest = max(inner, key=lambda s: math.dist(s.a, s.b))
        self.segments = [s for s in self.segments if s is not longest]
        return True

    def region_report(self, arc_step_deg: float = 0.5) -> list[str]:
        """Problems that would make FEMM fail: closed regions without a block label, regions with
        several labels, labels outside every closed region. Empty list = topology OK."""
        from shapely.geometry import Point as ShPoint

        faces = self.faces(arc_step_deg)
        counts = [0] * len(faces)
        problems = []
        for lb in self.labels:
            hit = [i for i, f in enumerate(faces) if f.contains(ShPoint(lb.x, lb.y))]
            if not hit:
                problems.append(f"label '{lb.material}' at ({lb.x:.2f}, {lb.y:.2f}) is not inside a closed region")
            else:
                counts[min(hit, key=lambda i: faces[i].area)] += 1
        for f, c in zip(faces, counts, strict=True):
            if f.area < 1e-6:
                continue
            p = f.representative_point()
            if c == 0:
                problems.append(f"region without label near ({p.x:.2f}, {p.y:.2f}), area {f.area:.3f} mm²")
            elif c > 1:
                problems.append(f"region with {c} labels near ({p.x:.2f}, {p.y:.2f})")
        return problems

    # ------------------------------------------------------------------ boundaries
    def _weld(self, short: Segment) -> None:
        """Make the two ends of a segment of (almost) no length one node."""
        keep, gone = short.a, short.b
        self.segments = [s for s in self.segments if s is not short]
        for e in (*self.segments, *self.arcs):
            e.a, e.b = (keep if p == gone else p for p in (e.a, e.b))
        self.segments = [s for s in self.segments if s.a != s.b]
        self.nodes = [p for p in self.nodes if p != gone]

    def _split_ray(self, angle_deg: float, radii: set[float], tol: float) -> None:
        """Split the segments on the ray at ``angle_deg`` at those of ``radii`` that lie inside them."""
        out = []
        for s in self.segments:
            lo, hi = sorted(math.hypot(*p) for p in (s.a, s.b))
            inner = [r for r in sorted(radii) if lo + tol < r < hi - tol] if _on_ray(s, angle_deg, self.tol) else []
            if not inner:
                out.append(s)
                continue
            if math.hypot(*s.a) > math.hypot(*s.b):
                inner.reverse()
            chain = [s.a, *(self.node(_polar((0.0, 0.0), r, angle_deg)) for r in inner), s.b]
            out += [Segment(p, q, s.boundary, s.group) for p, q in itertools.pairwise(chain) if p != q]
        self.segments = out

    def pair_periodic(self, angle0_deg: float, angle1_deg: float, prefix: str) -> list[str]:
        """Give every segment on the ray at ``angle0`` and its rotated counterpart on the ray at
        ``angle1`` a common boundary name ``prefix<k>`` (FEMM needs one property per pair).
        Call after :meth:`finalize`. Returns the created names."""
        names = []
        radii = lambda s: tuple(sorted(math.hypot(*p) for p in (s.a, s.b)))
        # partners: the same radii up to a tolerance – the rotated geometry differs by rounding noise (~1e-6 mm), so
        # rounding both to a fixed digit can put them on two sides of a rounding step
        match_tol = max(100 * self.tol, 1e-4)
        # a corner that touches only one of the two rays (e.g. of a magnet as wide as its pole) splits that ray only:
        # the other one gets a node at the same radius. Both with nodes the other lacks: they do not fit (error below)
        marks = [{r for s in self.segments if _on_ray(s, a, self.tol) for r in radii(s)} for a in (angle0_deg, angle1_deg)]
        extra = [[r for r in m if all(abs(r - q) > match_tol for q in n)] for m, n in (marks, marks[::-1])]
        if extra[0] and not extra[1]:
            self._split_ray(angle1_deg, set(extra[0]), match_tol)
        elif extra[1] and not extra[0]:
            self._split_ray(angle0_deg, set(extra[1]), match_tol)
        on0, on1 = ([s for s in self.segments if _on_ray(s, a, self.tol)] for a in (angle0_deg, angle1_deg))
        if len(on0) != len(on1):  # two nodes that should be one (just over ``tol`` apart) on one of the rays
            for s in [s for s in (*on0, *on1) if math.dist(s.a, s.b) < match_tol]:
                self._weld(s)
            on0, on1 = ([s for s in self.segments if _on_ray(s, a, self.tol)] for a in (angle0_deg, angle1_deg))
        free = list(on1)
        for k, s0 in enumerate(sorted(on0, key=radii)):
            r0 = radii(s0)
            dev = [max(abs(a - b) for a, b in zip(r0, radii(s), strict=True)) for s in free]
            j = min(range(len(free)), key=dev.__getitem__) if free else -1
            if j < 0 or dev[j] > match_tol:
                raise ValueError(f"No periodic partner for boundary segment at r = "
                                 f"({r0[0]:.6f}, {r0[1]:.6f}) mm.")
            s1 = free.pop(j)
            name = f"{prefix}{k + 1}"
            s0.boundary = s1.boundary = name
            names.append(name)
        if len(on0) != len(on1):
            raise ValueError("Periodic boundaries have a different number of segments.")
        return names


def _midpoint(s: Segment):
    from shapely.geometry import Point as ShPoint

    return ShPoint((s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2)


def _polar(center: Point, r: float, th_deg: float) -> Point:
    t = math.radians(th_deg)
    return (center[0] + r * math.cos(t), center[1] + r * math.sin(t))


def _round_pt(p: Point) -> tuple[float, float]:
    return (round(p[0], 6), round(p[1], 6))


def _on_ray(s: Segment, angle_deg: float, tol: float) -> bool:
    """Both end points on the ray from the origin at ``angle_deg``."""
    u = (math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg)))
    for p in (s.a, s.b):
        if abs(p[0] * u[1] - p[1] * u[0]) > tol or (p[0] * u[0] + p[1] * u[1]) < -tol:
            return False
    return True
