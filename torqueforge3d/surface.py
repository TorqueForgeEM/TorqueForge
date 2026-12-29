"""Triangle surface of a 3D model for interactive display (numpy only, no CAD kernel, no Qt).

Every solid body (a region of the cross-section over the axial length of its part; air left out) is drawn closed:
its two end faces (constrained Delaunay triangles of the outline) and its side walls. A sector model can be repeated
around the axis; in the copies of an anti-periodic sector the poles and the coil currents swap colour.

Display additions (the 3D model itself is not changed):

* **magnet segments** – every magnet is drawn split into the segments of the magnet-loss inputs (equal strips across
  its width, equal pieces along the stack, :mod:`torqueforge3d.viewer_segments`), with a small gap between them;
* **magnet halves** – as in the cross-section, every magnet (segment) is split across its magnetisation into the half
  its north pole lies in (red) and the south half (green);
* **rotor skew** – a step-skewed rotor (``FemmModel.skew_offsets``) is drawn as its axial segments, each turned by its
  angle;
* **categories** – every triangle belongs to a category (stator, coils, rotor, magnets) whose opacity the viewer sets;
* **exploded view** – the triangles are grouped into *units* that move as one: the stator stays, the rotor moves
  axially out of the stator (both rotors of a double-rotor machine to opposite sides), then its shaft and sleeve slide
  out axially, its magnets and field coils move radially towards the air gap and their segments apart
  (:func:`explode_offsets`). A viewer draws one item per unit and only changes its translation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.affinity
from matplotlib.colors import to_rgba
from shapely.geometry import Point
from shapely.geometry.polygon import orient

from torqueforge.plotting import DEFAULT_COLORS

from .layout import AIR, ROTOR, STATOR
from .preview import _bodies, region_color
from .viewer_segments import MAGNET, magnet_strips

LIGHT = np.array([0.35, -0.55, 0.76])  # fixed light direction (world frame)
CATEGORIES = ("stator", "coils", "rotor", "magnets", "housing", "coolant")  # opacity groups of the viewer
MAX_UNITS = 300  # at most this many moving units (one item each), else magnet segments move together
LIFT_END = 0.5  # explosion: the rotor leaves the stator over 0 … LIFT_END,
SPREAD_START = 0.35  # its components separate over SPREAD_START … 1
# three stages (a unit with a ``last`` move – axial- and transverse-flux machines): (start, end) of each
STAGES3 = ((0.0, 0.4), (0.3, 0.65), (0.65, 1.0))
# four stages (a unit with a ``radial`` move – the parts of an axial-flux machine apart about the axis at the end)
STAGES4 = ((0.0, 0.25), (0.18, 0.42), (0.42, 0.62), (0.62, 1.0))
STAGGER = 0.18  # the fourth stage: a unit with delay 1 starts this much later (and each takes the rest)
SEGMENT_SPREAD = 0.6  # magnet segments apart by this fraction of their distance from the magnet centre
WALL_BANDS = (0.0, 0.02, 0.06, 0.14, 0.3, 0.5, 0.7, 0.86, 0.94, 0.98, 1.0)  # side walls of a refined mesh (field)
CAP_LEVELS = 3  # a refined mesh: the end faces split into four at most this many times


@dataclass(frozen=True)
class Unit:
    """Bodies that move as one in the exploded view: offset = s1(t)·lift + s2(t)·spread + s3(t)·last + s4(t)·radial
    (:func:`explode_offsets`)."""

    category: str  # one of CATEGORIES
    lift: tuple[float, float, float]  # axial move of its rotor out of the stator [mm] (stator: 0)
    spread: tuple[float, float, float]  # separation of the component from its rotor [mm]
    last: tuple[float, float, float] = (0.0, 0.0, 0.0)  # a third move, after the spread (e.g. a coil off its tooth)
    radial: tuple[float, float, float] = (0.0, 0.0, 0.0)  # a fourth move, at the end: apart about the axis
    delay: float = 0.0  # its start within the fourth stage: 0 (first) … 1 (last), see :data:`STAGGER`
    rotor: bool = False  # it turns with the rotor (the field views of the results turn it to the rotor position)


@dataclass(frozen=True)
class Body:
    """A solid of the display at rest – for the collision check of the exploded view (:func:`explode_collisions`).

    ``radial`` False: a prism along z – ``polygon`` in the x–y plane over z = lo … hi, turned by ``ang`` about the
    axis. ``radial`` True: a polygon on the cylinder (u = r_g·θ, z) extruded along the radius r = lo … hi, turned by
    ``ang`` and shifted by ``dz`` along the axis."""

    unit: int
    polygon: object
    lo: float
    hi: float
    ang: float = 0.0  # [deg]
    radial: bool = False
    dz: float = 0.0
    r_g: float = 0.0


@dataclass
class SurfaceMesh:
    triangles: np.ndarray  # (n, 3, 3) corner coordinates [mm]
    colors: np.ndarray  # (n, 4) RGBA per triangle, shaded
    lines: np.ndarray  # (2k, 3) end points of the outline segments (end faces of the bodies)
    extent: tuple[np.ndarray, np.ndarray]  # bounding box (min, max)
    legend: dict[str, str]  # material label -> colour
    unit: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # (n,) unit of every triangle
    line_unit: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # (k,) unit of every segment
    units: list[Unit] = field(default_factory=list)
    segments: tuple[int, int] = (1, 1)  # magnet segments drawn (across the width, along the stack)
    shade: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) brightness factor of every triangle
    inward: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (n, 3) unit normal into its body
    per_copy: int = 0  # triangles per sector copy (the copies follow each other in the same order)
    bodies: list[Body] = field(default_factory=list)  # the solids (collision check of the exploded view)
    turn: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (n,) skew angle of its body [deg] (not the copy)
    n_body: int = -1  # triangles of the cross-section bodies (all copies); the parts beyond follow (-1: all)
    extras: list = field(default_factory=list)  # the parts beyond the cross-section (:class:`.frame3d.Extra`)
    extra_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # (n − n_body,) its extra
    solids: list = field(default_factory=list)  # every solid for the cuts (:class:`.cut3d.Solid`)
    theta_range: tuple[float, float] = (0.0, 360.0)  # angles the shown sectors cover [deg]

    @property
    def bodies_end(self) -> int:
        return len(self.triangles) if self.n_body < 0 else self.n_body

    @property
    def center(self) -> np.ndarray:
        return (self.extent[0] + self.extent[1]) / 2

    @property
    def size(self) -> float:
        return float(np.linalg.norm(self.extent[1] - self.extent[0]))

    def extent_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Bounding box of the exploded view at ``t`` (0 … 1)."""
        if not len(self.triangles):
            return self.extent
        off = explode_offsets(self.units, t)
        pts = self.triangles.reshape(-1, 3) + np.repeat(off[self.unit], 3, axis=0)
        return pts.min(axis=0), pts.max(axis=0)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def explode_offsets(units: list[Unit], t: float) -> np.ndarray:
    """(len(units), 3) translation of every unit at the explosion ``t`` (0: assembled … 1: fully exploded): first the
    rotor leaves the stator, then its components separate (overlapping, eased phases); a unit with a ``last`` move
    makes three stages (:data:`STAGES3`), one with a ``radial`` move four (:data:`STAGES4`), every stage ahead of
    the next (s1 ≥ s2 ≥ s3 ≥ s4; the last two do not overlap); in the fourth the units start one after the other
    (``delay``)."""
    if not units:
        return np.zeros((0, 3))
    lift = np.array([u.lift for u in units], dtype=float)
    spread = np.array([u.spread for u in units], dtype=float)
    last = np.array([u.last for u in units], dtype=float)
    radial = np.array([u.radial for u in units], dtype=float)
    if radial.any():
        s1, s2, s3 = (_smooth((t - a) / (b - a)) for a, b in STAGES4[:3])
        a4, b4 = STAGES4[3]
        start = a4 + STAGGER * np.array([u.delay for u in units], dtype=float)
        s4 = np.array([_smooth(x) for x in (t - start) / (b4 - a4 - STAGGER)])[:, None]
        return s1 * lift + s2 * spread + s3 * last + s4 * radial
    if not last.any():
        return _smooth(t / LIFT_END) * lift + _smooth((t - SPREAD_START) / (1.0 - SPREAD_START)) * spread
    s1, s2, s3 = (_smooth((t - a) / (b - a)) for a, b in STAGES3)
    return s1 * lift + s2 * spread + s3 * last


def _body_samples(b: Body, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """Points inside a body (``depth`` [mm] in from its surface, world frame at rest) and its bounding box."""
    poly = b.polygon
    size = 2 * poly.area / max(poly.length, 1e-12)  # ~ the smallest width of the cross-section
    d = min(depth, 0.3 * size)
    inner = poly.buffer(-d, join_style="mitre")
    if inner.is_empty:
        inner = poly.buffer(-0.5 * d, join_style="mitre")
    if inner.is_empty:
        return np.zeros((0, 3)), np.zeros((2, 3))
    x0, y0, x1, y1 = inner.bounds
    gx, gy = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(y0, y1, 7))
    inside = shapely.contains_xy(inner, gx.ravel(), gy.ravel())
    step = max(0.25 * size, 0.2)

    def outline(geom):
        geom = shapely.segmentize(geom, step)
        return np.vstack([np.asarray(g.exterior.coords) for g in getattr(geom, "geoms", [geom])])

    xy = np.vstack([np.column_stack([gx.ravel()[inside], gy.ravel()[inside]]), outline(inner)])
    dl = min(d, 0.3 * (b.hi - b.lo))
    levels = np.linspace(b.lo + dl, b.hi - dl, 4)
    full_edge = outline(poly)

    def world(pts2, ext):
        n = len(pts2)
        a = np.repeat(pts2, len(ext), axis=0)
        e = np.tile(ext, n)
        if not b.radial:
            return np.column_stack([_rot(a, b.ang), e])
        th = a[:, 0] / b.r_g + math.radians(b.ang)
        return np.column_stack([e * np.cos(th), e * np.sin(th), a[:, 1] + b.dz])

    pts = world(xy, levels)
    shell = world(full_edge, np.linspace(b.lo, b.hi, 5))
    return pts, np.array([shell.min(axis=0) - 1e-6, shell.max(axis=0) + 1e-6])


def _inside(b: Body, pts: np.ndarray) -> np.ndarray:
    """Which of the points (world frame, the body at rest) lie inside the body."""
    if not b.radial:
        xy = _rot(pts[:, :2], -b.ang)
        ok = (pts[:, 2] > b.lo) & (pts[:, 2] < b.hi)
        return ok & shapely.contains_xy(b.polygon, xy[:, 0], xy[:, 1])
    r = np.hypot(pts[:, 0], pts[:, 1])
    u = (np.arctan2(pts[:, 1], pts[:, 0]) - math.radians(b.ang)) * b.r_g
    uc = b.polygon.centroid.x
    period = 2 * math.pi * b.r_g
    u -= period * np.round((u - uc) / period)
    ok = (r > b.lo) & (r < b.hi)
    return ok & shapely.contains_xy(b.polygon, u, pts[:, 2] - b.dz)


def explode_collisions(mesh: SurfaceMesh, steps: int = 101, depth: float = 0.2) -> list[tuple[float, int, int]]:
    """Bodies of different units that penetrate each other somewhere in the exploded view (``steps`` values of t from
    0 to 1; deeper than ``depth`` [mm]): (first t, unit a, unit b) per pair of units."""
    bodies = mesh.bodies
    if not bodies:
        return []
    samples = [_body_samples(b, depth) for b in bodies]
    unit = np.array([b.unit for b in bodies])
    box = np.array([s[1] for s in samples])
    found: dict[tuple[int, int], float] = {}
    for t in np.linspace(0.0, 1.0, steps):
        off = explode_offsets(mesh.units, float(t))[unit]
        lo, hi = box[:, 0] + off, box[:, 1] + off
        near = np.all((lo[:, None, :] < hi[None, :, :]) & (lo[None, :, :] < hi[:, None, :]), axis=2)
        near &= unit[:, None] != unit[None, :]
        for i, j in zip(*np.nonzero(near), strict=True):
            key = (min(unit[i], unit[j]), max(unit[i], unit[j]))
            if key in found or not len(samples[i][0]):
                continue
            if _inside(bodies[j], samples[i][0] + off[i] - off[j]).any():
                found[key] = float(t)
    return sorted((t, a, b) for (a, b), t in found.items())


def _body_geometry(poly, max_edge: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cap triangles (t, 3, 2) and outline segments (s, 2, 2) of a polygon (exterior counter-clockwise: the body
    lies left of every segment). ``max_edge`` [mm]: outline segments split to at most this length, and every cap
    triangle longer than 2·``max_edge`` split into four, up to :data:`CAP_LEVELS` times – the caps then carry the
    field inside the outline (a field display; the caps are plane, so the split need not be conforming)."""
    poly = orient(poly, 1.0)
    if max_edge:
        poly = shapely.segmentize(poly, max_edge)
    caps = np.array([np.asarray(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(poly).geoms])
    caps = caps.reshape(-1, 3, 2)
    if max_edge:
        for _ in range(CAP_LEVELS):
            long = np.linalg.norm(caps - np.roll(caps, 1, axis=1), axis=2).max(axis=1) > 2 * max_edge
            if not long.any():
                break
            caps = np.concatenate([caps[~long], _split4(caps[long])])
    segs = []
    for ring in (poly.exterior, *poly.interiors):
        xy = np.asarray(ring.coords)
        segs.append(np.stack([xy[:-1], xy[1:]], axis=1))
    return caps, np.concatenate(segs)


def _split4(tri: np.ndarray) -> np.ndarray:
    """Every triangle (t, 3, 2) into four at its edge midpoints (same orientation)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    return np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])


def _rot(xy: np.ndarray, deg: float) -> np.ndarray:
    if not deg:
        return xy
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return xy @ np.array([[c, s], [-s, c]])


def _shade(tri: np.ndarray) -> np.ndarray:
    """Brightness factor of every triangle under the fixed light (0.55 … 1)."""
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return 0.55 + 0.45 * np.abs(n @ (LIGHT / np.linalg.norm(LIGHT)))


def field_points(mesh: SurfaceMesh, depth: float = 0.05) -> np.ndarray:
    """(3·m, 3) points [mm] to evaluate a field at the corners of the triangles of the first sector copy (the other
    copies repeat them): every corner moved slightly into its triangle and ``depth`` [mm] into its body, so that it
    lies inside the body and not on an interface."""
    tri = mesh.triangles[:mesh.per_copy]
    c = tri.mean(axis=1, keepdims=True)
    return (tri + 0.02 * (c - tri) + depth * mesh.inward[:mesh.per_copy, None, :]).reshape(-1, 3)


def field_colors(mesh: SurfaceMesh, values: np.ndarray, vmax: float, cmap: str = "turbo",
                 vmin: float = 0.0, extra_values: np.ndarray | None = None) -> np.ndarray:
    """(n, 3, 4) shaded RGBA per triangle corner from the field ``values`` at :func:`field_points` (``vmin`` …
    ``vmax``; NaN: grey) and, for the parts beyond the cross-section, ``extra_values`` (per corner; None: grey)."""
    from matplotlib import colormaps

    n_b = mesh.bodies_end
    v = np.tile(np.asarray(values, dtype=float).reshape(-1, 3), (n_b // max(mesh.per_copy, 1), 1))
    n_x = len(mesh.triangles) - n_b
    if n_x:
        xv = np.full((n_x, 3), np.nan) if extra_values is None else np.asarray(extra_values, float).reshape(-1, 3)
        v = np.concatenate([v, xv])
    rgba = colormaps[cmap](np.clip((np.nan_to_num(v, nan=vmin) - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0))
    rgba[np.isnan(v)] = (0.6, 0.6, 0.6, 1.0)
    rgba[..., :3] *= mesh.shade[:, None, None]
    return rgba


# components of a radial-flux machine (Components menu of the 3D view): kinds of the "All of a kind" entries
RADIAL_KINDS = (("stator_iron", "Stator iron"), ("coils", "Coils"), ("rotor_iron", "Rotor iron"),
                ("magnets", "Magnets"), ("other", "Shaft, sleeve, wedges"),
                ("frame", "Housing, end caps, bearings, coolant"))
FRAME_KINDS = {"housing": "frame", "end_caps": "frame", "bearings": "frame", "coolant": "frame", "hub_shaft": "frame",
               "field": "coils", "rotor_shaft": "other"}
_PHASE_LABEL = {"A": "Phase A coils", "B": "Phase B coils", "C": "Phase C coils"}


def component_of(material: str, part: str) -> tuple[str, str, str]:
    """(key, label, kind) of the component a body of ``material`` in ``part`` belongs to: stator core, the coils of
    each phase, field winding, rotor core, magnets, shaft, sleeve, wedges."""
    if material.startswith("Coil ") and len(material) > 5 and material[5] in "ABC":
        ph = material[5]
        return f"coils_{ph}", _PHASE_LABEL[ph], "coils"
    if material.startswith("Field"):
        return "field", "Field winding", "coils"
    if material == MAGNET:
        return "magnets", "Magnets", "magnets"
    if material in ("Stator iron", "Rotor iron"):
        return f"{part}_iron", f"{part.capitalize()} core", f"{part}_iron"
    key = material.lower().replace(" ", "_")
    label = {"Wedge": "Rotor wedges" if part == ROTOR else "Slot wedges"}.get(material, material)
    return f"{part}_{key}", label, "other"


def components_of(model3d) -> list[tuple[str, str, str]]:
    """The components of ``model3d`` (see :func:`component_of`) in the order of :data:`RADIAL_KINDS`."""
    seen = {}
    for r, _z0, _z1 in _bodies(model3d.regions):
        if r.active and r.material != AIR:
            c = component_of(r.material, r.part)
            seen.setdefault(c[0], c)
    order = [k for k, _ in RADIAL_KINDS]
    return sorted(seen.values(), key=lambda c: (order.index(c[2]), c[1]))


def extra_components(extras) -> list[tuple[str, str, str]]:
    """The components of the parts beyond the cross-section (end windings: the coils of their phase)."""
    seen = {}
    for e in extras:
        if e.key.startswith("coils_"):
            ph = e.key[-1]
            seen.setdefault(e.key, (e.key, _PHASE_LABEL.get(ph, e.label), "coils"))
        elif e.key == "field":
            seen.setdefault("field", ("field", "Field winding", "coils"))
        elif e.key == "rotor_shaft":
            seen.setdefault(e.key, (e.key, "Shaft", "other"))
        else:
            seen.setdefault(e.key, (e.key, e.label, FRAME_KINDS.get(e.key, "frame")))
    return list(seen.values())


def category(material: str, part: str) -> str:
    """Opacity group of a material: magnets, coils (stator winding and field winding), else the part."""
    if material == MAGNET:
        return "magnets"
    if material.startswith(("Coil ", "Field")):
        return "coils"
    return "rotor" if part == ROTOR else "stator"


def _radii(poly) -> tuple[float, float]:
    xy = np.asarray(poly.exterior.coords)
    return Point(0.0, 0.0).distance(poly), float(np.hypot(xy[:, 0], xy[:, 1]).max())


@dataclass
class _Piece:
    """A solid body to draw: a polygon of the cross-section over z0 … z1 (a magnet: one of its segments)."""

    region: object
    polygon: object
    z0: float
    z1: float
    center: np.ndarray | None = None  # magnet segment: centroid of the whole strip (2D)
    piece_center: np.ndarray | None = None  # magnet segment: centroid of the whole magnet piece (2D)
    zc: float = 0.0  # axial centre of the segment minus the axial centre of the magnet
    turn: float = 0.0  # rotor skew: angle of the axial segment this body lies in [deg]
    half: str = ""  # magnet: "N" (the half its north pole lies in) or "S"; "" not split
    whole: object = None  # magnet segment: the whole magnet piece (2D) – the halves are split on it


class _Explosion:
    """Directions and distances of the exploded view, from the solid regions of the cross-section."""

    def __init__(self, model3d, solids, extra: float = 0.0):
        ax = model3d.axial
        stator = [_radii(r.polygon) for r, _, _ in solids if r.part == STATOR]
        everything = [_radii(r.polygon) for r, _, _ in solids]
        r_max = max((b for _, b in everything), default=1.0)
        self.r_stator = (min(a for a, _ in stator), max(b for _, b in stator)) if stator else (r_max, r_max)
        s0, s1 = ax.part_range(STATOR)
        q0, q1 = ax.part_range(ROTOR)
        lr = q1 - q0
        self.clear = 0.15 * max(s1 - s0, lr, r_max)  # free space between separated components
        rotor = [r for r, _, _ in solids if r.part == ROTOR]
        sides = {self.side(r.polygon) for r in rotor}
        self.lift = dict.fromkeys(("inner", "outer"), s1 - q0 + self.clear + extra)
        if sides == {"inner", "outer"}:  # double rotor: the outer rotor leaves to the other side
            self.lift["outer"] = -(q1 - s0 + self.clear + extra)
        self.slide = lr + self.clear  # shaft and sleeve: out of the rotor core
        # radial travel of magnets and field coils: clear of their rotor – the inner rotor's towards the air gap, the
        # outer rotor's (out of its cup first) outwards, so that they move apart and not into each other
        self.radial: dict[tuple[str, str], float] = {}
        self.inward: dict[str, float] = {}  # outer rotor field coils: towards the axis
        for side in sides:
            members = [_radii(r.polygon) for r in rotor if self.side(r.polygon) == side]
            lo, hi = min(a for a, _ in members), max(b for _, b in members)
            for kind in ("magnets", "coils"):
                own = [_radii(r.polygon) for r in rotor if self.side(r.polygon) == side
                       and category(r.material, ROTOR) == kind]
                if own:
                    travel = hi - min(a for a, _ in own)
                    self.radial[side, kind] = travel + 0.12 * r_max
                    if kind == "coils" and side == "outer":
                        self.inward[side] = max(b for _, b in own) - lo + 0.03 * r_max
        # the rotor iron magnets and field coils would pass on their way apart (shaft and sleeve move away first)
        self.iron = {side: shapely.union_all([r.polygon for r in rotor if self.side(r.polygon) == side
                                              and category(r.material, ROTOR) == "rotor"
                                              and r.material not in ("Shaft", "Sleeve")]) for side in sides}
        self._embedded: dict[int, bool] = {}

    def embedded(self, poly, side: str, e: np.ndarray, travel: float) -> bool:
        """Whether a body at ``poly`` (sector frame) would cross rotor iron on its way ``travel`` along ``e``
        (interior magnets in their pockets): it then leaves its pocket axially first."""
        key = id(poly)
        if key not in self._embedded:
            iron = self.iron.get(side)
            hit = False
            if iron is not None and not iron.is_empty and travel > 0:
                core = poly.buffer(-0.02 * math.sqrt(max(poly.area, 1e-12)))
                if not core.is_empty:
                    sweep = shapely.union_all([core, shapely.affinity.translate(core, *(travel * e))]).convex_hull
                    hit = sweep.intersection(iron).area > 0.02 * poly.area
            self._embedded[key] = hit
        return self._embedded[key]
    def side(self, poly) -> str:
        a, b = _radii(poly)
        return "outer" if 0.5 * (a + b) > self.r_stator[1] else "inner"

    def vectors(self, p: _Piece, ang: float, *, width: bool = True,
                axial: bool = True) -> tuple[tuple, tuple, tuple]:
        """(lift, spread, last) of a body in the sector copy turned by ``ang`` [deg]; ``width`` / ``axial``: the
        magnet segments move apart across the width / along the stack. Magnets and field coils move apart radially –
        embedded ones (interior magnets) first out of their pockets along the axis, then radially (``last``)."""
        r = p.region
        zero = (0.0, 0.0, 0.0)
        if r.part != ROTOR:
            return zero, zero, zero
        side = self.side(r.polygon)
        lift = self.lift[side]
        sign = 1.0 if lift >= 0 else -1.0
        cat = category(r.material, ROTOR)
        spread = np.zeros(3)
        last = np.zeros(3)
        if cat in ("magnets", "coils"):
            c = p.piece_center if p.piece_center is not None else np.asarray(p.polygon.centroid.coords[0])
            e0 = np.asarray(c, dtype=float) / max(float(np.linalg.norm(c)), 1e-12)
            e = _rot(e0[None, :], ang)[0]
            travel = self.radial.get((side, cat), 0.0)
            if cat == "magnets" and (side == "outer" or self.embedded(p.polygon, side, e0, travel)):
                spread[2] = sign * self.slide  # out of the pocket / the rotor cup first, along the axis
                last[:2] = travel * e
            elif side == "outer":  # field coils of an outer rotor: off their poles towards the axis
                spread[:2] = -self.inward.get(side, travel) * e
            else:  # off their poles, radially (also their end turns, which wrap the pole ends)
                spread[:2] = travel * e
            if width and p.center is not None:
                spread[:2] += SEGMENT_SPREAD * _rot((p.center - p.piece_center)[None, :], ang)[0]
            if axial:
                spread[2] += SEGMENT_SPREAD * p.zc
        elif r.material in ("Shaft", "Sleeve"):
            spread[2] = sign * self.slide
        return ((0.0, 0.0, round(lift, 6)), tuple(round(float(v), 6) for v in spread),
                tuple(round(float(v), 6) for v in last))


def _magnet_pieces(model3d, solids, n_width: int, n_axial: int, gap: float) -> list[_Piece]:
    """The solid bodies with every magnet split into its segments (``gap`` [mm] between them)."""
    strips = magnet_strips(model3d.model2d, model3d.layout.regions2d, n_width, gap) \
        if any(r.material == MAGNET for r, _, _ in solids) else {}
    out = []
    for r, z0, z1 in solids:
        regs = strips.get(r.source[0]) if r.material == MAGNET and r.source else None
        if regs is None:
            out.append(_Piece(r, r.polygon, z0, z1))
            continue
        n = max(1, int(n_axial))
        g = min(gap, 0.25 * (z1 - z0) / n) if n > 1 else 0.0
        length = (z1 - z0 - (n - 1) * g) / n  # equal segments, g apart
        zm = 0.5 * (z0 + z1)
        for s in regs:
            for k in range(n):
                a = z0 + k * (length + g)
                out.append(_Piece(r, s.polygon, a, a + length, s.center, s.piece_center, a + 0.5 * length - zm,
                                  whole=s.whole))
    return out


def _magnet_direction(r, poly) -> tuple[np.ndarray | None, bool]:
    """Magnetisation of a magnet region at ``poly``: (unit vector, radial) – radial for a FEMM formula (e.g.
    "theta"), then the vector points along the magnetisation at the centroid."""
    c = poly.centroid
    theta = math.degrees(math.atan2(c.y, c.x))
    d = r.magdir
    radial = isinstance(d, str)
    try:
        if radial:
            from torqueforge.femm.formula import evaluate

            d = evaluate(d, {"theta": theta, "x": c.x, "y": c.y, "r": math.hypot(c.x, c.y), "pi": math.pi})
        a = math.radians(float(d))
    except Exception:  # noqa: BLE001 – unknown direction: not split
        return None, False
    return np.array([math.cos(a), math.sin(a)]), radial


def _magnet_halves(p: _Piece) -> list[_Piece]:
    """A magnet body split across its magnetisation: the north half (where the magnetisation points) and the south
    half – a radially magnetised magnet at its mean radius, else through its centroid. The split is that of the
    whole magnet piece (as in the cross-section): a magnet the rotor builder delivers as two regions (pole face /
    core face), or cut into segments, is not split once more per region."""
    from dataclasses import replace

    poly = p.polygon
    whole = p.whole if p.whole is not None else poly
    d, radial = _magnet_direction(p.region, whole)
    if d is None:
        return [p]
    c = np.asarray(whole.centroid.coords[0])
    own = p.region.polygon
    part = p.whole is not None and own.area < 0.9 * whole.area
    from torqueforge.plotting import arc_frame, split_magnet

    if not radial and arc_frame(whole) is not None:
        # an arc magnet (surface magnets, also both rotors of a double rotor): split in the unrolled arc as in the
        # cross-section – parallel magnetisation along the pole axis at the mid-thickness arc, not along a chord
        n_whole, s_whole = split_magnet(whole, math.degrees(math.atan2(d[1], d[0])))
        north, south = poly.intersection(n_whole), poly.intersection(s_whole)
    elif radial:
        xy = np.asarray(whole.exterior.coords)
        rr = np.hypot(xy[:, 0], xy[:, 1])
        disk = Point(0.0, 0.0).buffer(0.5 * (rr.min() + rr.max()), 256)
        outward = float(np.dot(d, c / max(np.linalg.norm(c), 1e-12))) >= 0
        north, south = (poly.difference(disk), poly.intersection(disk))
        if not outward:
            north, south = south, north
    else:
        size = 4.0 * max(whole.bounds[2] - whole.bounds[0], whole.bounds[3] - whole.bounds[1], 1e-6)
        t = np.array([-d[1], d[0]])
        box = shapely.Polygon([c - size * t, c + size * t, c + size * t + size * d, c - size * t + size * d])
        north, south = poly.intersection(box), poly.difference(box)
    if part and min(north.area, south.area) < 0.02 * poly.area:
        # a part of the magnet (one of the two halves the rotor builder delivers, or a piece of one cut by the sector
        # edge) that lies in one half – the split line of the whole magnet only grazes it: not split. A piece the
        # sector edge cut lengthwise spans both halves and is split like the whole magnet.
        return [replace(p, half="N" if north.area >= south.area else "S")]
    out = []
    for g, half in ((north, "N"), (south, "S")):
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon" and q.area > 1e-9 * max(poly.area, 1e-12):
                out.append(replace(p, polygon=orient(q), half=half))
    return out or [p]


def _skew_split(pieces: list[_Piece], model3d) -> list[_Piece]:
    """The rotor bodies of a step-skewed rotor in its axial segments, each turned by its angle (shaft and sleeve are
    round: not split)."""
    from dataclasses import replace

    offs = tuple(getattr(model3d.model2d, "skew_offsets", ()) or ())
    if len(offs) < 2:
        return pieces
    q0, q1 = model3d.axial.part_range(ROTOR)
    lo, hi = model3d.axial.rotor_offset - model3d.axial.rotor_length / 2, None
    hi = lo + model3d.axial.rotor_length
    bounds = np.linspace(lo, hi, len(offs) + 1)
    out = []
    for p in pieces:
        if p.region.part != ROTOR or p.region.material in ("Shaft", "Sleeve"):
            out.append(p)
            continue
        for k, off in enumerate(offs):
            z0, z1 = max(p.z0, bounds[k], q0), min(p.z1, bounds[k + 1], q1)
            if z1 - z0 > 1e-9:
                out.append(replace(p, z0=z0, z1=z1, turn=off))
    return out


def surface_mesh(model3d, *, sectors: int | str = 1, parts=(ROTOR, STATOR), outlines: bool = True,
                 magnet_segments: tuple[int, int] = (1, 1), max_units: int = MAX_UNITS,
                 refine: bool = False, hidden=(), extras=()) -> SurfaceMesh:
    """Triangles of the solid bodies of ``model3d`` (``sectors``: copies of the modelled sector, ``"all"``).

    magnet_segments: (across the width, along the stack) – every magnet is drawn as these segments.
    max_units: at most this many moving units in the exploded view (else the segments of a magnet move together:
    first across the width, then also along the stack).
    refine: finer triangles for a field display – outlines split into short segments, side walls into axial bands
    (finer towards the ends of a body).
    hidden: keys of components left out (:func:`component_of`).
    extras: the parts beyond the cross-section (:func:`torqueforge3d.frame3d.machine_extras`, in place for the shown
    copies) – drawn after the bodies; with end caps the exploded view opens the machine first: the end caps (with
    their bearings) move out, then the rotor leaves the stator, then its parts separate (housing, coolant and end
    windings stay with the stator).
    """
    from shapely import affinity

    from .cut3d import Solid

    sym = model3d.model2d.symmetry
    n_copies = sym.repeats if sectors == "all" else max(1, min(int(sectors), sym.repeats))
    solids = [(r, z0, z1) for r, z0, z1 in _bodies(model3d.regions) if r.active and r.material != AIR]
    n_w, n_ax = (max(1, int(n)) for n in magnet_segments)
    hidden = set(hidden or ())
    shown = [(r, z0, z1) for r, z0, z1 in solids if r.part in parts and component_of(r.material, r.part)[0] not in hidden]
    r_max = max((_radii(r.polygon)[1] for r, _, _ in solids), default=1.0)
    pieces = _magnet_pieces(model3d, shown, n_w, n_ax, gap=max(0.1, 0.006 * r_max))
    pieces = [h for p in pieces for h in (_magnet_halves(p) if p.region.material == MAGNET else [p])]
    pieces = _skew_split(pieces, model3d)
    # the axial segments spread beyond the rotor ends: the rotor leaves the stator by that much more – and beyond the
    # stationary parts past the stack (end windings, housing overhang)
    extras = [e for e in extras if e.part in parts and e.key not in hidden]
    s_hi = model3d.axial.part_range(STATOR)[1]
    beyond = max((float(e.tri[..., 2].max()) - s_hi for e in extras if e.move == "stator" and len(e.tri)), default=0.0)
    # … and its own parts beyond its end that lead (field end turns on the DE side)
    q_lo = model3d.axial.part_range(ROTOR)[0]
    beyond += max((q_lo - float(e.tri[..., 2].min()) for e in extras if e.move == "field" and len(e.tri)), default=0.0)
    exploded = _Explosion(model3d, solids, SEGMENT_SPREAD * max((abs(p.zc) for p in pieces), default=0.0)
                          + max(beyond, 0.0))
    geo = {id(p.polygon): _body_geometry(p.polygon, r_max / 60 if refine else None) for p in pieces}
    staged = any(e.move in ("cap_DE", "cap_NDE") for e in extras)

    def make_unit(cat: str, lift, spread, last=(0.0, 0.0, 0.0), rotor: bool = False) -> Unit:
        """A unit of the cross-section; opened machine (``staged``): the rotor moves in the second stage and its
        components separate in the third (embedded magnets: out of their pockets, then apart in the fourth)."""
        if staged and any(lift):
            return Unit(cat, (0.0, 0.0, 0.0), lift, spread, last, rotor=rotor)
        return Unit(cat, lift, spread, last, rotor=rotor)

    # moving units: one per component (and sector copy) whose displacement differs
    def unit_keys(width: bool, axial: bool) -> list[list[Unit]]:
        return [[make_unit(category(p.region.material, p.region.part),
                           *exploded.vectors(p, k * sym.angle_deg + p.turn, width=width, axial=axial),
                           rotor=p.region.part == ROTOR) for p in pieces]
                for k in range(n_copies)]

    for width, axial in ((True, True), (False, True), (True, False), (False, False)):  # the finest that fits
        keys = unit_keys(width, axial)
        if len({u for row in keys for u in row}) <= max_units:
            break
    index: dict[Unit, int] = {}

    tris, cols, lines, tri_unit, line_unit, inwards, bodies, turns = [], [], [], [], [], [], [], []
    cut_solids = []
    legend: dict[str, str] = {}
    for k in range(n_copies):
        flip = sym.kind == "antiperiodic" and k % 2 == 1
        ang = k * sym.angle_deg
        for p, unit in zip(pieces, keys[k], strict=True):
            r, z0, z1 = p.region, p.z0, p.z1
            u = index.setdefault(unit, len(index))
            turned = ang + p.turn  # the sector copy, and the skew segment of a rotor body
            bodies.append(Body(u, p.polygon, z0, z1, turned))
            caps, segs = geo[id(p.polygon)]
            if p.half:  # the north half red, the south half green (they swap in an anti-periodic copy)
                north = (p.half == "N") != flip
                color = DEFAULT_COLORS["magnetNorth" if north else "magnetSouth"]
                label = f"Magnet ({'N' if north else 'S'} half)"
            else:
                color = region_color(r, flip)
                label = r.material if r.material != "Magnet" else \
                    f"Magnet {'N' if 'magnetNorth' in _which(color) else 'S'}"
            legend.setdefault(label, color)
            cut_solids.append(Solid(u, to_rgba(color), affinity.rotate(p.polygon, turned, origin=(0, 0)), z0, z1,
                                    skew=p.turn))
            caps_xy = _rot(caps.reshape(-1, 2), turned).reshape(-1, 3, 2)
            seg_xy = _rot(segs.reshape(-1, 2), turned).reshape(-1, 2, 2)
            t, inw = [], []
            for z, nz in ((z0, 1.0), (z1, -1.0)):
                t.append(np.concatenate([caps_xy, np.full((*caps_xy.shape[:2], 1), z)], axis=2))
                inw.append(np.tile((0.0, 0.0, nz), (len(caps_xy), 1)))
            a, b = seg_xy[:, 0], seg_xy[:, 1]
            d = b - a
            n_in = np.column_stack([-d[:, 1], d[:, 0], np.zeros(len(d))])  # the body lies left of a → b
            n_in /= np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-12)
            zs = z0 + (z1 - z0) * np.asarray(WALL_BANDS if refine else (0.0, 1.0))
            for zl, zh in itertools.pairwise(zs):  # the side walls (in axial bands)
                za, zb = np.full((len(a), 1), zl), np.full((len(a), 1), zh)
                p00, p10 = np.hstack([a, za]), np.hstack([b, za])
                p01, p11 = np.hstack([a, zb]), np.hstack([b, zb])
                t += [np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)]
                inw += [n_in, n_in]
            body = np.concatenate(t)
            tris.append(body)
            inwards.append(np.concatenate(inw))
            cols.append(np.tile(to_rgba(color), (len(body), 1)))
            tri_unit.append(np.full(len(body), u))
            turns.append(np.full(len(body), p.turn))
            za, zb = np.full((len(a), 1), z0), np.full((len(a), 1), z1)
            if outlines:
                for zz in (za, zb):
                    lines.append(np.stack([np.hstack([a, zz]), np.hstack([b, zz])], axis=1).reshape(-1, 3))
                    line_unit.append(np.full(len(a), u))
    n_body = sum(len(t) for t in tris)
    extra_index = []
    if extras:
        moves = _extra_units(extras, exploded, model3d, make_unit)
        for i, e in enumerate(extras):
            if not len(e.tri):
                continue
            u = index.setdefault(moves[i], len(index))
            tris.append(e.tri)
            inwards.append(np.zeros((len(e.tri), 3)))
            cols.append(np.tile(to_rgba(e.color), (len(e.tri), 1)))
            tri_unit.append(np.full(len(e.tri), u))
            turns.append(np.zeros(len(e.tri)))
            extra_index.append(np.full(len(e.tri), i))
            legend.setdefault(e.label, e.color)
            if outlines and len(e.lines):
                lines.append(np.asarray(e.lines, float).reshape(-1, 3))
                line_unit.append(np.full(len(e.lines), u))
            cut_solids.append(Solid(u, to_rgba(e.color), e.polygon, e.z0, e.z1, e.closed, source=i, holed=e.holed,
                                    coolant=e.category == "coolant"))
            if e.polygon is not None:
                bodies.append(Body(u, e.polygon, e.z0, e.z1, 0.0))
    units = list(index)
    if not tris:
        empty = np.zeros((0, 3))
        return SurfaceMesh(np.zeros((0, 3, 3)), np.zeros((0, 4)), empty, (empty.sum(0), empty.sum(0)), legend,
                           segments=(n_w, n_ax))
    tri = np.concatenate(tris)
    shade = _shade(tri)
    col = np.concatenate(cols)
    col[:, :3] *= shade[:, None]
    pts = tri.reshape(-1, 3)
    return SurfaceMesh(tri, col, np.concatenate(lines) if lines else np.zeros((0, 3)),
                       (pts.min(axis=0), pts.max(axis=0)), legend, np.concatenate(tri_unit),
                       np.concatenate(line_unit) if line_unit else np.zeros(0, dtype=int), units, (n_w, n_ax),
                       shade, np.concatenate(inwards), n_body // n_copies, bodies, np.concatenate(turns), n_body,
                       extras, np.concatenate(extra_index) if extra_index else np.zeros(0, dtype=int), cut_solids,
                       (0.0, 360.0) if n_copies >= sym.repeats else (0.0, n_copies * sym.angle_deg))


def _extra_units(extras, exploded: _Explosion, model3d, unit) -> list[Unit]:
    """The moving unit of every part beyond the cross-section: the stator's parts (end windings, housing, coolant,
    fins) stay, the shaft ends move with the shaft, the field end windings with their coils (radially: the mean of
    both sides), the end caps (with their bearings) move out first – on the NDE side beyond the way of the rotor."""
    shaft = next((r for r in model3d.regions if r.material == "Shaft" and r.active), None)
    q0, q1 = model3d.axial.part_range(ROTOR)
    clear = exploded.clear
    lift = max(abs(v) for v in exploded.lift.values()) if exploded.lift else 0.0
    cap_n = max(lift + 0.45 * (q1 - q0) + clear, clear)
    # the NDE end cap also beyond the rotor's own parts past its end (field end turns) when the rotor is out
    cap_lo = min((float(e.tri[..., 2].min()) for e in extras if e.move == "cap_NDE" and len(e.tri)), default=None)
    lead = max((float(e.tri[..., 2].max()) for e in extras if e.move == "field" and len(e.tri)), default=None)
    if cap_lo is not None and lead is not None:
        cap_n = max(cap_n, lead + lift - cap_lo + 0.5 * clear)
    cap_d = max(clear, 0.35 * (q1 - q0)) + clear
    field_units = {}
    out = []
    for e in extras:
        if e.move == "shaft":
            if shaft is not None:
                lv, sp, la = exploded.vectors(_Piece(shaft, shaft.polygon, q0, q1), 0.0)
            else:
                lv, sp, la = (0.0, 0.0, round(lift, 6)), (0.0, 0.0, round(exploded.slide, 6)), (0.0, 0.0, 0.0)
            out.append(unit("rotor", lv, sp, la, rotor=True))
        elif e.move == "field":
            c = e.tri.reshape(-1, 3).mean(axis=0)
            key = round(math.degrees(math.atan2(c[1], c[0])) % 360.0, 3)
            if key not in field_units:
                reg = next((r for r in model3d.regions if r.active and r.material.startswith("Field")), None)
                if reg is not None:
                    piece = _Piece(reg, reg.polygon, q0, q1, piece_center=c[:2])
                    lv, sp, la = exploded.vectors(piece, 0.0)
                else:
                    lv, sp, la = (0.0, 0.0, round(lift, 6)), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
                field_units[key] = unit("coils", lv, sp, la, rotor=True)
            out.append(field_units[key])
        elif e.move == "cap_NDE":
            out.append(Unit(e.category, (0.0, 0.0, round(cap_n, 6)), (0.0, 0.0, 0.0)))
        elif e.move == "cap_DE":
            out.append(Unit(e.category, (0.0, 0.0, round(-cap_d, 6)), (0.0, 0.0, 0.0)))
        else:
            out.append(Unit(e.category, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    return out


def _which(color: str) -> str:
    from torqueforge.plotting import DEFAULT_COLORS

    return next((k for k, v in DEFAULT_COLORS.items() if v == color), "")
