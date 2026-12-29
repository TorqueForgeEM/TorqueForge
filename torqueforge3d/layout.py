"""3D layout of a machine: the 2D FEMM cross-section split into regions and stacked in axial slices.

FEMM-independent and CAD-independent (shapely only), so it can be checked without a geometry kernel.

Axial model
-----------
* The stator stack (length ``stator_length``) is centred at z = 0, the rotor (``rotor_length``) at
  z = ``rotor_offset``. A rotor longer than the stator overhangs on both sides (or on one side with an offset).
* ``end_space`` of air is added beyond the longest part on either side (end region).
* The domain is cut at every end face into axial *slices*. In every slice each 2D region either keeps its
  material (inside the length of its part) or becomes air. The air of one part inside a slice is merged into
  one region, so the end regions are not cut up by the slots, pockets and magnets of the cross-section.
* The ring between the two arcs of each air-gap element (the "AGE band") is not a region of the FEMM model; it
  becomes an air region of its own (part ``"gap"``) here – the later sliding interface between rotor and stator.
* ``half=True`` keeps only z >= 0 (symmetry plane at z = 0); only possible without a rotor offset.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from torqueforge.femm.model import ROTOR_GROUP, ROTOR_GROUPS, STATOR_GROUP, FemmModel

ROTOR, STATOR, GAP = "rotor", "stator", "gap"
PARTS = (ROTOR, STATOR, GAP)
AIR = "Air"
NO_MESH = "<No Mesh>"
ARC_STEP_DEG = 0.5  # discretisation of arcs in the 2D polygons (the CAD model rebuilds true arcs)
SMOOTH_DEG = 15.0  # a polyline turning by less than this at a node continues smoothly there (no corner)


@dataclass(frozen=True)
class AxialLayout:
    """Axial extents [mm]. Stator centred at z = 0, rotor centred at ``rotor_offset``."""

    stator_length: float
    rotor_length: float
    rotor_offset: float = 0.0
    end_space: float = 0.0
    half: bool = False

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.stator_length, self.rotor_length, self.rotor_offset,
                                                self.end_space)):
            raise ValueError("Lengths, rotor offset and end space must be finite numbers.")
        if self.stator_length <= 0 or self.rotor_length <= 0:
            raise ValueError("Stator and rotor length must be positive.")
        if self.end_space < 0:
            raise ValueError("The end space must not be negative.")
        if abs(self.rotor_offset) >= (self.stator_length + self.rotor_length) / 2:
            raise ValueError(f"A rotor offset of {self.rotor_offset:g} mm puts the rotor beside the stator: it must be "
                             f"below {(self.stator_length + self.rotor_length) / 2:g} mm (half the sum of the lengths).")
        if self.half and self.rotor_offset:
            raise ValueError("An axially half model (symmetry plane at z = 0) needs a centred rotor (offset 0).")

    def part_range(self, part: str) -> tuple[float, float]:
        """Axial extent of a part (``"gap"``: the whole domain)."""
        if part == STATOR:
            lo, hi = -self.stator_length / 2, self.stator_length / 2
        elif part == ROTOR:
            lo, hi = self.rotor_offset - self.rotor_length / 2, self.rotor_offset + self.rotor_length / 2
        else:
            return self.domain
        return (max(lo, 0.0), hi) if self.half else (lo, hi)

    @property
    def domain(self) -> tuple[float, float]:
        s, r = self.part_range(STATOR), self.part_range(ROTOR)
        lo, hi = min(s[0], r[0]) - self.end_space, max(s[1], r[1]) + self.end_space
        return (0.0, hi) if self.half else (lo, hi)

    @property
    def overhang(self) -> tuple[float, float]:
        """Rotor beyond the stator at the low and the high end [mm] (negative: the stator is longer there)."""
        s, r = self.part_range(STATOR), self.part_range(ROTOR)
        return (s[0] - r[0], r[1] - s[1])

    def slices(self) -> list[tuple[float, float]]:
        """Axial slices between all end faces (z ascending)."""
        zs = {*self.domain, *self.part_range(STATOR), *self.part_range(ROTOR)}
        zs = sorted(round(z, 9) for z in zs)
        return [(a, b) for a, b in itertools.pairwise(zs) if b - a > 1e-9]

    def contains(self, part: str, z0: float, z1: float) -> bool:
        lo, hi = self.part_range(part)
        return lo - 1e-9 <= z0 and z1 <= hi + 1e-9


@dataclass
class Region2D:
    """One region of the cross-section: a FEMM face with its block label (or an AGE band)."""

    index: int
    part: str
    material: str
    group: int
    magdir: float | str
    polygon: Polygon
    mesh_size: float = 0.0  # FEMM mesh size of the block label [mm] (0: automatic)


@dataclass
class Region:
    """One solid of the 3D model: a 2D polygon extruded over ``z0`` … ``z1``."""

    name: str
    part: str
    material: str
    group: int
    magdir: float | str
    polygon: Polygon
    z0: float
    z1: float
    active: bool  # inside the axial length of its part (False: air of the end region / overhang)
    source: tuple[int, ...] = ()  # indices of the Region2D it comes from

    @property
    def length(self) -> float:
        return self.z1 - self.z0

    @property
    def volume(self) -> float:
        return self.polygon.area * self.length


@dataclass
class Layout3D:
    axial: AxialLayout
    regions2d: list[Region2D]
    regions: list[Region]
    sector_deg: float
    corners: set = field(default_factory=set)  # rounded 2D points where the outlines have corners (``corner_nodes``)

    def volumes(self, active_only: bool = True) -> dict[str, float]:
        """Volume [mm³] per material (of the modelled section)."""
        out: dict[str, float] = {}
        for r in self.regions:
            if r.active or not active_only:
                out[r.material] = out.get(r.material, 0.0) + r.volume
        return out

    @property
    def volume(self) -> float:
        return sum(r.volume for r in self.regions)


def is_conductor(material: str) -> bool:
    """Coil sides and field coils (carry a source current density)."""
    return material.startswith(("Coil ", "Field "))


def part_of_group(group: int) -> str:
    return ROTOR if group in ROTOR_GROUPS else STATOR


def node_key(p) -> tuple[float, float]:
    return (round(p[0], 6), round(p[1], 6))


def _polar(r: float, th_deg: float) -> tuple[float, float]:  # as torqueforge.femm.model._polar (same nodes)
    t = math.radians(th_deg)
    return (r * math.cos(t), r * math.sin(t))


def _arc_points(r: float, th0: float, th1: float) -> list[tuple[float, float]]:
    n = max(2, math.ceil(abs(th1 - th0) / ARC_STEP_DEG))
    return [_polar(r, th0 + (th1 - th0) * k / n) for k in range(n + 1)]


def age_band(r_in: float, r_out: float, sector_deg: float) -> Polygon:
    """The ring between the arcs of an air-gap element (sector or full annulus)."""
    if sector_deg >= 360.0 - 1e-9:
        return Polygon(_arc_points(r_out, 0.0, 360.0)[:-1], [_arc_points(r_in, 0.0, 360.0)[:-1]])
    return Polygon(_arc_points(r_out, 0.0, sector_deg) + _arc_points(r_in, sector_deg, 0.0))


def regions_2d(model: FemmModel) -> list[Region2D]:
    """The labelled faces of the FEMM sketch plus one band per air-gap element."""
    sk = model.sketch
    faces = sk.faces(ARC_STEP_DEG)
    label_of: dict[int, object] = {}
    for lb in sk.labels:
        inside = [i for i, f in enumerate(faces) if f.contains(Point(lb.x, lb.y))]
        if not inside:
            raise ValueError(f"Block label {lb.material!r} at ({lb.x:.3f}, {lb.y:.3f}) lies in no closed region.")
        i = min(inside, key=lambda k: faces[k].area)
        if i in label_of:
            raise ValueError(f"Region {i} carries two block labels ({label_of[i].material!r}, {lb.material!r}).")
        label_of[i] = lb
    out = []
    for i, f in enumerate(faces):
        lb = label_of.get(i)
        if lb is None:
            if f.area >= 1e-6:
                raise ValueError(f"Closed region without a block label (area {f.area:.3g} mm²).")
            continue
        if lb.material == NO_MESH:  # AGE ring of a full model (rebuilt below) / inside an outer-rotor stator
            continue
        out.append(Region2D(len(out), part_of_group(lb.group), lb.material, lb.group, lb.magdir, f,
                            float(lb.mesh_size)))
    for a in model.ages:
        band = age_band(a["r_in"], a["r_out"], model.symmetry.angle_deg)
        out.append(Region2D(len(out), GAP, AIR, 0, 0.0, band, a["r_out"] - a["r_in"]))
    return out


def _polygons(g) -> list[Polygon]:
    if isinstance(g, Polygon):
        return [g] if not g.is_empty else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if not p.is_empty]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and not p.is_empty]


def build_layout(model: FemmModel, axial: AxialLayout) -> Layout3D:
    """Split the cross-section into regions and stack them over the axial slices. The rotor is turned to the rotor
    position of the 2D model (``rotor_angle_deg``, which FEMM applies in its air-gap element)."""
    regs = regions_2d(model)
    corners = corner_nodes(model.sketch)
    if abs(model.rotor_angle_deg) > 1e-12:
        from .rotor_motion import rotate_rotor

        regs, corners = rotate_rotor(regs, corners, model.rotor_angle_deg, model.symmetry)
    regions: list[Region] = []
    air_cache: dict[str, list[Polygon]] = {}
    for k, (z0, z1) in enumerate(axial.slices()):
        tag = f"z{k}"
        for part in PARTS:
            members = [r for r in regs if r.part == part]
            if not members:
                continue
            if part == GAP or axial.contains(part, z0, z1):
                for r in members:
                    regions.append(Region(f"{part}/{r.material}/{r.index}/{tag}", part, r.material, r.group,
                                          r.magdir, r.polygon, z0, z1, True, (r.index,)))
                continue
            # the part is absent in this slice: its outline is air, except the conductors (coil sides, field
            # coils), which continue straight through the end region as air conductors (no end windings: the
            # currents close at the end planes, as in 2D at infinity)
            conductors = [r for r in members if is_conductor(r.material)]
            rest = [r for r in members if not is_conductor(r.material)]
            for r in conductors:
                regions.append(Region(f"{part}/{r.material}/{r.index}/{tag}", part, r.material, r.group, 0.0,
                                      r.polygon, z0, z1, False, (r.index,)))
            if part not in air_cache:
                air_cache[part] = _polygons(unary_union([r.polygon for r in rest])) if rest else []
            group = ROTOR_GROUP if part == ROTOR else STATOR_GROUP
            src = tuple(r.index for r in rest)
            for j, poly in enumerate(air_cache[part]):
                regions.append(Region(f"{part}/{AIR}/end{j}/{tag}", part, AIR, group, 0.0, poly, z0, z1, False, src))
    return Layout3D(axial, regs, regions, model.symmetry.angle_deg, corners)


def corner_nodes(sketch, smooth_deg: float = SMOOTH_DEG) -> set:
    """Sketch nodes at which an outline has a corner: junctions of three or more edges, ends of arcs, and kinks
    sharper than ``smooth_deg`` between two segments. The other nodes lie inside a smooth polyline (e.g. a
    curved flux barrier drawn as a fine polygon), which the CAD model replaces by one smooth curve.
    (The AGE bands end on the nodes of the AGE arcs, which are corners.)"""
    incident: dict[tuple, list] = {}
    for s in sketch.segments:
        incident.setdefault(node_key(s.a), []).append((s.b[0] - s.a[0], s.b[1] - s.a[1]))
        incident.setdefault(node_key(s.b), []).append((s.a[0] - s.b[0], s.a[1] - s.b[1]))
    for a in sketch.arcs:
        incident.setdefault(node_key(a.a), []).append(None)
        incident.setdefault(node_key(a.b), []).append(None)
    corners = set()
    for key, dirs in incident.items():
        if len(dirs) != 2 or None in dirs:
            corners.add(key)
            continue
        (ux, uy), (vx, vy) = dirs  # both pointing away from the node: straight on = 180° between them
        cos = -(ux * vx + uy * vy) / (math.hypot(ux, uy) * math.hypot(vx, vy))
        if math.degrees(math.acos(max(-1.0, min(1.0, cos)))) > smooth_deg:
            corners.add(key)
    return corners


def default_end_space(model: FemmModel) -> float:
    """20 % of the outer radius of the model: room for the end-region field (and later the end windings)."""
    return 0.2 * max(math.hypot(*p) for p in model.sketch.nodes)
