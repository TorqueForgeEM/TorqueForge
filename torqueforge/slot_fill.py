"""Conductors drawn into a stator slot: round wires (circles) or hairpins (rectangles, parallel slots only).

For display only: the FEMM model keeps the homogenised coil sides. The size of a conductor follows from the
winding inputs, as everywhere else: A_Cu = k_Cu · A_slot / N_slot (bare copper; the resistance and the FEMM
ampere-turns use it).

The insulation enters only the fit of the conductors – whether they fit, and the k_Cu at which the slot is
full: the slot liner of thickness ``liner`` lines the whole slot perimeter (the usable slot is the slot shrunk by it; no
phase separator between the layers), the wire enamel of thickness ``enamel`` per side surrounds every conductor (round
wire: outer diameter d_Cu + 2·enamel; hairpin: the rectangle grows by 2·enamel in width and height).

All coordinates are in the frame of :class:`SlotSection`: the slot centred on the +y axis, the machine centre at the
origin. The left half (x < 0) is the counter-clockwise one and carries the top layer of a double-layer winding
(:meth:`torqueforge.winding.WindingLayout.slot_sides`), as in the FEMM model: round wires fill the two halves side by
side. A hairpin column has one conductor per row: its two layers are stacked, the top layer at the slot opening (the
layer names – top layer = go sides of the coils – are the same in every view, see :mod:`torqueforge.winding`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import shapely
from shapely.affinity import rotate
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

ROUND, HAIRPIN = "round", "hairpin"
ConductorShape = Literal["round", "hairpin"]
MAX_DRAWN_TURNS = 1500  # more conductors are not drawn: too small to see, and slow
_TOL = 1e-6
DEFAULT_LINER_MM = 0.25  # slot liner (e.g. aramid paper or an aramid–polyester laminate)
DEFAULT_ENAMEL_MM = 0.045  # enamel per side: about IEC 60317-0-1 grade 2 (maximum overall diameter) of 1 mm wire


@dataclass(frozen=True)
class SlotSection:
    """One slot of the reference stator surface (inner slots of a double-rotor stator) with its surroundings."""

    left: BaseGeometry  # coil side at x < 0
    right: BaseGeometry  # coil side at x > 0
    iron: BaseGeometry  # the slot's sector and both neighbours
    opening: BaseGeometry  # slot opening and tooth-tip taper
    slot_type: str  # "parallel_slot" or "parallel_tooth"
    yoke_up: bool  # the slot bottom lies at +y (False: outer slots, they open at +y)
    surfaces: int = 1  # slotted stator surfaces of the machine (2: double rotor with a yoke)

    @property
    def slot(self) -> BaseGeometry:
        return unary_union([self.left, self.right]).buffer(0)

    @property
    def area(self) -> float:
        return self.left.area + self.right.area

    @property
    def hairpin_possible(self) -> bool:
        return self.slot_type == "parallel_slot"

    def lined(self, liner: float) -> tuple[BaseGeometry, BaseGeometry, BaseGeometry]:
        """(slot, left half, right half) inside a slot liner of thickness ``liner`` [mm] along the slot perimeter."""
        if liner <= 0:
            return self.slot, self.left, self.right
        inner = self.slot.buffer(-liner, join_style="mitre")
        return inner, self.left.intersection(inner), self.right.intersection(inner)


def slot_section(polys: dict, para: dict, n_slot: int) -> SlotSection:
    """The first slot from ``generate_stator(..., num_slots=1)``, turned onto the +y axis."""
    sides = para["coil_sides"]
    surface = sides[0]["stator_side"]
    coils = {cs["side"]: cs["geometry"] for cs in sides if cs["stator_side"] == surface}
    center = unary_union(list(coils.values())).centroid
    turn = 90.0 - math.degrees(math.atan2(center.y, center.x))
    around = lambda g: rotate(g, turn, origin=(0.0, 0.0))
    pitch = 360.0 / n_slot
    iron = unary_union([rotate(polys["iron"], turn + k * pitch, origin=(0.0, 0.0)).buffer(1e-6) for k in (-1, 0, 1)])
    slot = unary_union(list(coils.values()))
    # only the opening of this slot (double rotor with a yoke: the other surface has its own slots)
    openings = unary_union([polys["slot_air"], polys["wedge"]])
    opening = unary_union([g for g in getattr(openings, "geoms", [openings]) if g.distance(slot) < 1e-3])
    return SlotSection(
        left=around(coils["left"]), right=around(coils["right"]), iron=iron, opening=around(opening),
        slot_type=para.get("slot_params", {}).get("slot_type", "parallel_tooth"),
        yoke_up=surface != "outer", surfaces=len({cs["stator_side"] for cs in sides}))


@dataclass(frozen=True)
class SlotConductors:
    """The conductors of one slot. ``centers``: (n, 2) array; ``layers``: per conductor 0 (top layer / single layer)
    or 1 (bottom layer). Round: ``width`` = ``height`` = wire diameter; hairpin: the rectangle."""

    shape: ConductorShape
    centers: np.ndarray
    layers: np.ndarray
    width: float
    height: float
    turns: int  # N_slot asked for (``placed`` may be fewer)
    copper_area: float  # A_Cu of one conductor that the winding inputs ask for [mm²]
    clearance: float = 0.0  # hairpin: free space between the insulated conductors and to the slot liner [mm]
    max_fill: float | None = None  # hairpin: k_Cu at which the slot is full, if the asked one does not fit
    not_drawn: bool = False  # more than MAX_DRAWN_TURNS
    enamel: float = 0.0  # insulation of a conductor per side [mm] (``width`` and ``height`` are the bare copper)
    liner: float = 0.0  # slot liner [mm]

    @property
    def placed(self) -> int:
        return len(self.centers)

    @property
    def outer_width(self) -> float:
        """Width (round wire: diameter) of a conductor with its enamel [mm]."""
        return self.width + 2 * self.enamel

    @property
    def outer_height(self) -> float:
        return self.height + 2 * self.enamel


def _empty(shape: ConductorShape, turns: int, area: float, width: float = 0.0, height: float = 0.0,
           **extra) -> SlotConductors:
    return SlotConductors(shape, np.empty((0, 2)), np.empty(0, dtype=int), width, height, turns, area, **extra)


def _hex_fill(region: BaseGeometry, n: int, d: float, yoke_up: bool) -> np.ndarray:
    """Up to ``n`` centres of circles of diameter ``d`` inside ``region``, on a hexagonal grid as wide as it can be
    for all of them to fit (the conductors spread over the slot) and filled from the slot bottom – in rows without
    an empty row between them (a slot narrowing towards the opening must not leave the last wire one row
    apart); the wire diameter is never changed."""
    inner = region.buffer(-d / 2 - _TOL)
    if n <= 0 or inner.is_empty:
        return np.empty((0, 2))
    x0, y0, x1, y1 = inner.bounds
    towards_opening = -1.0 if yoke_up else 1.0
    # just inside: a point on the boundary of ``inner`` does not count as contained, the first row would be lost
    x_mid, y_start = (x0 + x1) / 2, (y1 if yoke_up else y0) + towards_opening * _TOL

    def grid(pitch: float, hexagonal: bool, x_shift: float, y_shift: float) -> tuple[np.ndarray, np.ndarray]:
        """The grid points inside and their row numbers (0: the row at the slot bottom)."""
        row_pitch = pitch * math.sqrt(3) / 2 if hexagonal else pitch
        rows = int((y1 - y0) / row_pitch) + 2
        cols = int((x1 - x0) / pitch) + 2
        pts = []
        for r in range(rows):
            y = y_start + towards_opening * (r + y_shift) * row_pitch
            shift = x_shift + (0.5 if hexagonal and r % 2 else 0.0)
            pts.append(np.column_stack((x_mid + (np.arange(-cols, cols + 1) + shift) * pitch, np.full(2 * cols + 1, y))))
        row_of = np.repeat(np.arange(rows), 2 * cols + 1)
        pts = np.vstack(pts)
        inside = shapely.contains_xy(inner, pts[:, 0], pts[:, 1])
        return pts[inside], row_of[inside]

    def first(pts: np.ndarray) -> np.ndarray:  # the n nearest the slot bottom, in a row those in the middle
        return np.lexsort((np.abs(pts[:, 0] - x_mid), towards_opening * pts[:, 1]))[:n]

    wide = max(d, 1.1 * math.sqrt(2 / math.sqrt(3) * region.area / n))
    best = np.empty((0, 2))
    chosen = gapped = None
    # the widest grid that holds all of them in rows without a gap; square: a narrow slot has room for one column
    for pitch, *grid_args in product(np.linspace(wide, d * (1 + _TOL), 40), (True, False), (0.0, 0.5), (0.0, 0.5)):
        pts, rows = grid(float(pitch), *grid_args)
        if len(pts) > len(best):
            best = pts
        if len(pts) < n:
            continue
        sel = first(pts)
        used = np.unique(rows[sel])
        if used[-1] - used[0] + 1 == len(used):
            chosen = pts[sel]
            break
        if gapped is None:  # (all of them fit, but with an empty row: if no grid avoids it)
            gapped = pts[sel]
    if chosen is None and gapped is None:
        # no regular grid holds them all: rows packed one by one, each as full as its width allows (a slot that
        # narrows towards the opening: two wires per row at the bottom, one further up – no grid has that)
        rows_fill = _row_fill(inner, n, d, towards_opening)
        if len(rows_fill) > len(best):
            return rows_fill
    if chosen is None:
        chosen = gapped if gapped is not None else best[first(best)]
    return _onto_slot_bottom(inner, chosen, -towards_opening)


def _row_fill(inner: BaseGeometry, n: int, d: float, towards_opening: float) -> np.ndarray:
    """Up to ``n`` centres (inside ``inner``, the region of the centres) in rows from the slot bottom: every row as close
    to the one before as the wires allow (√3/2·d where they interleave, else d) with as many wires as its width holds,
    centred. The next row is chosen by three rules (the denser one – wires per advance –, the closer one, the fuller
    one); the rule that places the most wires is taken."""
    x0, y0, x1, y1 = inner.bounds
    y_first = (y1 if towards_opening < 0 else y0) + towards_opening * _TOL

    def row(yy: float, prev: np.ndarray | None) -> np.ndarray:
        """The most wires that fit on the line y = yy without touching the row before."""
        cut = inner.intersection(LineString([(x0 - 1.0, yy), (x1 + 1.0, yy)]))
        segments = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "LineString" and not g.is_empty]
        out = []
        for seg in segments:
            a, b = seg.bounds[0], seg.bounds[2]
            for k in range(int((b - a) / d + _TOL) + 1, 0, -1):
                xs = 0.5 * (a + b) + (np.arange(k) - (k - 1) / 2) * d
                if prev is None or not len(prev) or np.min(np.hypot(xs[:, None] - prev[None, :, 0],
                                                                    yy - prev[None, :, 1])) >= d * (1 - 1e-9):
                    out += [(x, yy) for x in xs]
                    break
        return np.array(out).reshape(-1, 2)

    first = row(y_first, None)
    if not len(first):
        return np.empty((0, 2))
    rules = (lambda c, dy: (c / dy, -dy), lambda c, dy: (-dy, c), lambda c, dy: (c, -dy))  # denser, closer, fuller
    best = first
    for rule in rules:
        y, rows, prev = y_first, [first], first
        while sum(map(len, rows)) < n:
            options = []
            for dy in (math.sqrt(3) / 2 * d, d):
                cand = row(y + towards_opening * dy, prev)
                if len(cand):
                    options.append((rule(len(cand), dy), cand, dy))
            if not options:
                break
            _, cand, dy = max(options, key=lambda o: o[0])
            y += towards_opening * dy
            rows.append(cand)
            prev = cand
        pts = np.vstack(rows)
        if len(pts) > len(best):
            best = pts
        if len(best) >= n:
            break
    return best[np.lexsort((np.abs(best[:, 0] - 0.5 * (x0 + x1)), towards_opening * best[:, 1]))][:n]


def _onto_slot_bottom(inner: BaseGeometry, pts: np.ndarray, direction: float) -> np.ndarray:
    """All wires moved together along y towards the slot bottom until the first one touches it – or the slot wall,
    where a slot narrows towards its bottom (the slot is convex: the wires fit up to one distance)."""
    if not len(pts):
        return pts
    _, y0, _, y1 = inner.bounds
    fits = lambda dy: shapely.contains_xy(inner, pts[:, 0], pts[:, 1] + direction * dy).all()
    lo, hi = 0.0, y1 - y0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return pts + np.array([0.0, direction * lo])


def round_wires(section: SlotSection, turns: int, k_cu: float, single_layer: bool, liner: float = 0.0,
                enamel: float = 0.0) -> SlotConductors:
    """Circles of the bare wire diameter d with the copper area A_Cu, placed with their enamel (outer diameter
    d + 2·enamel) inside the slot liner. Double layer: side by side (as the coil sides of the model). The diameter stays
    true to scale: if they do not all fit, ``placed`` < ``turns``."""
    area = k_cu * section.area / max(turns, 1)
    d = 2 * math.sqrt(area / math.pi)
    extra = {"enamel": float(enamel), "liner": float(liner)}
    if turns > MAX_DRAWN_TURNS:
        return _empty(ROUND, turns, area, d, d, not_drawn=True, **extra)
    slot, left, right = section.lined(liner)
    d_out = d + 2 * enamel
    if single_layer:
        centers = _hex_fill(slot, turns, d_out, section.yoke_up)
        layers = np.zeros(len(centers), dtype=int)
    else:
        top = _hex_fill(left, (turns + 1) // 2, d_out, section.yoke_up)
        bottom = _hex_fill(right, turns // 2, d_out, section.yoke_up)
        centers = np.vstack((top, bottom))
        layers = np.concatenate((np.zeros(len(top), dtype=int), np.ones(len(bottom), dtype=int)))
    return SlotConductors(ROUND, centers, layers, d, d, turns, area, **extra)


def _column(slot: BaseGeometry, g: float, turns: int) -> tuple[float, float, float] | None:
    """Rectangles of a radial column with the clearance ``g`` all around: (width, height, y of the lower edge)."""
    inner = slot.buffer(-g, join_style="mitre") if g > 0 else slot
    if inner.is_empty:
        return None
    x0, y0, x1, y1 = inner.bounds
    half = 0.5 * (x1 - x0) * (1 - 1e-6)
    y_lo, y_hi = y0, y1
    for x in (-half, half):  # both side edges of the column have to stay inside (corner radius, curved bottom)
        cut = inner.intersection(LineString([(x, y0 - 1.0), (x, y1 + 1.0)]))
        if cut.is_empty:
            return None
        y_lo, y_hi = max(y_lo, cut.bounds[1]), min(y_hi, cut.bounds[3])
    height = (y_hi - y_lo - (turns - 1) * g) / turns
    return (2 * half, height, y_lo) if height > 0 else None


def hairpins(section: SlotSection, turns: int, k_cu: float, single_layer: bool, liner: float = 0.0,
             enamel: float = 0.0) -> SlotConductors:
    """One radial column of ``turns`` rectangles with the copper area A_Cu, spread evenly: the same clearance
    between the insulated conductors (copper + 2·enamel in width and height) and to the slot liner. If A_Cu does not
    fit (corner radius, curved bottom, high k_Cu, insulation) the column fills the slot and ``max_fill`` is the k_Cu it
    reaches. Double layer: the half towards the opening is the top layer."""
    area = k_cu * section.area / max(turns, 1)
    extra = {"enamel": float(enamel), "liner": float(liner)}
    if turns > MAX_DRAWN_TURNS:
        return _empty(HAIRPIN, turns, area, not_drawn=True, **extra)
    slot = section.lined(liner)[0]

    def copper(g: float) -> float:  # copper of one conductor: the rectangle of the column less its enamel
        column = _column(slot, g, turns)
        return max(column[0] - 2 * enamel, 0.0) * max(column[1] - 2 * enamel, 0.0) if column else 0.0

    if slot.is_empty or copper(0.0) <= 0.0:
        return _empty(HAIRPIN, turns, area, **extra)
    max_fill = None
    g = 0.0
    if copper(0.0) >= area:
        lo, hi = 0.0, 0.5 * (slot.bounds[2] - slot.bounds[0])
        for _ in range(50):  # the copper area shrinks with the clearance
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if copper(mid) >= area else (lo, mid)
        g = lo
    else:
        max_fill = copper(0.0) * turns / section.area
    width, height, y_lo = _column(slot, g, turns)  # (with the enamel)
    ys = y_lo + (np.arange(turns) + 0.5) * height + np.arange(turns) * g
    from_opening = ys if section.yoke_up else ys[::-1]  # the first ones lie next to the slot opening
    layers = np.zeros(turns, dtype=int)
    if not single_layer:
        layers[(turns + 1) // 2:] = 1
    return SlotConductors(HAIRPIN, np.column_stack((np.zeros(turns), from_opening)), layers, width - 2 * enamel,
                          height - 2 * enamel, turns, area, clearance=g, max_fill=max_fill, **extra)


def achievable_fill(section: SlotSection, shape: ConductorShape, turns: int, single_layer: bool, liner: float = 0.0,
                    enamel: float = 0.0) -> float | None:
    """The highest k_Cu at which all ``turns`` conductors fit with their enamel inside the slot liner – round wires: on
    the packing of the drawing (to 0.001), hairpins: the column without clearance. None: not drawn."""
    if turns > MAX_DRAWN_TURNS or turns < 1:
        return None
    if shape == HAIRPIN:
        slot = section.lined(liner)[0]
        column = None if slot.is_empty else _column(slot, 0.0, turns)
        if not column:
            return 0.0
        return turns * max(column[0] - 2 * enamel, 0.0) * max(column[1] - 2 * enamel, 0.0) / section.area
    fits = lambda k: round_wires(section, turns, k, single_layer, liner, enamel).placed >= turns
    lo, hi = 0.0, 1.0
    while hi - lo > 1e-3:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return lo


def insulation_text(liner: float, enamel: float) -> str:
    """What the fit check includes (warnings, notes)."""
    return f"with slot liner {liner:g} mm and enamel {enamel:g} mm per side"


MIN_HAIRPIN_MM = 0.5  # thinner rectangular conductors are not made as hairpins
MAX_HAIRPIN_ASPECT = 10.0  # nor flatter ones (width / height)


def hairpin_problem(fill: SlotConductors) -> str:
    """Why the hairpin conductors are implausible ("" if they are not): thinner than ``MIN_HAIRPIN_MM`` or flatter
    than ``MAX_HAIRPIN_ASPECT`` (e.g. N_c = 40 in a parallel slot: 5.3 × 0.27 mm)."""
    if fill.shape != HAIRPIN or not fill.placed or fill.width <= 0 or fill.height <= 0:
        return ""
    thin, aspect = min(fill.width, fill.height), max(fill.width, fill.height) / min(fill.width, fill.height)
    if thin >= MIN_HAIRPIN_MM and aspect <= MAX_HAIRPIN_ASPECT:
        return ""
    return (f"Hairpin conductors of {fill.width:.2f} × {fill.height:.2f} mm are implausible as hairpins (thinner than "
            f"{MIN_HAIRPIN_MM:g} mm or aspect ratio above {MAX_HAIRPIN_ASPECT:g}): fewer turns per coil or round wire.")


def conductors(section: SlotSection, shape: ConductorShape, turns: int, k_cu: float, single_layer: bool,
               liner: float = 0.0, enamel: float = 0.0) -> SlotConductors:
    return (hairpins if shape == HAIRPIN else round_wires)(section, turns, k_cu, single_layer, liner, enamel)
