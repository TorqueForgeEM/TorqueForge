"""Resolved stator conductors: the homogenised coil sides of the FEMM model replaced by the individual conductors.

Every slot of the model (the two coil-side faces of the sketch) is split into its conductors – hairpins (one radial
column of rectangles) or round wires (circles on a hexagonal grid), drawn by :mod:`torqueforge.slot_fill` exactly as
the Winding panel shows them – and the insulation/air between them. The conductors are separate regions of the mesh;
their size follows from the winding inputs (A_Cu = k_Cu·A_slot / N_slot, per strand ÷ strands in hand).

Each conductor carries the current of its turn: ``f_j·i_p`` with the current ``i_p`` of its parallel path and
``f_j = b_j / n_strands`` (b_j = ±1 the orientation of its coil side). The paths are either

* **equivalent** (default): the ``a`` parallel paths of a phase are identical (each carries i_k/a; they are then
  lumped into one path per phase with ``f_j = b_j/(a·n_strands)``) – no circulating currents; or
* **layers**: path ``p`` of a phase consists of the conductors at the radial positions ``p·N_side/a …`` of every
  coil side (a radially split, untransposed winding) – the path currents follow from the circuit and carry
  circulating currents.

Strands in hand of one turn (round wire) are either

* **transposed** (default): they carry equal currents (ideal transposition – every strand takes every position in
  the slot along the coil, the strand EMFs are equal); or
* **bundled**: the strands of a turn form a compact bundle in the coil side (as round as possible – aspect
  ratio 1) and are connected in parallel at the ends of
  the active length without transposition: they share the voltage, only their sum is the turn current, so the
  different EMFs of their positions drive circulating currents inside the bundle.
  An upper bound for random-wound wires, whose strands change their places along the coil.

Units: mm in the geometry (as the FEMM sketch), SI in the data of :class:`ResolvedWinding`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from torqueforge.femm.model import STATOR_GROUP, FemmModel
from torqueforge.slot_fill import HAIRPIN, ROUND, SlotSection, hairpins

MU0 = 4e-7 * math.pi
COPPER = "Conductor"  # material name of the conductor regions (non-magnetic: not in FemmModel.materials)
INSULATION = "Air"
PATHS = ("equivalent", "layers")
BUNDLES = ("transposed", "bundled")
SHAPES = (HAIRPIN, ROUND)


@dataclass(frozen=True)
class WindingDetail:
    """How the stator winding is resolved (and the data its circuit needs)."""

    shape: str = HAIRPIN  # "hairpin" | "round"
    k_cu: float = 0.45  # copper fill factor (A_Cu of a conductor = k_Cu·A_slot/(N_slot·strands))
    strands: int = 1  # parallel wires per turn (round wire); equal currents (ideal transposition)
    sigma: float = 4.4e7  # conductivity of the conductor at its temperature [S/m]
    paths: str = "equivalent"  # "equivalent" | "layers" (see the module docstring)
    bundles: str = "transposed"  # strands in hand: "transposed" | "bundled" (see the module docstring)
    r_end_phase: float = 0.0  # end-winding resistance per phase [Ω] (circuit of the paths; 2D has no end windings)
    l_end_phase: float = 0.0  # end-winding leakage inductance per phase [H]
    mesh_order: float = 13.0  # the mesh in the conductors resolves the skin depth at this harmonic of f1
    per_delta: float = 2.0  # elements per skin depth
    min_across: int = 3  # elements across the smaller conductor dimension at least

    def key(self) -> tuple:
        return tuple(sorted(self.__dict__.items()))


def skin_depth(sigma: float, f_hz: float) -> float:
    """[m]"""
    return math.sqrt(2.0 / (2 * math.pi * f_hz * MU0 * sigma)) if f_hz > 0 and sigma > 0 else math.inf


def conductor_sigma(conductor: str = "copper", temp_c: float = 100.0) -> float:
    """Conductivity [S/m] of the winding conductor of TorqueForge at ``temp_c``."""
    from torqueforge.femm.copper import copper_resistivity

    return 1.0 / copper_resistivity(temp_c, conductor)


def end_winding_resistance(inp: dict) -> float:
    """End-winding resistance per phase [Ω] of TorqueForge's resistance estimate (the end-winding share of the mean
    turn, × the calibration factor k_R); 0 if it cannot be estimated."""
    from torqueforge import core
    from torqueforge.femm.copper import phase_resistance

    try:
        exc, loss = core.excitation_values(inp), core.loss_values(inp)
        rs = phase_resistance(core.femm_geom(inp), core.layout_of(inp), exc, float(core.femm_values(inp)["stack_length"]),
                              exc["cu_fill"], loss["cu_temp"], loss["cu_end_factor"],
                              loss.get("winding_conductor", "copper"), type_id=inp["type_id"])
    except Exception:  # noqa: BLE001 – no estimate (e.g. current-density excitation)
        return 0.0
    return float(rs["R_s"] * 2 * rs["end_winding_mm"] / rs["turn_length_mm"] * float(loss.get("cal_rs", 1.0)))


def detail_from_inputs(inp: dict, *, shape: str = HAIRPIN, strands: int | None = None, paths: str = "equivalent",
                       **kw) -> WindingDetail:
    """The :class:`WindingDetail` of a TorqueForge input set: k_Cu, the strands in hand (Windings tab; ``strands``
    overrides them), the conductor and its temperature (Losses tab), the end-winding resistance of the resistance
    estimate."""
    from torqueforge import core

    exc, loss = core.excitation_values(inp), core.loss_values(inp)
    sigma = conductor_sigma(loss.get("winding_conductor", "copper"), float(loss.get("cu_temp", 100.0)))
    strands = int(exc.get("strands", 1) if strands is None else strands)
    return WindingDetail(shape=shape, k_cu=float(exc.get("cu_fill", 0.45)), strands=strands, sigma=sigma,
                         paths=paths, r_end_phase=end_winding_resistance(inp), **kw)


# ---------------------------------------------------------------------------------------------- geometry
@dataclass
class SlotConductor:
    polygon: Polygon  # [mm], model frame
    slot: tuple  # (slot index, outer surface)
    side: int  # 0: left coil side (top layer), 1: right (bottom layer)
    rank: int  # radial position within its coil side (0 next to the slot opening)
    phase: int
    sign: float  # orientation b_j of its coil side
    path: int = 0  # global path index (filled by ``assign_paths``)
    frac: float = 1.0  # conductor current / path current (incl. the sign)
    region: int = -1  # index of its Region2D
    turn: int = -1  # turn of its coil side (0 next to the opening; the strands of a turn share it)
    bundle: int = -1  # bundled strands in hand: global index of its bundle (−1: transposed / one strand)


@dataclass
class SlotLayout:
    """Conductors of the modelled slots (geometry stage)."""

    conductors: list[SlotConductor]
    insulation: dict  # slot key -> region index of the insulation face
    slot_polygons: dict  # slot key -> polygon of the whole slot [mm]
    n_paths: int
    path_phase: np.ndarray  # (P,) phase of every path
    parallel_paths: int  # a of the model
    lumped: bool  # equivalent paths lumped into one per phase
    strands: int
    shape: str
    conductor_size_mm: tuple  # (width, height) of a hairpin / (d, d) of a round wire
    mesh_size_mm: float
    corners: set = field(default_factory=set)  # node keys of conductor corners (rectangles)


def _coil_regions(model: FemmModel, regs) -> dict:
    """Coil side -> its Region2D (the face containing the side's label point, with its group)."""
    out = {}
    for cs in model.coil_sides:
        pt = Point(cs.point)
        cand = [r for r in regs if r.group == cs.group and r.polygon.buffer(1e-9).contains(pt)]
        if len(cand) != 1:
            raise ValueError(f"Coil side of slot {cs.slot} ({cs.side}): no unique region of the sketch.")
        out[(cs.slot, cs.group >= 20, cs.side)] = (cs, cand[0])
    return out


def resolve_slots(model: FemmModel, regs, detail: WindingDetail, f1_hz: float):
    """The regions of the model with every slot split into conductors and insulation: ``(regions, SlotLayout)``.
    ``f1_hz``: electrical frequency of the run (sets the mesh in the conductors, see ``WindingDetail.mesh_order``)."""
    from torqueforge3d.layout import Region2D, node_key

    if model.excitation.get("mode", "turns_current") != "turns_current":
        raise ValueError("Resolved conductors need the excitation 'turns and current' (Operating Point tab).")
    if detail.shape not in SHAPES:
        raise ValueError(f"Unknown conductor shape {detail.shape!r}.")
    if detail.paths not in PATHS:
        raise ValueError(f"Unknown path arrangement {detail.paths!r}.")
    n_slot = 2.0 * float(model.turns_per_side)
    if abs(n_slot - round(n_slot)) > 1e-9 or n_slot < 1:
        raise ValueError(f"Resolved conductors need a whole number of conductors per slot (N_slot = {n_slot:g}).")
    n_slot = round(n_slot)
    strands = max(1, int(detail.strands)) if detail.shape == ROUND else 1
    a = max(1, int(model.parallel_paths))
    sides = _coil_regions(model, regs)
    slots = sorted({(k[0], k[1]) for k in sides})
    single = all(sides[(s, o, "left")][0].phase == sides[(s, o, "right")][0].phase
                 and sides[(s, o, "left")][0].sign == sides[(s, o, "right")][0].sign for s, o in slots)
    r_ages = [0.5 * (float(g["r_in"]) + float(g["r_out"])) for g in model.ages]
    delta = skin_depth(detail.sigma, detail.mesh_order * f1_hz)
    used = {id(sides[k][1]) for k in sides}
    out = [r for r in regs if id(r) not in used]
    nxt = max(r.index for r in regs) + 1
    conductors: list[SlotConductor] = []
    insulation, slot_polys = {}, {}
    corners: set = set()
    size = (0.0, 0.0)
    h_mesh = math.inf
    for s, o in slots:
        (cs_l, reg_l), (cs_r, reg_r) = sides[(s, o, "left")], sides[(s, o, "right")]
        slot_poly = unary_union([reg_l.polygon, reg_r.polygon])
        if slot_poly.geom_type != "Polygon":
            raise ValueError(f"Slot {s}: the coil sides do not form one region.")
        c = slot_poly.centroid
        theta = math.degrees(math.atan2(c.y, c.x))
        turn = 90.0 - theta
        r_c = math.hypot(c.x, c.y)
        r_gap = min(r_ages, key=lambda r: abs(r - r_c))
        sec = SlotSection(left=rotate(reg_l.polygon, turn, origin=(0, 0)),
                          right=rotate(reg_r.polygon, turn, origin=(0, 0)), iron=Polygon(), opening=Polygon(),
                          slot_type="parallel_slot", yoke_up=r_c > r_gap)
        if detail.shape == HAIRPIN:
            fill = hairpins(sec, n_slot, detail.k_cu, single)
            if fill.placed == 0 or (fill.max_fill is not None and fill.max_fill < 0.5 * detail.k_cu):
                raise ValueError("Hairpins need parallel-sided slots (Stator: slot type 'Parallel Slot').")
            if fill.max_fill is not None:
                raise ValueError(f"The hairpins do not fit with k_Cu = {detail.k_cu:g} (at most "
                                 f"{fill.max_fill:.3f} in slot {s}).")
            shapes = [box(x - fill.width / 2, y - fill.height / 2, x + fill.width / 2, y + fill.height / 2)
                      for x, y in fill.centers]
            size = (fill.width, fill.height)
            h_c = min(min(fill.width, fill.height) / detail.min_across, delta * 1e3 / detail.per_delta)
        else:
            fill = _round_wires(sec, n_slot * strands, detail.k_cu, single)
            shapes = [Point(x, y).buffer(fill.width / 2, quad_segs=12) for x, y in fill.centers]
            size = (fill.width, fill.width)
            # at least ROUND_SEGMENTS chords around a wire: the chords cut the copper area by (2π/n)²/6 (1.1 %)
            h_c = min(math.pi * fill.width / ROUND_SEGMENTS, delta * 1e3 / detail.per_delta)
        if fill.placed < fill.turns:
            raise ValueError(f"Only {fill.placed} of {fill.turns} conductors fit into slot {s} "
                             f"(k_Cu = {detail.k_cu:g}, with the clearance between the wires).")
        h_mesh = min(h_mesh, h_c)
        layers = np.asarray(fill.layers)
        # radial position within the coil side: hairpins come ordered from the opening; round wires by the
        # distance from the opening (the opening lies at small y when the yoke is up)
        ys = np.asarray(fill.centers)[:, 1] * (1.0 if sec.yoke_up else -1.0)
        ranks = np.zeros(len(layers), dtype=int)
        for side in (0, 1):
            idx = np.flatnonzero(layers == side)
            ranks[idx[np.argsort(ys[idx], kind="stable")]] = np.arange(len(idx))
        for k, shp in enumerate(shapes):
            poly = rotate(shp, -turn, origin=(0, 0))
            cs = cs_l if layers[k] == 0 else cs_r
            conductors.append(SlotConductor(poly, (s, o), int(layers[k]), int(ranks[k]), cs.phase, float(cs.sign)))
            if detail.shape == HAIRPIN:
                corners.update(node_key(p) for p in poly.exterior.coords)
        ins = slot_poly.difference(unary_union([cd.polygon for cd in conductors if cd.slot == (s, o)]))
        if ins.geom_type != "Polygon":
            raise ValueError(f"Slot {s}: a conductor touches the slot wall.")
        insulation[(s, o)] = nxt
        out.append(Region2D(nxt, reg_l.part, INSULATION, STATOR_GROUP, 0.0, ins,
                            max(reg_l.mesh_size, reg_r.mesh_size)))
        nxt += 1
        slot_polys[(s, o)] = slot_poly
    for cd in conductors:
        cs_group = 10 + 2 * cd.phase + (0 if cd.sign > 0 else 1) + (10 if cd.slot[1] else 0)
        cd.region = nxt
        out.append(Region2D(nxt, "stator", COPPER, cs_group, 0.0, cd.polygon, h_mesh))
        nxt += 1
    if detail.bundles not in BUNDLES:
        raise ValueError(f"Unknown strand arrangement {detail.bundles!r}.")
    assign_turns(conductors, strands, compact=detail.shape == ROUND and detail.bundles == "bundled")
    n_paths, path_phase, lumped = assign_paths(conductors, detail.paths, a, strands, n_slot, single)
    lay = SlotLayout(conductors, insulation, slot_polys, n_paths, path_phase, a, lumped, strands, detail.shape,
                     size, h_mesh, corners)
    return out, lay


ROUND_SEGMENTS = 24  # mesh: elements around the circumference of a round wire at least
ENAMEL = 0.03  # round wire: clearance between the copper of two wires and to the wall, × d (at least ENAMEL_MIN)
ENAMEL_MIN = 0.02  # [mm]


def _round_wires(sec: SlotSection, wires: int, k_cu: float, single: bool):
    """The round wires of the Winding panel (same diameter A_Cu = k_Cu·A_slot/wires, hexagonal grid filled from
    the slot bottom), placed with a clearance (enamel): the panel packs them touching, which no mesh resolves."""
    from torqueforge.slot_fill import SlotConductors, _hex_fill

    area = k_cu * sec.area / max(wires, 1)
    d = 2 * math.sqrt(area / math.pi)
    grid = d + max(ENAMEL * d, ENAMEL_MIN)
    if single:
        centers = _hex_fill(sec.slot, wires, grid, sec.yoke_up)
        layers = np.zeros(len(centers), dtype=int)
    else:
        top = _hex_fill(sec.left, (wires + 1) // 2, grid, sec.yoke_up)
        bottom = _hex_fill(sec.right, wires // 2, grid, sec.yoke_up)
        centers = np.vstack((top, bottom))
        layers = np.concatenate((np.zeros(len(top), dtype=int), np.ones(len(bottom), dtype=int)))
    return SlotConductors(ROUND, centers, layers, d, d, wires, area)


def assign_turns(conductors: list[SlotConductor], strands: int, compact: bool) -> None:
    """The turn of every conductor in its coil side (``turn``, 0 next to the slot opening) and, for ``compact``
    bundled strands, its bundle (``bundle``, global): the ``strands`` wires of a turn are either consecutive in the
    order from the opening (a row of the hexagonal grid) or, compact, a balanced clustering of the coil side's
    wires into groups as round as possible (assignment of the wires to the bundle centres, iterated)."""
    from scipy.optimize import linear_sum_assignment

    sides: dict = {}
    for cd in conductors:
        sides.setdefault((cd.slot, cd.side), []).append(cd)
    n_bundle = 0
    for key in sorted(sides, key=str):
        cds = sorted(sides[key], key=lambda c: c.rank)
        groups = [list(range(k, min(k + strands, len(cds)))) for k in range(0, len(cds), max(strands, 1))]
        if compact and strands > 1 and len(groups) > 1:
            xy = np.array([[c.polygon.centroid.x, c.polygon.centroid.y] for c in cds])
            sizes = [len(g) for g in groups]
            cols = np.repeat(np.arange(len(groups)), sizes)  # one column per place in a bundle
            cent = np.array([xy[g].mean(axis=0) for g in groups])
            lab = cols.copy()
            for _ in range(100):
                cost = ((xy[:, None, :] - cent[None, cols, :]) ** 2).sum(axis=2)
                _r, c = linear_sum_assignment(cost)
                new_lab = cols[c]
                if np.array_equal(new_lab, lab):
                    break
                lab = new_lab
                cent = np.array([xy[lab == b].mean(axis=0) for b in range(len(groups))])
            ranks = np.array([c.rank for c in cds], float)
            order = np.argsort([ranks[lab == b].mean() for b in range(len(groups))], kind="stable")
            groups = [list(np.flatnonzero(lab == b)) for b in order]
        for t, g in enumerate(groups):
            for i in g:
                cds[i].turn = t
                if compact and strands > 1:
                    cds[i].bundle = n_bundle
            if compact and strands > 1:
                n_bundle += 1


def assign_paths(conductors: list[SlotConductor], mode: str, a: int, strands: int, n_slot: int, single: bool):
    """Path index and current fraction of every conductor: ``(n_paths, path_phase, lumped)``."""
    if mode == "equivalent" or a == 1:
        for cd in conductors:
            cd.path = cd.phase
            cd.frac = cd.sign / (a * strands)
        return 3, np.arange(3), True
    per_side = n_slot if single else n_slot // 2  # turns of one coil side
    if per_side % a:
        raise ValueError(f"'layers' paths: the {per_side} turns of a coil side do not split into {a} paths.")
    for cd in conductors:
        turn = cd.turn if cd.turn >= 0 else cd.rank // strands
        cd.path = cd.phase * a + turn * a // per_side
        cd.frac = cd.sign / strands
    return 3 * a, np.repeat(np.arange(3), a), False


# ---------------------------------------------------------------------------------------------- mesh stage
@dataclass
class ResolvedWinding:
    """The conductors of the mesh (attached to :class:`~torqueforge_transient.machine.Machine` as ``winding``)."""

    detail: WindingDetail
    cond_of_element: np.ndarray  # (M,) conductor index, −1 elsewhere
    elements: list  # per conductor: element indices
    area: np.ndarray  # (n,) [m²] (of the mesh)
    phase: np.ndarray  # (n,)
    sign: np.ndarray  # (n,) b_j
    path: np.ndarray  # (n,) global path index
    frac: np.ndarray  # (n,) conductor current / path current
    slot: list  # (n,) slot key
    side: np.ndarray
    rank: np.ndarray
    n_paths: int
    path_phase: np.ndarray  # (P,)
    lumped: bool
    parallel_paths: int
    strands: int
    slot_keys: list  # slot keys in a fixed order
    slot_elements: list  # per slot: elements (insulation + conductors)
    conductor_size_mm: tuple = (0.0, 0.0)
    mesh_size_mm: float = 0.0
    bundle: np.ndarray | None = None  # (n,) bundle index of every conductor (bundled strands), None: transposed

    @property
    def n(self) -> int:
        return len(self.area)

    def path_incidence(self) -> np.ndarray:
        """(3, P): phase current = Σ path currents of the phase."""
        e = np.zeros((3, self.n_paths))
        e[self.path_phase, np.arange(self.n_paths)] = 1.0
        return e

    def end_impedance(self) -> tuple[np.ndarray, np.ndarray]:
        """(R, L) of the end winding per path: a lumped path is the phase; one of ``a`` distinct paths has a·R."""
        k = 1.0 if self.lumped else float(self.parallel_paths)
        r = np.full(self.n_paths, k * self.detail.r_end_phase)
        lo = np.full(self.n_paths, k * self.detail.l_end_phase)
        return r, lo


def build_resolved(lay: SlotLayout, detail: WindingDetail, region: np.ndarray, area_m2: np.ndarray) -> ResolvedWinding:
    """Conductor data on the mesh (``region``: Region2D index per element, ``area_m2``: element areas)."""
    m = len(region)
    reg_to_cond = {cd.region: j for j, cd in enumerate(lay.conductors)}
    cond_of = np.full(m, -1, dtype=np.int64)
    for k in np.unique(region):
        j = reg_to_cond.get(int(k))
        if j is not None:
            cond_of[region == k] = j
    n = len(lay.conductors)
    elements = [np.flatnonzero(cond_of == j) for j in range(n)]
    if any(len(e) == 0 for e in elements):
        raise ValueError("Mesh: a conductor has no elements.")
    area = np.array([area_m2[e].sum() for e in elements])
    keys = sorted(lay.insulation)
    slot_el = []
    for key in keys:
        ins = np.flatnonzero(region == lay.insulation[key])
        cond = [elements[j] for j, cd in enumerate(lay.conductors) if cd.slot == key]
        slot_el.append(np.sort(np.concatenate([ins, *cond])))
    cds = lay.conductors
    return ResolvedWinding(
        detail=detail, cond_of_element=cond_of, elements=elements, area=area,
        phase=np.array([cd.phase for cd in cds]), sign=np.array([cd.sign for cd in cds]),
        path=np.array([cd.path for cd in cds]), frac=np.array([cd.frac for cd in cds]),
        slot=[cd.slot for cd in cds], side=np.array([cd.side for cd in cds]), rank=np.array([cd.rank for cd in cds]),
        n_paths=lay.n_paths, path_phase=lay.path_phase, lumped=lay.lumped, parallel_paths=lay.parallel_paths,
        strands=lay.strands, slot_keys=keys, slot_elements=slot_el, conductor_size_mm=lay.conductor_size_mm,
        mesh_size_mm=lay.mesh_size_mm,
        bundle=np.array([cd.bundle for cd in cds]) if any(cd.bundle >= 0 for cd in cds) else None)
