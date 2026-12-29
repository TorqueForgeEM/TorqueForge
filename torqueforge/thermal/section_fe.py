"""The cross-section of the thermal model: FE heat conduction on the magnetic model's geometry, reduced exactly to
the mean temperatures of its regions and the heat flows through its ports.

1. The sketch of the FEMM magnetic model (same geometry, same sector) is drawn as a FEMM heat-flow problem: the
   materials by their thermal role, the air gap element (AGE) annulus not meshed, the shaft not meshed, the sector
   sides periodic. Four *ports* are isothermal surfaces (FEMM conductors of fixed temperature): the back of the
   stator (to the housing; the stator bore of an outer rotor's stator), both sides of the air gap and the back of
   the rotor (the shaft surface; the outer surface of an outer rotor). FEMM meshes and solves one reference case.
2. On FEMM's mesh the same linear first-order triangle FE conduction is assembled here (``K``). Without contact
   resistances it reproduces FEMM's reference solution (``check`` – the deviation is stored and shown); then the
   contact resistances FEMM cannot model are added as zero-thickness interface elements: the slot liner between
   winding and lamination, the field-coil insulation, the bond of the magnets.
3. Reduction (exact for the linear problem): every region r gets the load vector w_r of a unit heat spread uniformly
   over its area; the same vector gives its mean temperature (T̄_r = w_rᵀu). With the port temperatures given,
   the response [T̄; F] to [Q; T_port] is linear, and its inverse is the symmetric conductance block G (rows sum to
   zero) the network takes: heat Q_r into region r and heat F_p from port p into the section follow from all mean
   and port temperatures. The steady state of the network is then exactly the FE solution for these mean
   temperatures; the nodal fields of the unit cases (``U``) give the temperature map and the hot spots.

Approximations (labelled where results are shown): the ports are isothermal (the air-gap and housing heat transfer
act on the mean surface temperature), the losses of a region are spread uniformly over it, and in a transient the
heat capacity of a region sits at its mean temperature.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

# thermal roles of the regions; the source regions of the network (nodes) in this order
STATOR_REGIONS = ("stator_yoke", "stator_teeth", "winding", "wedge")
ROTOR_REGIONS = ("rotor_iron", "magnets", "field", "sleeve", "separator")
PORTS = ("stator_back", "stator_gap", "rotor_gap", "rotor_back")
INTERNAL_ROLES = ("slot_air", "rotor_air", "skin", "slot_fill")  # meshed, no node of their own
REGION_LABELS = {"stator_yoke": "Stator yoke", "stator_teeth": "Stator teeth", "winding": "Stator winding (slot)",
                 "wedge": "Slot wedges", "slot_fill": "Slot fill between the conductors",
                 "rotor_iron": "Rotor lamination", "magnets": "Magnets",
                 "field": "Field winding", "sleeve": "Sleeve", "separator": "Pole separators / rotor wedges",
                 "stator_back": "Stator back surface", "stator_gap": "Stator bore (air gap)",
                 "rotor_gap": "Rotor surface (air gap)", "rotor_back": "Rotor back surface"}
SKIN_K = 1.0e4  # [W/(m·K)] the thin air bands between the AGE arcs and the iron: part of the isothermal port
# contact resistances: interface role -> roles on the other side
INTERFACE_PAIRS = {"winding": ("stator_yoke", "stator_teeth", "wedge"),
                   "slot_fill": ("stator_yoke", "stator_teeth", "wedge"),  # meshed conductors: the liner
                   "field": ("rotor_iron", "separator"),
                   "magnets": ("rotor_iron", "sleeve")}


@dataclass
class SectionModel:
    """Reduced cross-section (full machine, per metre of stack length) and its nodal fields."""

    regions: list  # region roles present (network nodes), in the order of G
    ports: list  # port names, after the regions in G
    G: np.ndarray  # (R+P)² conductance block [W/(K·m)], full machine
    areas: dict  # region -> area of the full machine [m²]
    nodes: np.ndarray  # (N, 2) coordinates of the DOFs of the sector [mm]
    tri: np.ndarray  # (E, 3) DOFs of every element
    elem_region: np.ndarray  # (E,) index into ``roles`` of every element
    roles: list  # role names of elem_region
    U: np.ndarray  # (N, R+P) nodal temperature of a unit heat [W/m, full machine] / unit port temperature
    sector_deg: float
    n_sectors: float
    port_radii: dict  # port -> radius [mm]
    rotor_inside: bool
    check: dict = field(default_factory=dict)  # deviation from FEMM's own solution of the reference case
    spec: dict = field(default_factory=dict)
    elapsed: float = 0.0
    notes: list = field(default_factory=list)
    conductors: dict = field(default_factory=dict)  # meshed conductors: slots, conductors, homogeneous slots ({} none)
    # the loss distribution among the meshed conductors (:func:`reduce`): "e" (C, regions + ports) equivalent sources
    # per W moved to a class, "V" (nodes, C) its field [K/W], "area_share" (C,) copper share of every class, the
    # classes of the reference slot's conductors ("cond_class", "cond_side", "cond_pos") and of the classes
    # ("class_side", "class_pos"); {} none
    patterns: dict = field(default_factory=dict)
    # heat across the region interfaces (:func:`.section_flows.fe_flow_operator`), full machine: flow_op[k] · [region
    # heats W/m, port temperatures] the heat from flow_pairs[k][0] into [1] [W/m]; the mean temperature of the air
    # regions without a node likewise; [] / None: a section stored before (re-solve it for the detail view)
    flow_pairs: list = field(default_factory=list)
    flow_op: np.ndarray | None = None
    flow_t_junction: dict = field(default_factory=dict)

    @property
    def names(self) -> list:
        return list(self.regions) + list(self.ports)

    def temperatures(self, q: dict, t_port: dict) -> np.ndarray:
        """Nodal temperature of the sector [°C] for region heats ``q`` [W per metre, full machine] and port
        temperatures (the steady FE solution, exact)."""
        x = np.array([q.get(r, 0.0) for r in self.regions] + [t_port[p] for p in self.ports])
        return self.U.astype(float) @ x

    def region_max(self, temps: np.ndarray, region: str) -> float:
        k = self.roles.index(region)
        sel = self.tri[self.elem_region == k]
        return float(temps[sel].max()) if sel.size else math.nan


# ------------------------------------------------------------------------------------------------- roles
def label_roles(fm, yoke_band: tuple[float, float]) -> list[str]:
    """Thermal role of every block label of the FEMM sketch."""
    r_age = float(fm.r_age)
    ages = fm.ages or [{"r_in": r_age, "r_out": r_age, "rotor_inside": True}]
    g_in, g_out = float(ages[0]["r_in"]), float(ages[0]["r_out"])
    rotor_inside = bool(ages[0].get("rotor_inside", True))
    # the iron surfaces next to the air gap: the arcs just inside / outside the AGE annulus
    radii = sorted({round(math.hypot(*a.a), 6) for a in fm.sketch.arcs
                    if abs(math.hypot(*a.a) - math.hypot(*a.b)) < 1e-6})
    r_lo = max([r for r in radii if r < g_in - 1e-6], default=g_in)
    r_hi = min([r for r in radii if r > g_out + 1e-6], default=g_out)
    roles = []
    for lb in fm.sketch.labels:
        r = math.hypot(lb.x, lb.y)
        mat = lb.material
        stator_side = (r > r_age) == rotor_inside
        if mat.startswith("Coil"):
            role = "winding"
        elif mat.startswith("Field"):
            role = "field"
        elif mat == "Stator iron":
            role = "stator_iron"
        elif mat == "Rotor iron":
            role = "rotor_iron"
        elif mat == "Magnet":
            role = "magnets"
        elif mat == "Sleeve":
            role = "sleeve"
        elif mat == "Wedge":
            role = "wedge" if stator_side else "separator"
        elif mat == "Shaft":
            role = "<No Mesh>"
        elif mat == "Air":
            if r_lo - 1e-9 <= r <= r_hi + 1e-9:
                role = "skin"
            else:
                role = "slot_air" if stator_side else "rotor_air"
        else:
            role = "slot_air" if stator_side else "rotor_air"
        roles.append(role)
    return roles


AIR_ROLES = ("slot_air", "rotor_air", "skin")


def gap_air_to_skin(nodes, tri, elem_region, roles_all, port_nodes, port_radii, bin_deg: float = 0.25):
    """The air of the air gap belongs to the air-gap model of the network (one place for the gap): on each side the
    air reached from the gap port whose distance from the port arc is within the envelope of the solid faces (pole
    shoes / magnets / sleeve on the rotor, tooth tips on the stator: the largest distance of the faces over the
    angles where a face lies within a quarter of the side's depth) becomes part of the isothermal port band ("skin").
    Deeper cavities (gaps between poles, slot interiors, flux barriers) keep their air. For a smooth surface this is
    the band between the iron and the AGE arc that the labels already give."""
    out = elem_region.copy()
    air = np.isin(out, [roles_all.index(r) for r in AIR_ROLES])
    skin = roles_all.index("skin")
    cen = nodes[tri].mean(axis=1)
    r_c = np.hypot(cen[:, 0], cen[:, 1])
    th_c = np.degrees(np.arctan2(cen[:, 1], cen[:, 0]))
    # element adjacency over shared edges (air only)
    edge_el: dict[tuple[int, int], list[int]] = {}
    for e, t in enumerate(tri):
        if not air[e]:
            continue
        for j in range(3):
            a_, b_ = int(t[j]), int(t[(j + 1) % 3])
            edge_el.setdefault((min(a_, b_), max(a_, b_)), []).append(e)
    nbr: dict[int, list[int]] = {}
    for els in edge_el.values():
        if len(els) == 2:
            nbr.setdefault(els[0], []).append(els[1])
            nbr.setdefault(els[1], []).append(els[0])
    for gap, back in (("rotor_gap", "rotor_back"), ("stator_gap", "stator_back")):
        if not port_nodes.get(gap) or gap not in port_radii:
            continue
        r_p = port_radii[gap]
        r_b = port_radii.get(back)
        depth = abs(r_p - r_b) if r_b is not None else 0.3 * r_p
        on_side = (r_c < r_p) if (r_b is not None and r_b < r_p) else (r_c > r_p)
        solid = ~air & on_side
        if not solid.any():
            continue
        d_solid = np.abs(r_c[solid] - r_p)
        bins = np.floor(th_c[solid] / bin_deg).astype(int)
        d_min: dict[int, float] = {}
        for b_, d_ in zip(bins, d_solid, strict=True):
            if d_ < d_min.get(b_, np.inf):
                d_min[b_] = d_
        faces = [d_ for d_ in d_min.values() if d_ <= 0.25 * depth]
        if not faces:
            continue
        d_cut = max(faces)
        # air elements touching the port, then flood within the band
        pset = set(port_nodes[gap])
        start = [e for e in np.flatnonzero(air & on_side) if any(int(n) in pset for n in tri[e])]
        seen = set(start)
        stack = list(start)
        while stack:
            e = stack.pop()
            for f_ in nbr.get(e, ()):
                if f_ not in seen and on_side[f_] and abs(r_c[f_] - r_p) <= d_cut:
                    seen.add(f_)
                    stack.append(f_)
        out[list(seen)] = skin
    return out


def _arc_radius(a) -> float:
    return math.hypot(*a.a)


def _ports_of_arcs(fm, roles) -> dict[int, str]:
    """Arc index -> port name: A0 arcs (stator / rotor back), the AGE arcs, and the shaft surface."""
    ages = fm.ages or [{"r_in": fm.r_age, "r_out": fm.r_age, "rotor_inside": True}]
    rotor_inside = bool(ages[0].get("rotor_inside", True))
    r_age = float(fm.r_age)
    out = {}
    shaft_r = None
    for lb, role in zip(fm.sketch.labels, roles, strict=True):
        if role == "<No Mesh>":
            r_l = math.hypot(lb.x, lb.y)
            cand = [_arc_radius(a) for a in fm.sketch.arcs if _arc_radius(a) > r_l + 1e-9 and a.boundary == ""]
            shaft_r = min(cand) if cand else None
    for i, a in enumerate(fm.sketch.arcs):
        r = _arc_radius(a)
        outer = r > r_age
        if a.boundary == "AGE":
            out[i] = "stator_gap" if outer == rotor_inside else "rotor_gap"
        elif a.boundary == "A0":
            out[i] = "stator_back" if outer == rotor_inside else "rotor_back"
        elif shaft_r is not None and abs(r - shaft_r) < 1e-6:
            out[i] = "rotor_back"
    return out


# ------------------------------------------------------------------------------------------------- FEMM
def _draw(f, fm, roles: list[str], k_role: dict, qv_role: dict, port_temp: dict, groups: list[int],
          meshed: MeshedSlots | None = None) -> None:
    f.newdocument(2)
    f.hi_probdef("millimeters", "planar", 1e-8, fm.depth_mm, fm.min_angle)
    used = {r for r in roles if r != "<No Mesh>"} | ({lb[2] for lb in meshed.labels} if meshed else set())
    for role in used:
        k = SKIN_K if role == "skin" else float(k_role[role])
        f.hi_addmaterial(role, k, k, float(qv_role.get(role, 0.0)), 0)
    if meshed:  # coil sides of the slots kept homogeneous: the slot fill's conductivity
        k = float(k_role[HOMOGENEOUS_WINDING])
        f.hi_addmaterial(HOMOGENEOUS_WINDING, k, k, float(qv_role.get("winding", 0.0)), 0)
    for name in sorted({s.boundary for s in fm.sketch.segments if s.boundary.startswith("PB")}):
        f.hi_addboundprop(name, 5, 0, 0, 0, 0, 0)  # FEMM 5 heat flow: 5 = periodic (4 is antiperiodic)
    for p in PORTS:  # fixed temperature (a FEMM conductor at the corners of the periodic sides crashes the solver)
        f.hi_addboundprop(p, 0, float(port_temp.get(p, 0.0)), 0, 0, 0, 0)
    sk = fm.sketch
    for x, y in sk.nodes:
        f.hi_addnode(x, y)
    skip_seg = meshed.skip_segments if meshed else set()
    for i, s in enumerate(sk.segments):
        if i not in skip_seg:  # (the line between the coil sides of a slot whose conductors are drawn: none)
            f.hi_addsegment(s.a[0], s.a[1], s.b[0], s.b[1])
    for a in sk.arcs:
        f.hi_addarc(a.a[0], a.a[1], a.b[0], a.b[1], a.angle_deg, a.max_seg_deg)
    if meshed:
        for kind, geo in meshed.shapes:
            if kind == "circle":
                x, y, r = geo
                f.hi_drawarc(x + r, y, x - r, y, 180, CONDUCTOR_ARC_DEG)
                f.hi_drawarc(x - r, y, x + r, y, 180, CONDUCTOR_ARC_DEG)
            else:
                for (x0, y0), (x1, y1) in zip(geo, geo[1:] + geo[:1], strict=True):
                    f.hi_drawline(x0, y0, x1, y1)
    unmeshed = _unmeshed_radii(fm, roles)
    for s in sk.segments:
        if s.boundary.startswith("PB") and not unmeshed(s):
            f.hi_selectsegment((s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2)
            f.hi_setsegmentprop(s.boundary, 0, 1, 0, 0, "<None>")
            f.hi_clearselected()
    ports = _ports_of_arcs(fm, roles)
    for i, a in enumerate(sk.arcs):
        if i in ports:
            mx, my = a.midpoint
            f.hi_selectarcsegment(mx, my)
            f.hi_setarcsegmentprop(a.max_seg_deg, ports[i], 0, 0, "<None>")
            f.hi_clearselected()
    skip_lab = meshed.skip_labels if meshed else set()
    for i, (lb, role, g) in enumerate(zip(sk.labels, roles, groups, strict=True)):
        if i in skip_lab:
            continue
        f.hi_addblocklabel(lb.x, lb.y)
        f.hi_selectlabel(lb.x, lb.y)
        if meshed and role == "winding":
            role = HOMOGENEOUS_WINDING
        f.hi_setblockprop(role, 1 if lb.mesh_size <= 0 else 0, lb.mesh_size, g)
        f.hi_clearselected()
    for x, y, role, g in (meshed.labels if meshed else ()):
        f.hi_addblocklabel(x, y)
        f.hi_selectlabel(x, y)
        f.hi_setblockprop(role, 1, 0, g)
        f.hi_clearselected()
    # the AGE annulus has no block label: FEMM leaves it unmeshed


# ------------------------------------------------------------------------------------------------- meshed conductors
HOMOGENEOUS_WINDING = "winding_slot"  # spec["k"]: the homogeneous slot fill of coil sides not meshed by conductors
CONDUCTOR_ARC_DEG = 15.0  # a round conductor drawn as two arcs of segments of at most this angle
MIN_GAP_MM = 2e-3  # conductors closer than this to each other or to the slot wall are not drawn (homogeneous slot)


@dataclass
class MeshedSlots:
    """The slots of the sketch whose conductors are drawn (th_model "conductors")."""

    skip_segments: set  # sketch segments not drawn: the lines between the coil sides of those slots
    skip_labels: set  # sketch labels not drawn: their coil sides
    shapes: list  # ("circle", (x, y, r)) | ("poly", [(x, y), …]) [mm]
    labels: list  # (x, y, role, group) of the conductors ("winding") and the impregnation between them ("slot_fill")
    ref: list = field(default_factory=list)  # per shape: its conductor in the reference slot (index of cond["centers"])
    slots: int = 0  # slots drawn with their conductors
    homogeneous: int = 0  # slots left homogeneous
    conductors: int = 0
    notes: list = field(default_factory=list)


def conductor_outlines(shapes: list, n_circle: int = 24) -> list:
    """Closed outlines [[x, y], …] [mm] of the meshed conductors (the views draw them)."""
    out = []
    ang = np.linspace(0.0, 2 * np.pi, n_circle + 1)
    for kind, geo in shapes:
        if kind == "circle":
            x, y, r = geo
            pts = np.column_stack([x + r * np.cos(ang), y + r * np.sin(ang)])
        else:
            pts = np.asarray(list(geo) + [geo[0]], float)
        out.append(np.round(pts, 5).tolist())
    return out


MAX_RANK_CLASSES = 24  # radial positions of a coil side told apart in the loss distribution (more: grouped)


def conductor_classes(cond: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classes of the conductors of the reference slot for the loss distribution in the slot (the AC winding losses
    vary with the coil side and the radial position): ``(class per conductor, coil side per class, mean radial
    position per class)`` – a class per coil side and position, at most :data:`MAX_RANK_CLASSES` per side."""
    layers = np.asarray(cond.get("layers") or [0] * len(cond["centers"]), int)
    pos = np.asarray(cond.get("pos") or [0.0] * len(cond["centers"]), float)
    cls = np.zeros(len(layers), int)
    sides, centre = [], []
    for side in np.unique(layers):
        idx = np.flatnonzero(layers == side)
        n_b = min(len(idx), MAX_RANK_CLASSES)
        rank = np.rint(pos[idx] * (len(idx) - 1)).astype(int)
        b = np.minimum(rank * n_b // max(len(idx), 1), n_b - 1)
        for k in range(n_b):
            sel = idx[b == k]
            if sel.size:
                cls[sel] = len(sides)
                sides.append(int(side))
                centre.append(float(pos[sel].mean()))
    return cls, np.asarray(sides, int), np.asarray(centre, float)


def meshed_slots(fm, roles: list[str], cond: dict, first_group: int) -> MeshedSlots:
    """The conductors of ``cond`` (:func:`torqueforge.thermal.setup.slot_conductor_layout`, the reference slot on
    the +y axis) turned into every slot of the sketch. A slot is turned by the angle of its centre: the stator's first
    slot ``phi0`` plus whole slot pitches, the one nearest to the mean angle of its coil-side labels (or that mean
    angle itself); it is used where its coil-side labels lie inside the turned slot, the slot lies inside the
    modelled sector and its conductors keep apart from each other and from the slot wall."""
    from shapely.affinity import rotate
    from shapely.geometry import Point, Polygon, box
    from shapely.ops import unary_union

    sk = fm.sketch
    out = MeshedSlots(set(), set(), [], [])
    slot_ref = Polygon(cond["slot"])
    w, h = float(cond["width"]), float(cond["height"])
    if cond["shape"] == "round":
        ref = [Point(x, y).buffer(w / 2, quad_segs=24) for x, y in cond["centers"]]
    else:
        ref = [box(x - w / 2, y - h / 2, x + w / 2, y + h / 2) for x, y in cond["centers"]]
    by_slot: dict[int, list[int]] = {}
    for i, (lb, role) in enumerate(zip(sk.labels, roles, strict=True)):
        if role != "winding":
            continue
        cs = next((c for c in fm.coil_sides if abs(c.point[0] - lb.x) < 1e-6 and abs(c.point[1] - lb.y) < 1e-6), None)
        if cs is not None:
            by_slot.setdefault(int(cs.slot), []).append(i)
    rays = _sector_rays(fm)
    tol = 1e-6
    g_cu, g_fill = first_group, first_group + 1  # (the role of an element follows from its group)
    for idx in by_slot.values():
        pts = np.array([(sk.labels[i].x, sk.labels[i].y) for i in idx])
        ang = math.degrees(math.atan2(pts[:, 1].mean(), pts[:, 0].mean()))
        k = round((ang - cond["phi0"]) / cond["pitch"])
        poly = None
        for phi in (cond["phi0"] + k * cond["pitch"], ang):
            cand = rotate(slot_ref, phi - 90.0, origin=(0.0, 0.0))
            if all(cand.buffer(1e-4).contains(Point(p)) for p in pts):
                poly, turn = cand, phi - 90.0
                break
        if poly is not None and rays is not None:
            a = np.unwrap(np.arctan2(np.asarray(poly.exterior.coords)[:, 1], np.asarray(poly.exterior.coords)[:, 0]))
            lo, hi = rays
            shift = 2 * math.pi * round((a.mean() - (lo + hi) / 2) / (2 * math.pi))
            if a.min() - shift < lo - 1e-9 or a.max() - shift > hi + 1e-9:
                poly = None  # a slot cut by the sector side: homogeneous
        cons = [rotate(c, turn, origin=(0.0, 0.0)) for c in ref] if poly is not None else []
        if poly is not None:
            inner = poly.buffer(-MIN_GAP_MM)
            apart = inner.contains(unary_union(cons))
            if apart and cond["shape"] == "round" and len(cons) > 1:  # bare copper of neighbours: the enamel apart
                from scipy.spatial import cKDTree

                cen = np.array([(c.centroid.x, c.centroid.y) for c in cons])
                d, _ = cKDTree(cen).query(cen, k=2)
                apart = float(d[:, 1].min()) - w >= MIN_GAP_MM
            elif apart and len(cons) > 1:
                apart = all(cons[i].distance(cons[j]) >= MIN_GAP_MM for i in range(len(cons))
                            for j in range(i + 1, len(cons)))
            if not apart:
                poly = None
        if poly is None:
            out.homogeneous += 1
            continue
        out.slots += 1
        out.skip_labels.update(idx)
        core_ = poly.buffer(-1e-4)
        for j, s in enumerate(sk.segments):
            mid = Point((s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2)
            if core_.contains(mid):
                out.skip_segments.add(j)
        for k, c in enumerate(cons):
            out.ref.append(k)
            if cond["shape"] == "round":
                cx, cy = c.centroid.x, c.centroid.y
                out.shapes.append(("circle", (cx, cy, w / 2)))
            else:
                out.shapes.append(("poly", [tuple(p) for p in np.asarray(c.exterior.coords)[:-1]]))
            p = c.representative_point() if cond["shape"] != "round" else c.centroid
            out.labels.append((p.x, p.y, "winding", g_cu))
            out.conductors += 1
        rest = poly.difference(unary_union(cons))
        for part in getattr(rest, "geoms", [rest]):
            if part.area > tol:
                p = part.representative_point()
                out.labels.append((p.x, p.y, "slot_fill", g_fill))
    if out.homogeneous:
        out.notes.append(f"Thermal FE with meshed conductors: {out.homogeneous} slot(s) of the section kept homogeneous "
                         "(cut by the sector side, or conductors touching each other or the slot wall).")
    return out


def _unmeshed_radii(fm, roles):
    """Predicate: a segment lies in a region that is not meshed (the shaft, the AGE annulus) – a periodic boundary
    there crashes FEMM's heat-flow solver."""
    ages = fm.ages or []
    bands = [(float(a["r_in"]), float(a["r_out"])) for a in ages]
    shaft = None
    for lb, role in zip(fm.sketch.labels, roles, strict=True):
        if role == "<No Mesh>":
            r_l = math.hypot(lb.x, lb.y)
            cand = [_arc_radius(a) for a in fm.sketch.arcs if _arc_radius(a) > r_l + 1e-9 and a.boundary == ""]
            shaft = min(cand) if cand else None

    def test(s) -> bool:
        r0, r1 = sorted((math.hypot(*s.a), math.hypot(*s.b)))
        if shaft is not None and r1 <= shaft + 1e-6:
            return True
        return any(lo - 1e-6 <= r0 and r1 <= hi + 1e-6 for lo, hi in bands)

    return test


def _sector_rays(fm) -> tuple[float, float] | None:
    """Angles [rad] of the two periodic sector sides (None: full machine)."""
    angs = []
    for s in fm.sketch.segments:
        if s.boundary.startswith("PB"):
            for p in (s.a, s.b):
                if math.hypot(*p) > 1e-9:
                    angs.append(math.atan2(p[1], p[0]))
    if not angs:
        return None
    angs = np.unwrap(np.sort(np.asarray(angs)))
    lo, hi = float(angs.min()), float(angs.max())
    return lo, hi


def _sector_mid_angle(fm) -> float:
    rays = _sector_rays(fm)
    return 0.25 * math.pi if rays is None else (rays[0] + rays[1]) / 2


def _femm_mesh(f) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from ..femm.runner import fast_table

    nodes = fast_table(f, "ho_getallnodes()", 2)
    if nodes is None:
        nodes = np.array(f.ho_getallnodes(), float)
    els = fast_table(f, "ho_getallelements()", 7)
    if els is None:
        els = np.array(f.ho_getallelements(), float)
    t = fast_table(f, "ho_getallt()", 1)
    t = np.array(f.ho_getallt(), float).ravel() if t is None else t.ravel()
    tri = els[:, :3].astype(int) - 1
    group = els[:, 6].astype(int)
    return nodes, tri, group, t


# ------------------------------------------------------------------------------------------------- FE
def _stiffness(xy: np.ndarray, tri: np.ndarray, k: np.ndarray):
    """Element stiffness of linear triangles (unit depth): k·(b_i·b_j + c_i·c_j)/(4A); returns (rows, cols, vals,
    areas)."""
    p = xy[tri]
    x1, y1, x2, y2, x3, y3 = p[:, 0, 0], p[:, 0, 1], p[:, 1, 0], p[:, 1, 1], p[:, 2, 0], p[:, 2, 1]
    b = np.stack([y2 - y3, y3 - y1, y1 - y2], 1)
    c = np.stack([x3 - x2, x1 - x3, x2 - x1], 1)
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = np.abs(area2) / 2
    ke = k[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area)[:, None, None]
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()
    return rows, cols, ke.ravel(), area


@dataclass
class _Fe:
    n: int  # DOFs
    tri: np.ndarray  # element DOFs
    xy: np.ndarray  # DOF coordinates [m]
    K: object  # sparse (n, n)
    area: np.ndarray
    port_dofs: dict
    T: object = None  # periodicity map u = T·u_red (sparse)
    k_elem: np.ndarray | None = None  # conductivity of every element
    iface: list = field(default_factory=list)  # contact layers: (a, b, a', b', h, length, role of the near side)


def _build_fe(xy_mm, tri0, elem_role, roles, k_role, h_iface: dict, port_nodes: dict, rays,
              k_elem: np.ndarray | None = None) -> _Fe:
    import scipy.sparse as sp

    xy = xy_mm * 1e-3
    n0 = len(xy)
    e_role = [roles[i] for i in elem_role]
    # DOFs: a copy of every node on an interface for the elements of the interface role
    tri = tri0.copy()
    extra_xy = []
    iface_edges = []  # (dof a, dof b, dof a', dof b', h, length)
    use = {r: h for r, h in h_iface.items() if h and np.isfinite(h) and h > 0}
    if use:
        edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for e, t in enumerate(tri0):
            for j in range(3):
                a, b = int(t[j]), int(t[(j + 1) % 3])
                edges.setdefault((min(a, b), max(a, b)), []).append((e, j))
        dup: dict[tuple[int, str], int] = {}
        pairs = []
        for (a, b), lst in edges.items():
            if len(lst) != 2:
                continue
            (e1, _), (e2, _) = lst
            r1, r2 = e_role[e1], e_role[e2]
            if r1 == r2:
                continue
            for ri, ro in ((r1, r2), (r2, r1)):
                if ri in use and ro in INTERFACE_PAIRS.get(ri, ()):
                    pairs.append((a, b, ri, ro))
        for a, b, ri, _ in pairs:
            for nd in (a, b):
                if (nd, ri) not in dup:
                    dup[(nd, ri)] = n0 + len(extra_xy)
                    extra_xy.append(xy[nd])
        for e in range(len(tri)):
            r = e_role[e]
            if r in use:
                tri[e] = [dup.get((int(nd), r), int(nd)) for nd in tri0[e]]
        for a, b, ri, ro in pairs:
            h = use[ri]
            if ro in use and ro in INTERFACE_PAIRS.get(ri, ()):
                h = 1.0 / (1.0 / use[ri] + 1.0 / use[ro])
            a2, b2 = dup[(a, ri)], dup[(b, ri)]
            a1, b1 = dup.get((a, ro), a), dup.get((b, ro), b)
            iface_edges.append((a1, b1, a2, b2, h, float(np.linalg.norm(xy[a] - xy[b])), ri))
    if extra_xy:
        xy = np.vstack([xy, np.asarray(extra_xy)])
    n = len(xy)
    k = np.array([SKIN_K if r == "skin" else float(k_role[r]) for r in e_role])
    if k_elem is not None:  # (elements of their own conductivity: NaN keeps that of the role)
        k = np.where(np.isnan(k_elem), k, k_elem)
    rows, cols, vals, area = _stiffness(xy, tri, k)
    rr, cc, vv = [rows], [cols], [vals]
    if iface_edges:
        m = np.array([[2, 1, -2, -1], [1, 2, -1, -2], [-2, -1, 2, 1], [-1, -2, 1, 2]], float) / 6.0
        ids = np.array([[a1, b1, a2, b2] for a1, b1, a2, b2, *_ in iface_edges])
        hl = np.array([h * ln for *_, h, ln, _ in iface_edges])
        rr.append(np.repeat(ids, 4, axis=1).ravel())
        cc.append(np.tile(ids, (1, 4)).ravel())
        vv.append((hl[:, None, None] * m[None]).ravel())
    kfull = sp.coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, n)).tocsr()
    tmat = _periodic_map(xy, tri, n0, rays)
    kmat = (tmat.T @ kfull @ tmat).tocsc()
    slave = np.asarray(tmat.diagonal() == 0).ravel()
    pd = {}
    for p, v in port_nodes.items():
        v = np.asarray(v, int)
        v = v[~slave[v]]
        if len(v):
            pd[p] = np.unique(v)
    return _Fe(n, tri, xy, kmat, area, pd, tmat, k, iface_edges)


def _periodic_map(xy: np.ndarray, tri: np.ndarray, n0: int, rays):
    """Transformation u = T·u_red of the periodicity: a DOF on the second sector side (slave) is the linear
    interpolation of the mesh edge of its image on the first side (FEMM's mesh need not have matching nodes on
    both sides); copies of interface nodes pair with copies. Exact for the linear elements along a matching edge."""
    import scipy.sparse as sp

    n = len(xy)
    if rays is None:
        return sp.identity(n, format="csr")
    lo, hi = rays
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    rad = np.hypot(xy[:, 0], xy[:, 1])
    tol = 1e-9 + 1e-6 * rad.max()
    on_lo = np.flatnonzero((np.abs(rad * np.sin(ang - lo)) < tol) & (np.cos(ang - lo) > 0) & (rad > tol))
    on_hi = np.flatnonzero((np.abs(rad * np.sin(ang - hi)) < tol) & (np.cos(ang - hi) > 0) & (rad > tol))
    used = np.zeros(n, bool)
    used[tri.ravel()] = True
    on_lo, on_hi = on_lo[used[on_lo]], on_hi[used[on_hi]]
    edges = set()
    for t in tri:
        for j in range(3):
            a, b = int(t[j]), int(t[(j + 1) % 3])
            edges.add((min(a, b), max(a, b)))
    rows, cols, vals = [], [], []
    slaves = set()
    for cls in (0, 1):
        lo_c = on_lo[(on_lo >= n0) == bool(cls)]
        hi_c = on_hi[(on_hi >= n0) == bool(cls)]
        if not len(hi_c):
            continue
        order = lo_c[np.argsort(rad[lo_c])]
        r_lo = rad[order]
        for s_ in hi_c:
            r = rad[s_]
            k = int(np.searchsorted(r_lo, r))
            cand = [k - 1, k] if 0 < k < len(order) else ([k] if k < len(order) else [k - 1])
            near = [c for c in cand if 0 <= c < len(order) and abs(r_lo[c] - r) < 2e-5 * rad.max()]
            if near:
                rows.append(s_), cols.append(int(order[near[0]])), vals.append(1.0)
            elif 0 < k < len(order) and (min(order[k - 1], order[k]), max(order[k - 1], order[k])) in edges:
                lam = (r - r_lo[k - 1]) / (r_lo[k] - r_lo[k - 1])
                rows += [s_, s_]
                cols += [int(order[k - 1]), int(order[k])]
                vals += [1.0 - lam, lam]
            else:
                raise RuntimeError(f"thermal FE: no partner on the periodic side for the node at r = {1e3 * r:.4g} mm")
            slaves.add(int(s_))
    keep = np.array([i for i in range(n) if i not in slaves], int)
    rows += keep.tolist()
    cols += keep.tolist()
    vals += [1.0] * len(keep)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def _solve_cases(fe: _Fe, loads: np.ndarray, ports: list[str], t_ports: np.ndarray) -> np.ndarray:
    """Nodal solutions (all DOFs) for the load columns ``loads`` (n, m) with port temperatures ``t_ports`` (P, m)."""
    import scipy.sparse.linalg as spla

    n = fe.n
    fixed = np.zeros(n, bool)
    val = np.zeros((n, loads.shape[1]))
    for i, p in enumerate(ports):
        d = fe.port_dofs.get(p)
        if d is None:
            continue
        fixed[d] = True
        val[d] = t_ports[i][None, :]
    free = _active(fe) & ~fixed
    f_red = fe.T.T @ loads
    kf = fe.K[free][:, free]
    rhs = f_red[free] - fe.K[free][:, fixed] @ val[fixed]
    u = val.copy()
    u[free] = spla.splu(kf.tocsc()).solve(rhs)
    return fe.T @ u


def _active(fe: _Fe) -> np.ndarray:
    """The reduced DOFs that carry an unknown (not a slave, part of an element)."""
    return np.asarray(np.abs(fe.K).sum(axis=0)).ravel() > 0


def _class_loads(fe: _Fe, elem_class: np.ndarray, n_class: int, w_region: np.ndarray) -> np.ndarray:
    """(n, C) load vectors of the conductor classes: a unit heat spread over the copper of the class minus the unit
    heat spread over the whole region (``w_region``) – a redistribution within the region, no net heat."""
    d = np.zeros((fe.n, n_class))
    for c in range(n_class):
        sel = np.flatnonzero(elem_class == c)
        a = fe.area[sel]
        np.add.at(d[:, c], fe.tri[sel].ravel(), np.repeat(a / 3.0, 3) / max(float(a.sum()), 1e-30))
    return d - w_region[:, None]


def _check_patterns(fe, elem_region, roles_all, regions, ports, elem_class, n_c, g, u, e_reg, delta, v) -> float:
    """Largest deviation [K] of the reduced model with the class patterns from the direct FE solution: a heat into
    the winding with an uneven share of every class, the ports at 0 °C (sector, per metre)."""
    rng = np.random.default_rng(1)
    q_cls = rng.uniform(0.2, 1.0, n_c)  # [W] per class
    load = np.zeros((fe.n, 1))
    for c in range(n_c):
        sel = np.flatnonzero(elem_class == c)
        a = fe.area[sel]
        np.add.at(load[:, 0], fe.tri[sel].ravel(), q_cls[c] * np.repeat(a / 3.0, 3) / a.sum())
    t_dir = _solve_cases(fe, load, ports, np.zeros((len(ports), 1)))[:, 0]
    # reduced: the winding's total as its uniform heat, the class heats beyond its area share as patterns
    share = np.array([fe.area[elem_class == c].sum() for c in range(n_c)])
    share /= share.sum()
    q_w = q_cls.sum()
    big_q = q_cls - q_w * share
    n_r = len(regions)
    s = np.zeros(n_r)
    s[regions.index("winding")] = q_w
    s += e_reg @ big_q
    t_reg = np.linalg.solve(g[:n_r, :n_r], s)
    field_ = u[:, :n_r] @ (g[:n_r, :n_r] @ t_reg) + v @ big_q
    return float(np.abs(field_ - t_dir).max())


def reduce(fe: _Fe, elem_region: np.ndarray, regions_all: list[str], regions: list[str], ports: list[str],
           elem_class: np.ndarray | None = None, n_class: int = 0):
    """Conductance block G (sector, per metre), the unit fields U and the region areas (sector). With conductor
    classes (``elem_class``: class of every element, −1 none; all in the winding region) also their redistribution
    patterns, exactly: ``(e, delta, V)`` – a heat Q moved by the pattern of class c from the uniform winding heat
    to the class acts on the network as the extra sources ``e[:, c]·Q`` at the regions and ``−delta[:, c]·Q`` at the
    ports, and adds ``V[:, c]·Q`` to the field (zero mean in every region, zero at the ports); else None."""
    import scipy.sparse.linalg as spla

    n = fe.n
    w = np.zeros((n, len(regions)))
    areas = {}
    for j, r in enumerate(regions):
        sel = np.flatnonzero(elem_region == regions_all.index(r))
        a = fe.area[sel]
        areas[r] = float(a.sum())
        np.add.at(w[:, j], fe.tri[sel].ravel(), np.repeat(a / 3.0, 3) / max(areas[r], 1e-30))
    d_cls = None
    if elem_class is not None and n_class > 0 and "winding" in regions:
        d_cls = np.asarray(fe.T.T @ _class_loads(fe, elem_class, n_class, w[:, regions.index("winding")]))
    w = np.asarray(fe.T.T @ w)  # reduced load / mean-temperature vectors
    fixed = np.zeros(n, bool)
    pidx = np.full(n, -1)
    for i, p in enumerate(ports):
        d = fe.port_dofs.get(p)
        if d is not None:
            fixed[d] = True
            pidx[d] = i
    free = np.flatnonzero(_active(fe) & ~fixed)
    fix = np.flatnonzero(fixed)
    e = np.zeros((len(fix), len(ports)))
    e[np.arange(len(fix)), pidx[fix]] = 1.0
    kff = fe.K[free][:, free].tocsc()
    kfp = fe.K[free][:, fix]
    kpf = fe.K[fix][:, free]
    kpp = fe.K[fix][:, fix]
    lu = spla.splu(kff)
    x = lu.solve(w[free])  # (nf, R)
    y = lu.solve(np.asarray(kfp @ e))  # (nf, P)
    wf, wp = w[free], w[fix]
    h_tq = wf.T @ x
    h_tt = wp.T @ e - wf.T @ y
    h_fq = e.T @ (kpf @ x - wp)
    h_ft = e.T @ (kpp @ e - kpf @ y)
    inv = np.linalg.inv(h_tq)
    g = np.block([[inv, -inv @ h_tt], [h_fq @ inv, h_ft - h_fq @ inv @ h_tt]])
    g = 0.5 * (g + g.T)  # (symmetric by reciprocity; removes round-off)
    u = np.zeros((n, len(regions) + len(ports)))
    u[free, :len(regions)] = x
    u[free, len(regions):] = -y
    u[fix, len(regions):] = e
    u = np.asarray(fe.T @ u)
    pat = None
    if d_cls is not None:
        xd = lu.solve(d_cls[free])  # the patterns with every port at 0
        m_d = wf.T @ xd  # their region means
        f_d = e.T @ (kpf @ xd - d_cls[fix])  # their port heats
        e_reg = inv @ m_d
        delta = f_d - h_fq @ e_reg
        v = np.zeros((n, d_cls.shape[1]))
        v[free] = xd - x @ e_reg
        pat = (e_reg, delta, np.asarray(fe.T @ v))
    return g, u, areas, pat


def solve_section(fm, spec: dict, session=None, check: bool = True) -> SectionModel:
    """Mesh the cross-section with FEMM (heat flow), check the FE against FEMM's solution of a reference case and
    reduce it. ``spec``: ``k`` (role -> conductivity), ``h_interface`` (role -> contact conductance [W/(m²·K)]),
    ``yoke_band`` (radial extent of the stator yoke [mm])."""
    from ..femm.runner import open_session

    t0 = time.perf_counter()
    roles = label_roles(fm, tuple(spec["yoke_band"]))
    groups = list(range(1, len(roles) + 1))
    meshed = meshed_slots(fm, roles, spec["conductors"], len(roles) + 1) if spec.get("conductors") else None
    k_role = dict(spec["k"])
    k_role["stator_iron"] = k_role.get("stator_iron", k_role.get("stator_yoke"))
    qv_ref = {"stator_iron": 2e5, "winding": 5e5, "rotor_iron": 1e5, "magnets": 3e5, "field": 4e5, "wedge": 1e5,
              "sleeve": 1e5}
    t_ref = {"stator_back": 40.0, "stator_gap": 90.0, "rotor_gap": 95.0, "rotor_back": 70.0}
    own = session is None
    f = open_session(True) if own else session
    try:
        _draw(f, fm, roles, k_role, qv_ref, t_ref, groups, meshed)
        import os

        from ..femm.runner import work_folder

        f.hi_saveas(os.path.join(work_folder(spec.get("workdir")), f"thermal_section_{os.getpid()}.feh").replace("\\", "/"))
        f.hi_analyze(1)
        f.hi_loadsolution()
        nodes, tri0, group, t_femm = _femm_mesh(f)
    finally:
        if own:
            f.close()
    # element role from the label group; the stator lamination split into yoke and teeth by the centroid radius
    lab_role = {g: r for g, r in zip(groups, roles, strict=True)}
    if meshed is not None:
        lab_role |= {g: r for *_, r, g in meshed.labels}
    lo_y, hi_y = spec["yoke_band"]
    cen = nodes[tri0].mean(axis=1)
    rc = np.hypot(cen[:, 0], cen[:, 1])
    roles_all = ["stator_yoke", "stator_teeth", "winding", "wedge", "rotor_iron", "magnets", "field", "sleeve",
                 "separator", "slot_air", "rotor_air", "skin", "slot_fill"]
    er = []
    for g, r in zip(group, rc, strict=True):
        role = lab_role.get(int(g), "rotor_air")
        if role == "stator_iron":
            role = "stator_yoke" if lo_y - 1e-6 <= r <= hi_y + 1e-6 else "stator_teeth"
        er.append(roles_all.index(role))
    elem_region = np.asarray(er, int)
    k_role["stator_yoke"] = k_role["stator_teeth"] = k_role["stator_iron"]
    k_elem = None
    if meshed is not None:  # coil sides kept homogeneous: the winding region, the slot fill's conductivity
        hom = {g for g, r in zip(groups, roles, strict=True) if r == "winding"} - {groups[i] for i in meshed.skip_labels}
        is_hom = np.isin(np.asarray(group, int), list(hom))
        k_elem = np.where(is_hom, float(k_role[HOMOGENEOUS_WINDING]), np.nan)
        # copper of the conductors and the coil sides kept homogeneous: the slot area (copper and impregnation) the
        # network gives the heat capacity and the axial conduction of the winding
        d1, d2 = nodes[tri0[:, 1]] - nodes[tri0[:, 0]], nodes[tri0[:, 2]] - nodes[tri0[:, 0]]
        a_e = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        wind = elem_region == roles_all.index("winding")
        a_cu, a_hom = float(a_e[wind & ~is_hom].sum()), float(a_e[wind & is_hom].sum())
        fill = float(spec["conductors"]["fill"])
        area_factor = (a_cu / max(fill, 1e-6) + a_hom) / max(a_cu + a_hom, 1e-30)
    # port nodes: the FEMM nodes on the boundary edges of the port arcs (the arcs are meshed as chords: a node in
    # the middle of a chord lies inside the radius by up to the sagitta R·(1 − cos(Δθ/2)))
    port_nodes = {p: [] for p in PORTS}
    radii = np.hypot(nodes[:, 0], nodes[:, 1])
    edge_count: dict[tuple[int, int], int] = {}
    for t in tri0:
        for j in range(3):
            a_, b_ = int(t[j]), int(t[(j + 1) % 3])
            key = (min(a_, b_), max(a_, b_))
            edge_count[key] = edge_count.get(key, 0) + 1
    bnd = np.zeros(len(nodes), bool)
    for (a_, b_), c in edge_count.items():
        if c == 1:
            bnd[a_] = bnd[b_] = True
    port_radii, port_seg = {}, {}
    for i, p in _ports_of_arcs(fm, roles).items():
        arc = fm.sketch.arcs[i]
        port_radii[p] = _arc_radius(arc)
        port_seg[p] = max(port_seg.get(p, 0.0), float(arc.max_seg_deg))
    for p, r in port_radii.items():
        sag = r * (1 - math.cos(math.radians(port_seg[p]) / 2)) + 1e-6 * max(r, 1.0)
        sel = np.flatnonzero(bnd & (radii <= r + 1e-6 * max(r, 1.0)) & (radii >= r - sag))
        port_nodes[p] = sel.tolist()
    elem_gap = gap_air_to_skin(nodes, tri0, elem_region, roles_all, port_nodes, port_radii)
    rays = _sector_rays(fm)
    if rays is None:
        sector_deg, n_sec = 360.0, 1.0
    else:
        sector_deg = math.degrees(rays[1] - rays[0])
        n_sec = 360.0 / sector_deg
    ports = [p for p in PORTS if port_nodes.get(p)]
    present = [roles_all[i] for i in np.unique(elem_region)]
    regions = [r for r in (*STATOR_REGIONS, *ROTOR_REGIONS) if r in present]
    out_check = {}
    if check:  # FEMM's reference case without contact resistances
        fe0 = _build_fe(nodes, tri0, elem_region, roles_all, k_role, {}, port_nodes, rays, k_elem)
        qv = np.array([qv_ref.get("stator_iron" if roles_all[i] in ("stator_yoke", "stator_teeth")
                                  else roles_all[i], 0.0) for i in elem_region])
        load = np.zeros(fe0.n)
        np.add.at(load, fe0.tri.ravel(), np.repeat(qv * fe0.area / 3.0, 3))
        u0 = _solve_cases(fe0, load[:, None], ports, np.array([[t_ref[p]] for p in ports]))[:, 0]
        span = float(np.ptp(t_femm)) or 1.0
        dev = float(np.abs(u0[:len(t_femm)] - t_femm).max())
        out_check = {"max_dev_K": dev, "span_K": span, "rel": dev / span, "nodes": len(nodes),
                     "elements": len(tri0)}
    elem_region = elem_gap  # the reference check above: FEMM's own model; from here the air gap is the network's
    fe = _build_fe(nodes, tri0, elem_region, roles_all, k_role, dict(spec.get("h_interface") or {}), port_nodes,
                   rays, k_elem)
    elem_class, cls_info = None, None
    if meshed is not None and meshed.homogeneous == 0 and meshed.conductors:
        # every copper element to its conductor (the nearest centre), the conductor to its class
        from scipy.spatial import cKDTree

        cls_ref, cls_side, cls_pos = conductor_classes(spec["conductors"])
        cen_c = np.array([geo[:2] if kind == "circle" else np.mean(geo, axis=0) for kind, geo in meshed.shapes])
        wind = np.flatnonzero(elem_region == roles_all.index("winding"))
        _, near = cKDTree(cen_c).query(cen[wind])
        elem_class = np.full(len(elem_region), -1)
        elem_class[wind] = cls_ref[np.asarray(meshed.ref)[near]]
        cls_info = (cls_ref, cls_side, cls_pos)
    g, u, areas, pat = reduce(fe, elem_region, roles_all, regions, ports, elem_class,
                              0 if cls_info is None else len(cls_info[1]))
    from .section_flows import fe_flow_operator

    flow_pairs, flow_op, flow_tj = fe_flow_operator(fe, elem_region, roles_all, regions, ports, u, fe.iface,
                                                    port_radii)
    n_reg = len(regions)
    flow_op = np.hstack([flow_op[:, :n_reg], n_sec * flow_op[:, n_reg:]]) if len(flow_op) else flow_op
    flow_tj = {k: np.concatenate([v[:n_reg] / n_sec, v[n_reg:]]) for k, v in flow_tj.items()}
    patterns = {}
    if pat is not None:
        e_reg, delta, v = pat
        n_c = len(cls_info[1])
        a_wind = fe.area[elem_class >= 0]
        share = np.array([fe.area[elem_class == c].sum() for c in range(n_c)]) / max(float(a_wind.sum()), 1e-30)
        if check:  # the patterns against a direct FE solution (ports at 0 °C): region means, field, port heats
            out_check["pattern_dev_K"] = _check_patterns(fe, elem_region, roles_all, regions, ports, elem_class, n_c,
                                                         g, u, e_reg, delta, v)
        # (dimensionless sources: the same for the full machine; the field per W of the full machine)
        patterns = {"e": np.vstack([e_reg, -delta]).T.astype(float), "V": (v / n_sec).astype(np.float32),
                    "area_share": share, "cond_class": cls_info[0], "class_side": cls_info[1],
                    "class_pos": cls_info[2], "cond_side": np.asarray(spec["conductors"].get("layers") or [], int),
                    "cond_pos": np.asarray(spec["conductors"].get("pos") or [], float)}
    g_full = g * n_sec
    u[:, :len(regions)] /= n_sec  # unit heat of the full machine
    areas_full = {r: a * n_sec for r, a in areas.items()}
    ages = fm.ages or [{"rotor_inside": True}]
    notes = list(meshed.notes) if meshed is not None else []
    if out_check and out_check["rel"] > 0.02:
        notes.append(f"Thermal FE: deviates from FEMM's heat-flow solution by {out_check['max_dev_K']:.3g} K "
                     f"({100 * out_check['rel']:.2g} % of the temperature span).")
    return SectionModel(regions=regions, ports=ports, G=g_full, areas=areas_full, nodes=fe.xy * 1e3,
                        tri=fe.tri.astype(np.int32), elem_region=elem_region.astype(np.int16), roles=roles_all,
                        U=u.astype(np.float32), sector_deg=sector_deg, n_sectors=n_sec, port_radii=port_radii,
                        rotor_inside=bool(ages[0].get("rotor_inside", True)), check=out_check, spec={k: v for k, v in spec.items() if k != "workdir"},
                        elapsed=time.perf_counter() - t0, notes=notes,
                        conductors=({"slots": meshed.slots, "homogeneous": meshed.homogeneous,
                                     "conductors": meshed.conductors, "shape": spec["conductors"]["shape"],
                                     "elements": len(tri0), "area_factor": area_factor,
                                     "outlines": conductor_outlines(meshed.shapes)} if meshed is not None else {}),
                        patterns=patterns, flow_pairs=flow_pairs, flow_op=flow_op, flow_t_junction=flow_tj)
