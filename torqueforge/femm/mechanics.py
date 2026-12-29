"""Rotor mechanics: stresses and deformation from the centrifugal load (2D, plane stress, linear elastic).

FEMM has no structural solver, so FEMM only *meshes* the rotor (a separate, finely meshed model of one
pole pitch, or one pole pair for consequent-pole rotors, with periodic boundaries so that both sector
edges carry the same nodes). The elasticity problem is solved here with linear triangles (CST):

* body force of the centrifugal load b = ρ·ω²·(x, y), consistent nodal loads;
* cyclic symmetry: the displacement of every node on the edge at angle Θ is the rotated displacement of
  its partner on the edge at 0° (u_Θ = R(Θ)·u_0); the node at the origin is fixed, one tangential degree
  of freedom removes the remaining rigid rotation (the load has no moment). Outer rotors (rings) have no
  node at the origin: the cyclic constraint already excludes translations, only the rotation is fixed;
* materials per region: lamination, magnets, field winding, wedges / separators, shaft, rotor sleeve (bonded where
  they touch, except the shaft); air regions (barriers, pockets) carry nothing;
* the shaft–hub joint (Materials › Shaft, :func:`shaft_joint`): a **free bore** by default – the shaft is a body of
  its own (shared nodes duplicated) that touches the lamination without any connection, exact for a joint without
  interference and the conservative choice against a bonded shaft; no shaft at all for a non-magnetic shaft ('Air')
  with a free bore; a **press fit** (interference δ as an expansion δ/a of the shaft, joint bonded while pressed – the
  local lift-off speed is reported); or **bonded** (one piece, the joint carries tension). A hollow shaft (bore
  r_bore > 0, Geometry › Rotor) is a ring with a free inner surface in every case: the bore is air in the mesh, so
  the free body, the press-fit pressure, its lift-off and the shaft's stress check all follow the ring;
* a sleeve's interference fit δ is an isotropic shrink of the sleeve (eigenstrain −δ/r): a second, speed-independent
  load case (pre-stress). Stresses and displacements at a speed are pre-stress + ω²·centrifugal. The interface is
  bonded (linear): where the contact pressure would turn into tension the sleeve lifts off – reported as the
  lift-off speeds (mean and first local), not modelled as contact. Surface magnets under a sleeve are modelled with
  their real stiffness, and the sleeve's strength check also covers the sleeve holding the magnets alone (an adhesive
  is not credited with tension; :meth:`MechResult.retention`) – the larger stress governs.

The problem is linear and the load grows with ω², so it is solved once at ω = 1 rad/s (plus the pre-stress) and
every speed follows by scaling (centrifugal stresses and displacements ∝ n²).

**Peak stresses.** At the sharp corners of the drawing (pocket and barrier corners without a radius) the elastic
stress is singular: the constant stress of the corner element keeps growing as the mesh is refined, and a single
small element would decide the maximum (2–3 × the stress 0.1 mm away). The peak of a region is therefore the von Mises
stress of the stress tensor averaged over a disc of radius ``PEAK_RADIUS_MM`` around every element (same region,
area-weighted): mesh independent (normal and fine mesh agree within a few per cent) and equal to the element value
wherever the field is smooth on that scale. The field plots keep the element values.
"""

from __future__ import annotations

import math
import os
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from ..geometry.catalog import MACHINE_TYPES
from ..geometry.rotors.sleeve import sleeve_thickness
from .model import (
    _ROTOR_ROLES,
    ROTOR_GROUP,
    Symmetry,
    _draw_generic_rotor,
    _draw_spmsm_rotor,
    _polar,
    label_sleeve_pockets,
    rotor_parts,
)
from .sketch import Sketch

REGIONS = ("iron", "magnet", "coil", "wedge", "liner", "shaft", "sleeve")
REGION_LABELS = {"iron": "Rotor lamination", "magnet": "Magnets", "coil": "Field winding",
                 "wedge": "Wedges / separators", "liner": "Slot insulation", "shaft": "Shaft", "sleeve": "Rotor sleeve"}
# rotor preview polygon key -> mechanical region (everything else is air)
_POLY_REGION = {"iron": "iron", "magnets_north": "magnet", "magnets_south": "magnet", "coil_left": "coil",
                "coil_right": "coil", "coil": "coil", "wedge": "wedge", "separator_left": "wedge",
                "separator_right": "wedge", "shaft": "shaft", "sleeve": "sleeve"}
MESH_SIZES = {"coarse": 0.25, "normal": 0.125, "fine": 0.0625}  # element size in the lamination [mm]
PEAK_RADIUS_MM = 0.1  # averaging radius of the peak stresses (see the module docstring)
STRESS_NOTE = ("Peak stresses: von Mises stress averaged over a disc of 0.1 mm radius around each element. Sharp "
               "corners of the drawing are singular in the elastic solution – the stress of the single corner element "
               "grows with every mesh refinement; the averaged peak does not depend on the mesh. Real corners have a "
               "radius: draw it to get the actual notch stress. Safety factors and failure speeds refer to the yield "
               "or tensile strength only (no notch, fatigue or burst assessment).")
# averaging operators of the peak stresses per result object (not part of the saved result): id -> {region: ...}
_PEAK_OPS: dict[int, dict] = {}


@dataclass(frozen=True)
class MechMaterial:
    E: float  # Young's modulus [Pa]
    nu: float  # Poisson's ratio
    rho: float  # density [kg/m³]


def default_materials(values: dict) -> dict[str, MechMaterial]:
    """Mechanical materials from the Materials / Excitation values (missing keys: typical data)."""
    from .copper import coil_density
    from .materials import magnet_density
    from .sleeve import sleeve_material
    from .wedge import wedge_material

    fill =float(values.get("cu_fill_field", 0.6))
    wd = wedge_material(values)
    bonded = values.get("mech_magnet", "load") == "bonded"
    sl = sleeve_material(values)
    return {
        "iron": MechMaterial(float(values.get("mech_E_iron", 200.0)) * 1e9, 0.29,
                             float(values.get("mech_rho_iron", 7650.0))),
        # NdFeB: bonded = glued and load-bearing; load = mass only (a compliant layer, conservative for the iron)
        "magnet": MechMaterial(160e9 if bonded else 1e9, 0.24, magnet_density(values)),  # density of the grade
        # field winding: copper or aluminium in resin, carries (almost) nothing – its mass loads the pole
        "coil": MechMaterial(2e9, 0.3, coil_density(values.get("field_conductor", "copper"), fill)),
        "wedge": MechMaterial(wd.E_gpa * 1e9, wd.nu, wd.density),  # wedges / pole separators (Materials tab)
        "liner": MechMaterial(3e9, 0.35, 1400.0),  # slot insulation that holds a field coil in its slot
        "shaft": SHAFT_MATERIAL,  # steel (also a non-magnetic one: stainless steels have about the same E, ρ)
        "sleeve": MechMaterial(sl.E_gpa * 1e9, sl.nu, sl.density),
    }


SHAFT_MATERIAL = MechMaterial(210e9, 0.3, 7850.0)
MAGNET_E = 160e9  # sintered NdFeB, the real stiffness ("bonded")
# shaft–hub joint of the mechanics (Materials › Shaft): internal value -> label
SHAFT_JOINTS = {"free": "Free bore – the shaft holds nothing (conservative)",
                "press": "Press fit – interference δ (bonded while pressed)",
                "bonded": "Bonded – one piece with the lamination (carries tension)"}
DEFAULT_SHAFT_JOINT = "free"


def shaft_joint(values: dict) -> str:
    """The shaft in the mechanical model: "none" (no shaft: non-magnetic shaft material 'Air' with a free bore),
    "free" (a steel shaft in a free bore – solved as a body of its own), "press" or "bonded"."""
    joint = values.get("mech_shaft", DEFAULT_SHAFT_JOINT)
    joint = joint if joint in SHAFT_JOINTS else DEFAULT_SHAFT_JOINT
    if joint == "free" and values.get("shaft", "Air") == "Air":
        return "none"
    return joint


@dataclass
class MechModel:
    sketch: Sketch
    sector_deg: float  # pole pitch (or pole pair) modelled with cyclic symmetry
    repeats: int
    type_id: str
    geom: dict
    h: float  # element size in the lamination [mm]
    materials: dict[str, MechMaterial]
    yield_strength: float  # lamination [Pa]
    r_out: float  # rotor outer radius [mm]
    air_gap: float  # [mm]
    outer: bool = False  # rotor outside the stator (ring): the air gap is at r_gap
    r_gap: float = 0.0  # radius at the air gap [mm]
    label: str = ""  # which rotor (double rotor: inner / outer)
    r_sleeve_in: float = 0.0  # inner radius of the sleeve (= rotor radius) [mm]; 0: no sleeve
    interference: float = 0.0  # radial interference of the sleeve [mm]
    sleeve: object | None = None  # SleeveMaterial (strength check)
    shaft_joint: str = "none"  # see :func:`shaft_joint`
    shaft_interference: float = 0.0  # radial interference of a press fit [mm]
    shaft_strength: float = 300e6  # yield strength of the shaft [Pa]


def _shaft_settings(values: dict) -> dict:
    joint = shaft_joint(values)
    return {"shaft_joint": joint,
            "shaft_interference": float(values.get("mech_shaft_interference", 0.0)) if joint == "press" else 0.0,
            "shaft_strength": float(values.get("mech_shaft_yield", 300.0)) * 1e6}


def build_mech_model(type_id: str, params: dict, values: dict) -> MechModel:
    """Finely meshed FEMM sketch of one rotor sector (no stator) for the mechanical analysis. Double-rotor
    machines: ``values["mech_rotor"]`` ("inner" / "outer") picks the rotor."""
    mt = MACHINE_TYPES[type_id]
    geom = dict(params)
    if mt.arrangement != "outer":
        geom["r_out"] = mt.outer_radius(geom)
    parts = rotor_parts(type_id, geom)
    part = parts[-1] if values.get("mech_rotor", "inner") == "outer" else parts[0]
    outer = part["outer"]
    type_id, geom = part["type_id"], dict(part["geom"])
    mt = MACHINE_TYPES[type_id]
    p = int(geom["Zp"])
    poles = 1 if mt.antiperiodic else 2  # consequent pole: magnet and iron poles alternate
    sector = 180.0 * poles / p
    h = MESH_SIZES.get(values.get("mech_mesh", "normal"), 0.5)
    r_out, r_gap = geom["r_out"], part["r_gap"]
    t_sl = 0.0 if outer else sleeve_thickness(geom)
    r_surf = r_out + t_sl  # outside of the rotor (of its sleeve)
    gap = part["r_gap"] - params["R_out"] if outer else params["R_in"] - r_surf  # mechanical air gap
    # edge of the meshed domain at the air gap (thin air layer in front of the rotor)
    r_dom = r_gap - min(gap / 3, 0.5) if outer else r_surf + min(gap / 3, 0.5)
    sym = Symmetry("periodic", sector, 0, poles, 2 * p // poles)
    mesh = {"gap": 2 * h, "magnet": h, "iron": h, "coil": 1.5 * h, "wedge": 1.5 * h, "shaft": 4 * h, "auto": False,
            "age_deg": math.degrees(h / r_out), "arc_deg": max(0.1, math.degrees(h / r_out))}
    sk = Sketch()
    if outer:
        _draw_generic_rotor(sk, type_id, geom, sym, mesh, {"field_mode": "current_density", "field_J": 0.0}, r_dom,
                            _ROTOR_ROLES, outer=True)
        sk.arc((0, 0), r_dom, 0, sector, mesh["arc_deg"], boundary="A0", group=ROTOR_GROUP)
        for ang in (0.0, sector):
            sk.line(_polar(r_dom, ang), _polar(r_out, ang), group=ROTOR_GROUP)
        sk.finalize()
        problems = sk.region_report()
        if problems and sk.repair():
            problems = sk.region_report()
        if problems:
            raise ValueError("Mechanical model topology check failed: " + "; ".join(problems[:3]))
        sk.pair_periodic(0.0, sector, "PB")
        return MechModel(sketch=sk, sector_deg=sector, repeats=2 * p // poles, type_id=type_id, geom=geom, h=h,
                         materials=default_materials(values),
                         yield_strength=float(values.get("mech_yield", 350.0)) * 1e6, r_out=r_out, air_gap=gap,
                         outer=True, r_gap=r_gap, label="outer rotor" if len(parts) > 1 else "")
    if type_id == "spmsm" and geom.get("rotor_import") is None:
        _draw_spmsm_rotor(sk, geom, sym, mesh, r_dom, values)
        sk.label(*_polar((r_dom + r_surf) / 2, sector / 2), "Air", mesh_size=2 * h, group=ROTOR_GROUP)
    else:
        _draw_generic_rotor(sk, type_id, geom, sym, mesh, {"field_mode": "current_density", "field_J": 0.0}, r_dom,
                            _ROTOR_ROLES)
    sk.arc((0, 0), r_dom, 0, sector, mesh["arc_deg"], boundary="A0", group=ROTOR_GROUP)
    for ang in (0.0, sector):
        sk.line((0, 0), _polar(r_dom, ang), group=ROTOR_GROUP)
    sk.finalize()
    if t_sl:
        label_sleeve_pockets(sk, r_out, mesh)
    problems = sk.region_report()
    if problems and sk.repair():
        problems = sk.region_report()
    if problems:
        raise ValueError("Mechanical model topology check failed: " + "; ".join(problems[:3]))
    sk.pair_periodic(0.0, sector, "PB")
    from .sleeve import sleeve_material

    return MechModel(sketch=sk, sector_deg=sector, repeats=2 * p // poles, type_id=type_id, geom=geom, h=h,
                     materials=default_materials(values),
                     yield_strength=float(values.get("mech_yield", 350.0)) * 1e6, r_out=r_surf, air_gap=gap,
                     r_gap=r_surf, label="inner rotor" if len(parts) > 1 else "",
                     r_sleeve_in=r_out if t_sl else 0.0,
                     interference=float(values.get("sleeve_interference", 0.0)) if t_sl else 0.0,
                     sleeve=sleeve_material(values) if t_sl else None, **_shaft_settings(values))


def mesh_with_femm(mm: MechModel, session, workdir: str) -> tuple[np.ndarray, np.ndarray]:
    """Mesh the sector in FEMM: ``(nodes [mm] (N, 2), triangles (M, 3) 0-based)``."""
    from .runner import fast_table, write_model

    names = {lb.material for lb in mm.sketch.labels}
    bounds = {"A0": {"format": 0}} | {s.boundary: {"format": 4} for s in mm.sketch.segments
                                       if s.boundary.startswith("PB")}
    model = SimpleNamespace(sketch=mm.sketch, precision=1e-8, depth_mm=1.0, min_angle=30.0, boundaries=bounds,
                            materials={n: {"mu": 1.0, "Hc": 0.0, "J": 0.0} for n in names})
    f = session
    write_model(f, model)
    fem = os.path.join(workdir, f"torqueforge_mech_{os.getpid()}.fem").replace("\\", "/")
    f.mi_saveas(fem)
    f.mi_analyze(1)
    f.mi_loadsolution()
    nodes = fast_table(f, "mo_getallnodes()", 2)
    if nodes is None:
        nodes = np.array(f.mo_getallnodes(), dtype=float)
    elems = fast_table(f, "mo_getallelements()", 7)
    if elems is None:
        elems = np.array(f.mo_getallelements(), dtype=float)
    for path in (fem, os.path.splitext(fem)[0] + ".ans"):
        try:
            os.remove(path)
        except OSError:
            pass
    return nodes[:, :2].astype(float), elems[:, :3].astype(int) - 1


def classify(mm: MechModel, nodes: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Region name per triangle (from the rotor preview polygons at the element centroid); "" = air."""
    import shapely

    mt = MACHINE_TYPES[mm.type_id]
    n_poles = round(mm.sector_deg * mm.geom["Zp"] / 180.0)
    polys, _, _ = mt.build_rotor(mm.geom, num_poles=n_poles, rotate_deg=0.0)
    c = nodes[tri].mean(axis=1)
    out = np.full(len(tri), "", dtype=object)
    for key, region in _POLY_REGION.items():
        g = polys.get(key)
        if g is None or g.is_empty:
            continue
        hit = shapely.contains_xy(g, c[:, 0], c[:, 1]) & (out == "")
        out[hit] = region
    return out


def _components(tri: np.ndarray, n_nodes: int) -> np.ndarray:
    """Connected-component label per node of the mesh ``tri`` (-1 for unused nodes)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_nodes, n_nodes))
    _, lab = connected_components(g, directed=False)
    used = np.zeros(n_nodes, dtype=bool)
    used[tri.ravel()] = True
    return np.where(used, lab, -1)


def bond_floating_parts(nodes: np.ndarray, tri: np.ndarray, region: np.ndarray, r_out: float,
                        r_gap_outer: float | None = None):
    """Solid parts that are not connected to the shaft would make the stiffness matrix singular, e.g. a
    field coil surrounded by its slot liner (air in the magnetic model). Enclosed air pockets touching
    such a part become slot insulation ("liner"); parts that are still loose are dropped (air) and
    reported. ``r_gap_outer``: air-gap radius of an outer rotor (its air gap is on the inside).
    Returns ``(region, warnings)``."""
    region = region.copy()
    warnings: list[str] = []
    rn = np.hypot(nodes[:, 0], nodes[:, 1])
    origin = int(np.argmin(rn))
    centre = origin
    if (r_gap_outer is not None or not (region[np.isin(tri, origin).any(axis=1)] != "").any()) \
            and (region == "iron").any():  # ring or free bore: anchored in the lamination (its largest piece)
        iron = np.flatnonzero(region == "iron")
        lab = _components(tri[iron], len(nodes))
        big = np.bincount(lab[lab >= 0]).argmax()
        origin = int(np.flatnonzero(lab == big)[0])
    for attempt in range(2):
        solid = region != ""
        lab = _components(tri[solid], len(nodes))
        main = lab[origin]
        floating = np.flatnonzero((lab >= 0) & (lab != main))
        if not len(floating):
            return region, warnings
        if attempt == 1:
            loose = np.isin(tri, floating).any(axis=1) & solid
            kinds = ", ".join(sorted({REGION_LABELS.get(r, r) for r in region[loose]}))
            warnings.append(f"Parts not connected to the rotor were left out ({kinds}, {loose.sum()} elements).")
            region[loose] = ""
            return region, warnings
        air = np.flatnonzero(~solid)
        alab = _components(tri[air], len(nodes))
        r = np.hypot(nodes[:, 0], nodes[:, 1])
        touch = np.zeros(len(nodes), dtype=bool)
        touch[floating] = True
        for c in np.unique(alab[alab >= 0]):
            members = np.flatnonzero(alab == c)
            open_to_gap = (r[members].min() < r_gap_outer - 1e-6 if r_gap_outer is not None
                           else r[members].max() > r_out + 1e-6 or centre in members)  # or the (free) bore
            if open_to_gap or not touch[members].any():
                continue  # open to the air gap (barriers, inter-pole space) or not holding a loose part
            region[air[np.isin(tri[air], members).all(axis=1)]] = "liner"
    return region, warnings


@dataclass
class MechResult:
    """Linear centrifugal solution at ω = 1 rad/s (scale stresses and displacements with ω²)."""

    nodes: np.ndarray  # (N, 2) [mm], solid nodes only
    tri: np.ndarray  # (M, 3) solid triangles
    region: np.ndarray  # (M,) region name per triangle
    u: np.ndarray  # (N, 2) displacement [m] at 1 rad/s
    stress: np.ndarray  # (M, 3) σ_x, σ_y, τ_xy [Pa] at 1 rad/s
    sector_deg: float
    repeats: int
    yield_strength: float  # lamination [Pa]
    r_out: float  # [mm]
    air_gap: float  # [mm]
    pole_pairs: int
    h: float
    materials: dict = field(default_factory=dict)
    outer: bool = False  # outer rotor: the air gap is at r_gap (inside), growth opens the gap
    r_gap: float = 0.0
    label: str = ""
    mass_kg_per_m: float = 0.0  # rotor mass per metre stack (full machine)
    warnings: list[str] = field(default_factory=list)
    u0: np.ndarray | None = None  # pre-stress (sleeve interference) displacement [m], speed independent
    stress0: np.ndarray | None = None  # pre-stress [Pa]
    r_sleeve_in: float = 0.0  # inner radius of the sleeve [mm]; 0: no sleeve
    interference: float = 0.0  # radial interference of the sleeve [mm]
    sleeve: object | None = None  # SleeveMaterial of the run (strength; overridden in evaluate)
    shaft_joint: str = "bonded"  # "none", "free", "press", "bonded" (see :func:`shaft_joint`)
    shaft_interference: float = 0.0  # radial interference of a press-fitted shaft [mm]
    r_shaft: float = 0.0  # radius of the shaft–hub joint [mm]
    shaft_strength: float = 300e6  # yield strength of the shaft of the run [Pa]
    surface_magnets: bool = False  # magnets directly under the sleeve (retention check)
    notes: list[str] = field(default_factory=list)  # how the model was set up (joints, sleeve, temperature)
    mass_by_region: dict = field(default_factory=dict)  # [kg/m] per region (full machine)

    @property
    def von_mises(self) -> np.ndarray:
        """Von Mises stress per triangle [Pa] of the centrifugal load at 1 rad/s (plane stress)."""
        return _von_mises(self.stress)

    def _peak_operator(self, reg: str):
        """``(candidate elements, sparse averaging matrix)`` of region ``reg``: row i averages the stress tensor
        over the elements of the region within ``PEAK_RADIUS_MM`` of candidate i (area-weighted). Candidates are the
        elements with at least 20 % of the region's highest element stress, of the centrifugal and of the pre-stress
        field – the averaged peak always lies among them."""
        ops = _PEAK_OPS.get(id(self))
        if ops is None:
            ops = _PEAK_OPS[id(self)] = {}
            weakref.finalize(self, _PEAK_OPS.pop, id(self), None)
        if reg not in ops:
            from scipy.sparse import csr_matrix
            from scipy.spatial import cKDTree

            sel = np.flatnonzero(self.region == reg)
            c = self.nodes[self.tri[sel]].mean(axis=1)
            e1 = self.nodes[self.tri[sel, 1]] - self.nodes[self.tri[sel, 0]]
            e2 = self.nodes[self.tri[sel, 2]] - self.nodes[self.tri[sel, 0]]
            area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
            hot = np.zeros(len(sel), dtype=bool)
            for s in (self.stress, getattr(self, "stress0", None)):
                if s is not None:
                    vm = _von_mises(s[sel])
                    hot |= vm >= 0.2 * vm.max() if vm.max() > 0 else False
            cand = np.flatnonzero(hot)
            nb = cKDTree(c).query_ball_point(c[cand], PEAK_RADIUS_MM)
            rows = np.repeat(np.arange(len(cand)), [len(x) for x in nb])
            cols = np.concatenate([np.asarray(x, dtype=int) for x in nb]) if len(cand) else np.zeros(0, int)
            w = area[cols]
            w = w / np.bincount(rows, weights=w, minlength=len(cand))[rows]
            ops[reg] = (sel[cand], csr_matrix((w, (rows, sel[cols])), shape=(len(cand), len(self.tri))))
        return ops[reg]

    def peak_von_mises(self, stress: np.ndarray, reg: str) -> tuple[float, int]:
        """``(peak von Mises stress [Pa], element)`` of region ``reg`` for the element stresses ``stress`` (M, 3):
        the stress tensor averaged over ``PEAK_RADIUS_MM`` around the element (see the module docstring)."""
        cand, op = self._peak_operator(reg)
        if len(cand) == 0:
            return 0.0, -1
        vm = _von_mises(op @ stress)
        i = int(np.argmax(vm))
        return float(vm[i]), int(cand[i])

    def stress_at(self, speed_rpm: float) -> np.ndarray:
        """(σ_x, σ_y, τ_xy) per triangle [Pa] at ``speed_rpm``: pre-stress + ω²·centrifugal."""
        s = self.stress * self.omega(speed_rpm) ** 2
        return s if getattr(self, "stress0", None) is None else s + self.stress0

    def von_mises_at(self, speed_rpm: float) -> np.ndarray:
        return _von_mises(self.stress_at(speed_rpm))

    def u_at(self, speed_rpm: float) -> np.ndarray:
        """Displacement per node [m] at ``speed_rpm``."""
        u = self.u * self.omega(speed_rpm) ** 2
        return u if getattr(self, "u0", None) is None else u + self.u0

    def _polar(self, stress: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Radial and hoop stress of the triangles ``sel``."""
        c = self.nodes[self.tri[sel]].mean(axis=1)
        th = np.arctan2(c[:, 1], c[:, 0])
        cs, sn = np.cos(th), np.sin(th)
        sx, sy, t = stress[sel].T
        return sx * cs**2 + 2 * t * sn * cs + sy * sn**2, sx * sn**2 - 2 * t * sn * cs + sy * cs**2

    def _peak_fn(self, reg: str):
        """``n -> peak von Mises stress [Pa]`` of region ``reg`` at speed n [rpm] (pre-stress included): the averaging
        operator applied once to both load cases, every speed is a cheap combination."""
        cand, op = self._peak_operator(reg)
        if len(cand) == 0:
            return lambda n: 0.0
        s1 = op @ self.stress
        s0 = op @ self.stress0 if getattr(self, "stress0", None) is not None else np.zeros_like(s1)
        return lambda n: float(_von_mises(s0 + self.omega(n) ** 2 * s1).max())

    def _magnet_pressure(self) -> float | None:
        """Mean radial pressure [Pa] of the whole magnet mass on the sleeve's bore at 1 rad/s (an adhesive carries no
        tension: the sleeve alone holds the magnets), p = Σ ρ·A·r / (2π·r_in); None without surface magnets."""
        mag = self.region == "magnet"
        if not mag.any() or not (self.region == "sleeve").any() or not getattr(self, "r_sleeve_in", 0.0):
            return None
        if not len(np.intersect1d(np.unique(self.tri[mag]), np.unique(self.tri[self.region == "sleeve"]))):
            return None  # buried magnets (IPM): the lamination holds them, not the sleeve
        e1 = self.nodes[self.tri[mag, 1]] - self.nodes[self.tri[mag, 0]]
        e2 = self.nodes[self.tri[mag, 2]] - self.nodes[self.tri[mag, 0]]
        area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2 * 1e-6  # [m²]
        rc = np.hypot(*self.nodes[self.tri[mag]].mean(axis=1).T) * 1e-3
        rho_m = self.materials["magnet"].rho if "magnet" in self.materials else 7500.0
        return float(rho_m * (area * rc).sum() * 360.0 / self.sector_deg / (2 * math.pi * self.r_sleeve_in * 1e-3))

    def retention(self, speed_rpm: float, sleeve=None) -> dict | None:
        """The sleeve alone holding the surface magnets (adhesive without tension, magnets lifted off the lamination):
        a free rotating ring a = r_sleeve_in … b = r_out under the mean magnet pressure p at its bore, plane-stress
        Lamé solution (exact for the ring). ``{"p", "hoop", "vm"}`` [Pa] at the bore (where both are largest); None
        without surface magnets. Independent of an interference fit: once the magnets lift off, the sleeve no longer
        presses on the lamination."""
        ops = _PEAK_OPS.get(id(self))
        if ops is None:
            ops = _PEAK_OPS[id(self)] = {}
            weakref.finalize(self, _PEAK_OPS.pop, id(self), None)
        if "_magnet_pressure" not in ops:
            ops["_magnet_pressure"] = self._magnet_pressure()
        p1 = ops["_magnet_pressure"]
        if p1 is None:
            return None
        mat = sleeve or getattr(self, "sleeve", None)
        mm = self.materials.get("sleeve")
        rho = mat.density if mat is not None else mm.rho
        nu = mat.nu if mat is not None else mm.nu
        a, b = self.r_sleeve_in * 1e-3, self.r_out * 1e-3
        w2 = self.omega(speed_rpm) ** 2
        p = p1 * w2
        k = (3 + nu) / 8 * rho * w2
        c2 = (p + k * (b**2 - a**2)) * a**2 * b**2 / (b**2 - a**2)
        c1 = k * b**2 + c2 / b**2
        hoop = c1 + c2 / a**2 - (1 + 3 * nu) / 8 * rho * w2 * a**2
        return {"p": p, "hoop": hoop, "vm": math.sqrt(hoop**2 + hoop * p + p**2)}

    def retention_hoop(self, speed_rpm: float) -> float | None:
        """Hoop stress [Pa] at the sleeve's bore when it alone holds the magnets (see :meth:`retention`)."""
        ret = self.retention(speed_rpm)
        return None if ret is None else ret["hoop"]

    def _contact(self, reg: str = "sleeve", radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Interface of region ``reg`` (sleeve, shaft) with the other solid parts: its nodes and their tributary lengths
        [m] (half of every interface edge at the node) – the element edges ``reg`` shares with them (the arcs of the
        drawing are polygons in the mesh: the nodes are not exactly on a circle). Edges over air pockets are no
        interface. ``radius``: unused (kept for callers)."""
        both = np.zeros(len(self.nodes), dtype=bool)
        both[np.intersect1d(np.unique(self.tri[self.region == reg]), np.unique(self.tri[self.region != reg]))] = True

        def edges(tris):
            e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            e = np.sort(e[both[e[:, 0]] & both[e[:, 1]]], axis=1)
            return {tuple(x) for x in e}

        shared = edges(self.tri[self.region == reg]) & edges(self.tri[self.region != reg])
        length: dict[int, float] = {}
        for i, j in shared:
            half = 0.5e-3 * float(np.hypot(*(self.nodes[i] - self.nodes[j])))
            length[i] = length.get(i, 0.0) + half
            length[j] = length.get(j, 0.0) + half
        idx = np.array(sorted(length), dtype=int)
        return idx, np.array([length[i] for i in idx])

    def _contact_force(self, stress: np.ndarray, body: bool, reg: str = "sleeve") -> np.ndarray:
        """Radial force [N/m] the rest of the rotor exerts on region ``reg`` at every node (outwards positive): the
        internal forces of its elements minus their own load (centrifugal at 1 rad/s if ``body``)."""
        sel = np.flatnonzero(self.region == reg)
        t = self.tri[sel]
        p = self.nodes[t] * 1e-3  # [m]
        x, y = p[..., 0], p[..., 1]
        bb = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
        cc = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
        sx, sy, txy = stress[sel].T
        # B^T·σ·A of a constant-strain triangle: f_x,i = (b_i·σ_x + c_i·τ)/2, f_y,i = (c_i·σ_y + b_i·τ)/2 (signed area)
        sign = np.sign((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        fx = (bb * sx[:, None] + cc * txy[:, None]) / 2 * sign[:, None]
        fy = (cc * sy[:, None] + bb * txy[:, None]) / 2 * sign[:, None]
        if body:  # consistent nodal loads of ρ·(x, y) (ω = 1 rad/s)
            rho = self.materials[reg].rho if reg in self.materials else self.sleeve.density
            area = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2
            fx = fx - (rho * area / 12)[:, None] * (x.sum(axis=1)[:, None] + x)
            fy = fy - (rho * area / 12)[:, None] * (y.sum(axis=1)[:, None] + y)
        f = np.zeros((len(self.nodes), 2))
        np.add.at(f[:, 0], t, fx)
        np.add.at(f[:, 1], t, fy)
        r = np.hypot(self.nodes[:, 0], self.nodes[:, 1])
        return (f[:, 0] * self.nodes[:, 0] + f[:, 1] * self.nodes[:, 1]) / np.where(r > 0, r, 1.0)

    def _contact_pressure(self, reg: str, radius: float, sign: float) -> tuple | None:
        """Contact pressure of the joint of ``reg`` on the circle ``radius``: ``(p0, p1, length)`` per interface node
        with p = p0 + ω²·p1 [Pa] (positive: pressed; negative: the bonded model pulls – a real joint opens there);
        ``sign`` +1 if the rest pushes ``reg`` outwards when pressed (sleeve), −1 if inwards (shaft)."""
        k, length = self._contact(reg, radius)
        if not len(k):
            return None
        p1 = sign * self._contact_force(self.stress, True, reg)[k] / length
        p0 = (sign * self._contact_force(self.stress0, False, reg)[k] / length
              if getattr(self, "stress0", None) is not None else np.zeros(len(k)))
        return p0, p1, length

    @staticmethod
    def _contact_figures(p0: np.ndarray, p1: np.ndarray, length: np.ndarray, speed_rpm: float) -> dict:
        """Mean / minimum contact pressure at ``speed_rpm`` and at standstill, the lift-off speed of the mean pressure
        and the first local lift-off (the speed at which the pressure at the first interface node reaches 0)."""
        w2 = MechResult.omega(speed_rpm) ** 2
        mean = lambda q: float((q * length).sum() / length.sum())
        tol = 1e-9 * max(float(np.abs(p0).max()), float(np.abs(p1).max()) * 1e6, 1e-30)

        def lift(q0, q1):  # speed at which q0 + ω²·q1 reaches 0 (∞: never; 0: not pressed at standstill)
            if q0 <= tol:
                return math.inf if q0 > -tol and q1 > 0 else 0.0
            return math.inf if q1 >= 0 else math.sqrt(-q0 / q1) * 60 / (2 * math.pi)

        return {"p_mean": mean(p0 + w2 * p1), "p_min": float((p0 + w2 * p1).min()), "p0_mean": mean(p0),
                "p0_min": float(p0.min()), "liftoff_speed": lift(mean(p0), mean(p1)),
                "liftoff_local": min(lift(a, b) for a, b in zip(p0, p1, strict=True))}

    def sleeve_figures(self, speed_rpm: float, sleeve=None) -> dict | None:
        """Sleeve key figures at ``speed_rpm`` (``sleeve``: SleeveMaterial, default the one of the run).

        Two models; the larger stress governs the safety factor and the failure speed:

        * the bonded model (FE, pre-stress of the interference included) – exact while every joint under the sleeve
          is pressed;
        * the retention of the surface magnets by the sleeve alone (:meth:`retention`) – exact once the magnets have
          lifted off the lamination: an adhesive is not credited with tension.

        Composites are checked with the hoop stress, metals with the von Mises stress. Also the contact pressure on
        the rotor and its lift-off speeds."""
        if not getattr(self, "r_sleeve_in", 0.0) or not (self.region == "sleeve").any():
            return None
        mat = sleeve or getattr(self, "sleeve", None)
        sel = self.region == "sleeve"
        _, hoop = self._polar(self.stress_at(speed_rpm), sel)
        strength = mat.strength_mpa * 1e6 if mat is not None else math.nan
        composite = bool(getattr(mat, "composite", False))
        if composite:
            _, h1 = self._polar(self.stress, sel)
            h0 = (self._polar(self.stress0, sel)[1] if getattr(self, "stress0", None) is not None
                  else np.zeros_like(h1))
            fe = lambda n: float((h0 + self.omega(n) ** 2 * h1).max())
        else:
            fe = self._peak_fn("sleeve")
        key = "hoop" if composite else "vm"
        has_ret = self.retention(0.0, mat) is not None
        ret = (lambda n: self.retention(n, mat)[key]) if has_ret else (lambda n: 0.0)
        check = lambda n: max(fe(n), ret(n))
        out = {"hoop_max": float(hoop.max()), "vm_max": self.peak_von_mises(self.stress_at(speed_rpm), "sleeve")[0],
               "strength": strength, "composite": composite, "fe_checked": fe(speed_rpm), "checked": check(speed_rpm)}
        out["fe_safety"] = strength / out["fe_checked"] if out["fe_checked"] > 0 else math.inf
        out["fe_failure_speed"] = _crossing_speed(fe, strength)
        out["safety"] = strength / out["checked"] if out["checked"] > 0 else math.inf
        out["failure_speed"] = _crossing_speed(check, strength)
        out["governing"] = "bonded model"
        if has_ret:  # the sleeve alone holds the magnets (adhesive without tension)
            r = self.retention(speed_rpm, mat)
            out["retention_hoop"], out["retention_vm"], out["retention_pressure"] = r["hoop"], r["vm"], r["p"]
            out["retention_checked"] = r[key]
            out["retention_safety"] = strength / r[key] if r[key] > 0 else math.inf
            out["retention_failure_speed"] = _crossing_speed(ret, strength)
            if r[key] >= out["fe_checked"]:
                out["governing"] = "retention"
        c = self._contact_pressure("sleeve", self.r_sleeve_in, 1.0)
        if c is not None:
            out |= self._contact_figures(*c, speed_rpm)
        return out

    def shaft_figures(self, speed_rpm: float, strength: float | None = None) -> dict | None:
        """Shaft key figures at ``speed_rpm`` (None without a shaft in the model): peak von Mises stress against its
        yield strength [Pa] (default: the one of the run), safety factor, the speed at which it yields and – for a
        press fit or a bonded joint – the contact pressure in the joint with its lift-off speeds."""
        if not (self.region == "shaft").any():
            return None
        strength = getattr(self, "shaft_strength", 300e6) if strength is None else strength
        peak = self._peak_fn("shaft")
        vm = peak(speed_rpm)
        out = {"joint": getattr(self, "shaft_joint", "bonded"), "max": vm, "strength": strength,
               "safety": strength / vm if vm > 0 else math.inf, "failure_speed": _crossing_speed(peak, strength)}
        if out["joint"] in ("press", "bonded") and getattr(self, "r_shaft", 0.0):
            c = self._contact_pressure("shaft", self.r_shaft, -1.0)
            if c is not None:
                out |= self._contact_figures(*c, speed_rpm)
                out["interference"] = getattr(self, "shaft_interference", 0.0)
        return out

    @staticmethod
    def omega(speed_rpm: float) -> float:
        return speed_rpm / 60 * 2 * math.pi

    def radial_displacement(self, u: np.ndarray | None = None) -> np.ndarray:
        """u_r per node [m] of ``u`` (default: the centrifugal displacement at 1 rad/s)."""
        u = self.u if u is None else u
        r = np.hypot(self.nodes[:, 0], self.nodes[:, 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(r > 0, (u[:, 0] * self.nodes[:, 0] + u[:, 1] * self.nodes[:, 1]) / r, 0.0)

    def evaluate(self, speed_rpm: float, yield_strength: float | None = None, sleeve=None, wedge=None,
                 shaft_strength: float | None = None) -> dict:
        """Key figures at ``speed_rpm`` (``yield_strength`` [Pa] overrides the value of the run, ``sleeve`` the
        sleeve material for its strength check, ``wedge`` the material of the rotor wedges for theirs,
        ``shaft_strength`` [Pa] the yield strength of the shaft). ``alerts``: the failed checks (safety factor < 1,
        joints that open below the speed) – empty if everything holds."""
        if yield_strength is not None:
            self.yield_strength = yield_strength
        stress = self.stress_at(speed_rpm)
        vm = _von_mises(stress)
        out = {"speed_rpm": speed_rpm, "regions": {}}
        c = self.nodes[self.tri].mean(axis=1)
        for reg in REGIONS:
            sel = self.region == reg
            if sel.any():
                peak, k = self.peak_von_mises(stress, reg)
                out["regions"][reg] = {"max": peak, "mean": float(vm[sel].mean()), "radius": float(np.hypot(*c[k])),
                                       "element": k, "max_element": float(vm[sel].max())}
        iron = out["regions"].get("iron", {"max": math.nan})["max"]
        out["iron_max"] = iron
        out["yield"] = self.yield_strength
        out["safety"] = self.yield_strength / iron if iron > 0 else math.inf
        iron_sel = self.region == "iron"
        out["yield_speed"] = (_crossing_speed(self._peak_fn("iron"), self.yield_strength) if iron_sel.any()
                              else math.inf)
        r = np.hypot(self.nodes[:, 0], self.nodes[:, 1])
        if self.outer:  # the surface at the air gap is the inside of the ring (growth widens the gap)
            surface = r < self.r_gap + 0.05 * self.h + 1e-6
        else:
            surface = r > self.r_out - 0.05 * self.h - 1e-6
        ur = self.radial_displacement(self.u_at(speed_rpm)) * 1e3  # [mm]
        out["growth_max"] = float(ur[surface].max()) if surface.any() else math.nan
        out["growth_mean"] = float(ur[surface].mean()) if surface.any() else math.nan
        out["growth_gap_pct"] = 100 * out["growth_max"] / self.air_gap if self.air_gap else math.nan
        out["u_max"] = float(np.hypot(*(self.u_at(speed_rpm) * 1e3).T).max())
        out["sleeve"] = self.sleeve_figures(speed_rpm, sleeve)
        out["wedge"] = self.wedge_figures(speed_rpm, wedge)
        out["shaft"] = self.shaft_figures(speed_rpm, shaft_strength)
        out["alerts"] = mech_alerts(out)
        return out

    def wedge_figures(self, speed_rpm: float, wedge) -> dict | None:
        """Strength check of the rotor wedges / pole separators (None without wedges or material): peak von Mises
        stress against the strength of the material (metals R_p0.2, plastics and laminates their tensile or flexural
        strength), safety factor and the speed at which the peak reaches the strength."""
        if wedge is None or not (self.region == "wedge").any():
            return None
        peak = self._peak_fn("wedge")
        vm = peak(speed_rpm)
        strength = float(wedge.strength_mpa) * 1e6
        return {"name": wedge.name, "max": vm, "strength": strength, "kind": wedge.strength_kind,
                "safety": strength / vm if vm > 0 else math.inf, "failure_speed": _crossing_speed(peak, strength)}

    def max_stress_curve(self, speeds: np.ndarray) -> dict[str, np.ndarray]:
        """Peak von Mises stress [Pa] per region over ``speeds`` [rpm] (pre-stress included)."""
        out = {}
        for reg in REGIONS:
            if (self.region == reg).any():
                f = self._peak_fn(reg)
                out[reg] = np.array([f(n) for n in np.asarray(speeds, dtype=float)])
        return out

    def outlines(self) -> np.ndarray:
        """Edges between different regions and on the outer border: (K, 2, 2) [mm]."""
        e = np.sort(np.concatenate([self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]]), axis=1)
        reg = np.tile(self.region, 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, reg = e[order], reg[order]
        same = np.all(e[1:] == e[:-1], axis=1)
        keep = np.ones(len(e), dtype=bool)
        pair = np.flatnonzero(same)
        inner = pair[reg[pair] == reg[pair + 1]]  # shared edge inside one region: not drawn
        keep[inner] = keep[inner + 1] = False
        keep[pair[reg[pair] != reg[pair + 1]] + 1] = False  # interface: draw once
        lines = self.nodes[e[keep]]
        if self.sector_deg < 360 - 1e-9:  # the sector cuts are no borders of the rotor
            th = math.radians(self.sector_deg)
            on0 = (np.abs(lines[..., 1]) < 1e-4).all(axis=1)
            on1 = (np.abs(-lines[..., 0] * math.sin(th) + lines[..., 1] * math.cos(th)) < 1e-4).all(axis=1)
            lines = lines[~(on0 | on1)]
        return lines


def mech_alerts(ev: dict) -> list[str]:
    """The failed checks of an evaluation (:meth:`MechResult.evaluate`): safety factor < 1 of the lamination, the
    sleeve, the wedges or the shaft, and joints that open below the evaluation speed. Empty: everything holds."""
    out = []
    n = ev["speed_rpm"]
    fs = lambda x: "∞" if not math.isfinite(x) else f"{x:.0f}"
    if ev.get("safety", math.inf) < 1:
        out.append(f"Lamination: safety factor {ev['safety']:.2f} < 1 – the peak stress exceeds the yield strength; "
                   f"it yields at {fs(ev['yield_speed'])} rpm.")
    sl = ev.get("sleeve")
    if sl is not None:
        if sl["safety"] < 1:
            out.append(f"Sleeve: safety factor {sl['safety']:.2f} < 1 – it reaches its strength at "
                       f"{fs(sl['failure_speed'])} rpm.")
        if sl.get("liftoff_speed", math.inf) < n:
            out.append(f"Sleeve: the mean contact pressure on the rotor is lost at {fs(sl['liftoff_speed'])} rpm, below "
                       "the evaluation speed – more interference needed (the bonded model is not valid beyond it).")
    wd = ev.get("wedge")
    if wd is not None and wd["safety"] < 1:
        out.append(f"Wedges: safety factor {wd['safety']:.2f} < 1 – they reach their strength at "
                   f"{fs(wd['failure_speed'])} rpm.")
    sh = ev.get("shaft")
    if sh is not None:
        if sh["safety"] < 1:
            out.append(f"Shaft: safety factor {sh['safety']:.2f} < 1 – it yields at {fs(sh['failure_speed'])} rpm.")
        if sh["joint"] == "press" and sh.get("liftoff_local", math.inf) < n:
            out.append(f"Shaft press fit: the joint opens locally at {fs(sh['liftoff_local'])} rpm, below the "
                       "evaluation speed – more interference needed; the results above it are not valid (the free "
                       "bore gives the opened joint).")
    return out


def _von_mises(stress: np.ndarray) -> np.ndarray:
    sx, sy, t = stress.T
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3 * t**2)


N_SEARCH_MAX = 1e7  # [rpm] upper end of the yield / failure speed search (n_max may be up to 1e6 rpm, × overspeed)


def _crossing_speed(stress_of, limit: float, n_hi: float = N_SEARCH_MAX) -> float:
    """Lowest speed [rpm] at which ``stress_of(speed)`` reaches ``limit`` (∞ if not below ``n_hi``): a scan in 2 %
    steps (the pre-stress can make the curve fall first), then bisection."""
    if not (limit > 0) or not math.isfinite(limit):
        return math.inf
    if stress_of(0.0) >= limit:
        return 0.0
    grid = np.concatenate([[0.0], np.geomspace(100.0, n_hi, 600)])
    prev = 0.0
    for n in grid[1:]:
        if stress_of(n) >= limit:
            lo, hi = prev, n
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if stress_of(mid) >= limit else (mid, hi)
            return hi
        prev = n
    return math.inf


def _rot(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def _detach(nodes_mm: np.ndarray, tri: np.ndarray, region: np.ndarray, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Separate the elements of region ``part`` from the rest of the mesh: the nodes they share with other solid
    elements are duplicated and the copies given to ``part`` (two bodies that touch without any connection – a free
    joint). Returns ``(nodes, tri)``."""
    sel = region == part
    other = (region != part) & (region != "")
    shared = np.intersect1d(np.unique(tri[sel]), np.unique(tri[other]))
    if not len(shared):
        return nodes_mm, tri
    new = np.full(len(nodes_mm), -1)
    new[shared] = len(nodes_mm) + np.arange(len(shared))
    tri = tri.copy()
    t = tri[sel]
    tri[sel] = np.where(new[t] >= 0, new[t], t)
    return np.vstack([nodes_mm, nodes_mm[shared]]), tri


DIRECT_NNZ_MAX = 2_000_000  # stiffness matrices up to this size are factorised directly (SuperLU, about 1.4 GB)
PCG_RTOL = 1e-12  # relative residual of every CG run (iterative solves of larger systems)
PCG_BACKWARD = 1e-14  # normwise backward error to reach (the direct solver reaches a few 1e-16)


def _aggregate(C) -> np.ndarray:
    """Greedy aggregation of the nodes of the (symmetric) node graph ``C`` (CSR): every node whose neighbours are
    all free starts an aggregate with them, the rest join a neighbouring aggregate. Aggregate index per node."""
    n = C.shape[0]
    ptr, idx = C.indptr, C.indices
    agg = np.full(n, -1, dtype=np.int64)
    count = 0
    for i in range(n):  # pass 1: root nodes with all neighbours unaggregated
        if agg[i] >= 0:
            continue
        nb = idx[ptr[i]:ptr[i + 1]]
        if (agg[nb] < 0).all():
            agg[nb] = count
            agg[i] = count
            count += 1
    for _ in range(2):  # pass 2: join the aggregate of a neighbour (vectorised sweeps)
        rest = np.flatnonzero(agg < 0)
        if not len(rest):
            break
        for i in rest:
            nb = idx[ptr[i]:ptr[i + 1]]
            a = agg[nb]
            a = a[a >= 0]
            if len(a):
                agg[i] = a[0]
    rest = np.flatnonzero(agg < 0)  # pass 3: isolated leftovers form their own aggregates
    agg[rest] = count + np.arange(len(rest))
    return agg


def _tentative(agg: np.ndarray, dof_node: np.ndarray, B: np.ndarray):
    """Tentative prolongator of smoothed aggregation: the near-null-space vectors ``B`` restricted to every aggregate
    and orthonormalised (QR). Returns ``(P, B_coarse, coarse node of every coarse dof)``."""
    from scipy.sparse import csr_matrix

    a_of = agg[dof_node]
    order = np.argsort(a_of, kind="stable")
    sizes = np.bincount(a_of, minlength=int(a_of.max()) + 1)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    rows, cols, vals, bc, cnode = [], [], [], [], []
    n_c = 0
    for s in np.unique(sizes):
        aggs = np.flatnonzero(sizes == s)
        if s == 0:
            continue
        members = order[starts[aggs][:, None] + np.arange(s)[None, :]]  # (m, s) dofs of each aggregate
        q, r = np.linalg.qr(B[members])  # (m, s, kk), (m, kk, k) with kk = min(s, k)
        kk = q.shape[2]
        # drop dependent columns (aggregates with fewer independent modes than k)
        keep = np.abs(np.diagonal(r, axis1=1, axis2=2)) > 1e-10 * np.abs(r).max(axis=(1, 2))[:, None]
        for j in range(kk):
            m = keep[:, j]
            if not m.any():
                continue
            ids = n_c + np.arange(m.sum())
            n_c += int(m.sum())
            rows.append(members[m].ravel())
            cols.append(np.repeat(ids, s))
            vals.append(q[m, :, j].ravel())
            bc.append(r[m, j, :])
            cnode.append(aggs[m])
    P = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(B), n_c))
    return P, np.concatenate(bc), np.concatenate(cnode)


class _AMG:
    """Smoothed-aggregation algebraic multigrid for the symmetric positive definite stiffness matrix, near null space:
    the rigid-body modes; Chebyshev smoothing (symmetric, so the V-cycle is an SPD preconditioner for CG); the
    coarsest level is factorised directly."""

    def __init__(self, A, B: np.ndarray, dof_node: np.ndarray):
        from scipy.sparse import csr_matrix, diags
        from scipy.sparse.linalg import splu

        self.levels = []
        A = A.tocsr()
        while A.shape[0] > 4000 and len(self.levels) < 12:
            nn = int(dof_node.max()) + 1
            M = csr_matrix((np.ones(A.shape[0]), (np.arange(A.shape[0]), dof_node)), shape=(A.shape[0], nn))
            C = (M.T @ abs(A) @ M).tocsr()
            C.setdiag(0.0)
            C.eliminate_zeros()
            agg = _aggregate(C)
            P_t, B_c, node_c = _tentative(agg, dof_node, B)
            if P_t.shape[1] >= 0.8 * A.shape[0]:
                break
            d_inv = 1.0 / A.diagonal()
            rho = self._spectral_radius(A, d_inv)
            P = (P_t - (4.0 / (3.0 * rho)) * (diags(d_inv) @ (A @ P_t))).tocsr()
            self.levels.append((A, P, d_inv, rho))
            A = (P.T @ A @ P).tocsr()
            B, dof_node = B_c, node_c
        self.coarse = splu(A.tocsc())

    @staticmethod
    def _spectral_radius(A, d_inv, its: int = 20) -> float:
        x = np.random.default_rng(0).standard_normal(A.shape[0])
        lam = 1.0
        for _ in range(its):
            y = d_inv * (A @ x)
            lam = float(np.linalg.norm(y) / np.linalg.norm(x))
            x = y / np.linalg.norm(y)
        return 1.1 * lam

    @staticmethod
    def _chebyshev(A, d_inv, rho, b, x, degree: int = 3):
        """Chebyshev smoothing of D⁻¹A on [ρ/30, ρ]."""
        lo, hi = rho / 30.0, rho
        theta, delta = (hi + lo) / 2, (hi - lo) / 2
        sigma = theta / delta
        r = d_inv * (b - A @ x)
        rho_k = 1.0 / sigma
        d = r / theta
        for _ in range(degree):
            x = x + d
            r = r - d_inv * (A @ d)
            rho_n = 1.0 / (2 * sigma - rho_k)
            d = rho_n * rho_k * d + 2 * rho_n / delta * r
            rho_k = rho_n
        return x + d

    def vcycle(self, b: np.ndarray, k: int = 0) -> np.ndarray:
        if k == len(self.levels):
            return self.coarse.solve(b)
        A, P, d_inv, rho = self.levels[k]
        x = self._chebyshev(A, d_inv, rho, b, np.zeros_like(b))
        x = x + P @ self.vcycle(P.T @ (b - A @ x), k + 1)
        return self._chebyshev(A, d_inv, rho, b, x)


def _direct(A, exact_ilu: bool = False):
    """Exact sparse LU of the SPD matrix ``A`` (CSC): minimum-degree ordering of A + Aᵀ, the diagonal as pivots.
    ``exact_ilu``: through SuperLU's ILU driver with dropping switched off (drop tolerance 0 – a complete LU) – its
    storage grows with the actual fill instead of SuperLU's fixed estimate, but it is slow for large systems."""
    from scipy.sparse.linalg import spilu, splu

    opts = {"permc_spec": "MMD_AT_PLUS_A", "diag_pivot_thresh": 0.0, "options": {"SymmetricMode": True}}
    if exact_ilu:
        return spilu(A, drop_tol=0.0, fill_factor=8.0, drop_rule="basic", **opts)
    return splu(A, **opts)


def _factorize(A, rigid: np.ndarray | None = None, dof_node: np.ndarray | None = None):
    """Solver of the symmetric positive definite reduced stiffness matrix ``A`` (CSC); returns an object with
    ``solve(b)``.

    SuperLU (``splu``) reserves its working storage from a fixed fill estimate – about 0.7 kB per non-zero of A,
    whatever the actual fill: 3 GB for the 'normal' and more than 12 GB for the 'fine' mechanical mesh. Small systems
    (``DIRECT_NNZ_MAX``) are factorised directly. Larger ones are solved by conjugate gradients preconditioned with a
    smoothed-aggregation multigrid (near null space: the rigid-body modes ``rigid`` of the dofs, nodes ``dof_node``),
    followed by iterative refinement with the true residual until the normwise backward error
    |b − A·x|∞ / (‖A‖∞·|x|∞ + |b|∞) is below ``PCG_BACKWARD`` – the accuracy of the direct solver (same solution to
    about 1e-12), with a memory of a few times the matrix. Should the iteration not get there, an exact LU is used
    after all."""
    from scipy.sparse.linalg import LinearOperator, cg
    from scipy.sparse.linalg import norm as spnorm

    if A.nnz <= DIRECT_NNZ_MAX or rigid is None or dof_node is None:
        return _direct(A)
    A = A.tocsr()
    amg = _AMG(A, rigid, dof_node)
    M = LinearOperator(A.shape, amg.vcycle)
    a_norm = float(spnorm(A, np.inf))

    class _Iterative:
        def solve(self, b: np.ndarray) -> np.ndarray:
            if not b.any():
                return np.zeros_like(b)
            backward = lambda x, r: float(np.abs(r).max() / (a_norm * np.abs(x).max() + np.abs(b).max()))
            x = np.zeros_like(b)
            for _ in range(5):  # CG, then refinement with the true residual (the recursive one drifts)
                r = b - A @ x
                if x.any() and backward(x, r) <= PCG_BACKWARD:
                    return x
                dx, info = cg(A, r, rtol=PCG_RTOL, atol=0.0, maxiter=2000, M=M)
                if info < 0:
                    break
                x = x + dx
            if backward(x, b - A @ x) <= PCG_BACKWARD:
                return x
            return _direct(A.tocsc(), exact_ilu=A.nnz > 3 * DIRECT_NNZ_MAX).solve(b)

    return _Iterative()


def _rigid_constraints(xy_mm: np.ndarray, tri: np.ndarray, col: dict, master_of: dict, full: bool, tol_mm: float,
                       origin: np.ndarray) -> list[int]:
    """Reduced dofs to fix so that every body of the mesh is free of rigid-body motion. A body with the node at the
    origin: that node and one tangential dof (the rotation). A ring (no origin node): in a sector the cyclic constraint
    already excludes translations, only the rotation is fixed; a full ring also gets its translations fixed."""
    lab = _components(tri, len(xy_mm))
    r = np.hypot(xy_mm[:, 0], xy_mm[:, 1])
    slave = np.zeros(len(xy_mm), dtype=bool)
    slave[list(master_of)] = True
    edge0 = ~slave & ~origin & (np.abs(xy_mm[:, 1]) < tol_mm) & (xy_mm[:, 0] > 0)
    fixed: list[int] = []
    for c in np.unique(lab[lab >= 0]):
        members = np.flatnonzero(lab == c)
        o = members[origin[members]]
        if len(o):
            fixed += [col[2 * int(o[0])], col[2 * int(o[0]) + 1]]
        elif full:  # full ring without a centre: translations fixed at two nodes (tangential dofs)
            for ang in (math.pi / 2, math.pi):
                rm = r[members].max()
                k = int(members[np.argmin(np.hypot(xy_mm[members, 0] - rm * math.cos(ang),
                                                   xy_mm[members, 1] - rm * math.sin(ang)))])
                t = np.array([-math.sin(ang), math.cos(ang)])
                fixed.append(col[2 * k + int(np.argmax(np.abs(t)))])
        # the rotation: tangential dof (y) of the outermost node on the 0° edge (a master node)
        cand = members[edge0[members]]
        if len(cand):
            fixed.append(col[2 * int(cand[np.argmax(r[cand])]) + 1])
        else:
            free = members[~slave[members] & ~origin[members]]
            if not len(free):
                continue
            t_node = int(free[np.argmax(r[free])])
            th = math.atan2(xy_mm[t_node, 1], xy_mm[t_node, 0])
            fixed.append(col[2 * t_node + int(abs(math.cos(th)) > abs(math.sin(th)))])
    return fixed


def solve_centrifugal(nodes_mm: np.ndarray, tri: np.ndarray, region: np.ndarray, materials: dict[str, MechMaterial],
                      sector_deg: float, tol_mm: float = 1e-4, eigen: dict[str, float] | None = None,
                      detach: str | None = None) -> tuple:
    """Plane-stress CST solution of the centrifugal load at ω = 1 rad/s with cyclic symmetry over
    ``sector_deg`` (≥ 360: full rotor). Air triangles (region "") are dropped.
    Returns ``(nodes [mm], tri, region, u [m] per node, stress [Pa] per triangle)`` of the solid part.
    ``eigen``: isotropic eigenstrain per region (e.g. the shrink of a sleeve with interference); then a second load
    case without rotation is solved and ``(…, u0, stress0)`` of it are appended. ``detach``: a region that only touches
    the rest (its shared nodes are duplicated, see :func:`_detach`) – e.g. a shaft in a free bore; it is solved as a
    body of its own."""
    from scipy.sparse import coo_matrix, csr_matrix

    keep = region != ""
    tri, region = tri[keep], region[keep]
    if detach is not None and (region == detach).any():
        nodes_mm, tri = _detach(nodes_mm, tri, region, detach)
    used = np.unique(tri)
    remap = np.full(len(nodes_mm), -1)
    remap[used] = np.arange(len(used))
    tri = remap[tri]
    xy_mm = nodes_mm[used]
    xy = xy_mm * 1e-3
    n = len(xy)

    # element matrices (vectorised): B (M, 3, 6), D (M, 3, 3)
    p = xy[tri]  # (M, 3, 2)
    x, y = p[..., 0], p[..., 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    area2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    flip = area2 < 0  # orientation-independent
    area = np.abs(area2) / 2
    B = np.zeros((len(tri), 3, 6))
    B[:, 0, 0::2] = b
    B[:, 1, 1::2] = c
    B[:, 2, 0::2] = c
    B[:, 2, 1::2] = b
    B /= np.where(flip, -1.0, 1.0)[:, None, None] * (2 * area)[:, None, None]
    E = np.array([materials[r].E for r in region])
    nu = np.array([materials[r].nu for r in region])
    rho = np.array([materials[r].rho for r in region])
    D = np.zeros((len(tri), 3, 3))
    k = E / (1 - nu**2)
    D[:, 0, 0] = D[:, 1, 1] = k
    D[:, 0, 1] = D[:, 1, 0] = k * nu
    D[:, 2, 2] = k * (1 - nu) / 2
    Ke = np.einsum("mji,mjk,mkl->mil", B, D, B) * area[:, None, None]
    dofs = np.stack([2 * tri, 2 * tri + 1], axis=2).reshape(len(tri), 6)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    K = csr_matrix(coo_matrix((Ke.ravel(), (rows, cols)), shape=(2 * n, 2 * n)))

    # consistent nodal loads of b = ρ·ω²·(x, y) (linear in x, y): ∫N_i x dA = A/12·(Σx + x_i)
    F = np.zeros(2 * n)
    for d in range(2):
        s = p[..., d].sum(axis=1)
        fe = (rho * area / 12)[:, None] * (s[:, None] + p[..., d])
        np.add.at(F, 2 * tri + d, fe)

    # constraints: cyclic symmetry (slave = R·master), origin fixed, one tangential dof
    r = np.hypot(xy_mm[:, 0], xy_mm[:, 1])
    origin = r < tol_mm
    full = sector_deg >= 360 - 1e-9
    T_rows, T_cols, T_vals = [], [], []
    master_of = {}
    if not full:
        th = math.radians(sector_deg)
        on0 = np.flatnonzero((np.abs(xy_mm[:, 1]) < tol_mm) & (xy_mm[:, 0] > 0) & ~origin)
        rot_back = xy_mm @ _rot(-th).T
        on1 = np.flatnonzero((np.abs(rot_back[:, 1]) < tol_mm) & (rot_back[:, 0] > 0) & ~origin)
        body = _components(tri, n)  # detached bodies share positions: the partner is in the same body
        for j in on1:
            cand = on0[body[on0] == body[j]]
            if not len(cand):
                raise ValueError(f"No cyclic partner for the node at r = {r[j]:.4f} mm.")
            i = cand[np.argmin(np.abs(r[cand] - r[j]))]
            if abs(r[i] - r[j]) > max(tol_mm * 10, 1e-3):
                raise ValueError(f"No cyclic partner for the node at r = {r[j]:.4f} mm.")
            master_of[j] = i
        R = _rot(th)
    free = [i for i in range(n) if i not in master_of]
    col = {}
    for i in free:
        for d in range(2):
            col[2 * i + d] = len(col)
    for i in free:
        for d in range(2):
            T_rows.append(2 * i + d)
            T_cols.append(col[2 * i + d])
            T_vals.append(1.0)
    for j, i in master_of.items():
        for a in range(2):
            for bb in range(2):
                T_rows.append(2 * j + a)
                T_cols.append(col[2 * i + bb])
                T_vals.append(R[a, bb])
    T = csr_matrix(coo_matrix((T_vals, (T_rows, T_cols)), shape=(2 * n, len(col))))
    Kr = (T.T @ K @ T).tocsr()
    del K

    fixed =_rigid_constraints(xy_mm, tri, col, master_of, full, tol_mm, origin)
    keep_d = np.setdiff1d(np.arange(len(col)), fixed)
    # node and rigid-body modes (x, y translation, rotation) of every reduced dof: the near null space of the
    # multigrid preconditioner (see _factorize)
    dof_node = np.empty(len(col), dtype=int)
    dof_dir = np.empty(len(col), dtype=int)
    for g, c_ in col.items():
        dof_node[c_], dof_dir[c_] = g // 2, g % 2
    dn, dd = dof_node[keep_d], dof_dir[keep_d]
    rigid = np.zeros((len(keep_d), 3))
    rigid[dd == 0, 0] = 1.0
    rigid[dd == 1, 1] = 1.0
    rigid[:, 2] = np.where(dd == 0, -xy[dn, 1], xy[dn, 0])
    lu = _factorize(Kr[keep_d][:, keep_d].tocsc(), rigid, dn)
    del Kr

    def solve(f: np.ndarray, eps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        ur = np.zeros(len(col))
        ur[keep_d] = lu.solve((T.T @ f)[keep_d])
        u = (T @ ur).reshape(n, 2)
        strain = np.einsum("mjk,mk->mj", B, u[tri].reshape(len(tri), 6))
        if eps is not None:
            strain = strain - eps
        return u, np.einsum("mij,mj->mi", D, strain)

    u, stress = solve(F)
    if not eigen:
        return xy_mm, tri, region, u, stress
    e = np.array([float(eigen.get(r, 0.0)) for r in region])
    eps = np.stack([e, e, np.zeros_like(e)], axis=1)  # isotropic in-plane eigenstrain
    f0 = np.einsum("mji,mjk,mk->mi", B, D, eps) * area[:, None]  # B^T·D·ε*·A
    F0 = np.zeros(2 * n)
    np.add.at(F0, dofs, f0)
    u0, stress0 = solve(F0, eps)
    return xy_mm, tri, region, u, stress, u0, stress0


def run_mechanics(mm: MechModel, session, workdir: str) -> MechResult:
    """Mesh the sector with FEMM and solve the centrifugal problem."""
    nodes, tri = mesh_with_femm(mm, session, workdir)
    return solve_mech_model(mm, nodes, tri, classify(mm, nodes, tri))


def _shared_nodes(tri: np.ndarray, region: np.ndarray, a: str) -> np.ndarray:
    """Nodes that elements of region ``a`` share with the other solid elements."""
    other = (region != a) & (region != "")
    return np.intersect1d(np.unique(tri[region == a]), np.unique(tri[other]))


def solve_mech_model(mm, nodes: np.ndarray, tri: np.ndarray, region: np.ndarray) -> MechResult:
    """The centrifugal problem of a meshed and classified rotor sector (``region`` per triangle, "" = air): the
    shaft–hub joint and the sleeve of ``mm`` (MechModel) applied, solved, wrapped in a MechResult."""
    joint = getattr(mm, "shaft_joint", "bonded")
    materials = dict(mm.materials)
    notes: list[str] = []
    r_shaft = 0.0
    if (region == "shaft").any():
        ring = _shared_nodes(tri, region, "shaft")
        r_shaft = float(np.median(np.hypot(*nodes[ring].T))) if len(ring) else 0.0
    if joint in ("none", "free") and (region == "shaft").any():
        # the lamination must hold together without the shaft: floating parts are found with the bore empty
        reg_b, warnings = bond_floating_parts(nodes, tri, np.where(region == "shaft", "", region).astype(object),
                                              mm.r_out, mm.r_gap if mm.outer else None)
        if joint == "free":
            reg_b[region == "shaft"] = "shaft"
        region = reg_b
    else:
        region, warnings = bond_floating_parts(nodes, tri, region, mm.r_out, mm.r_gap if mm.outer else None)
    warnings.append(STRESS_NOTE)
    shaft_el = np.flatnonzero(region == "shaft")
    r_bore = float(np.hypot(*nodes[np.unique(tri[shaft_el])].T).min()) if len(shaft_el) else 0.0
    r_bore = r_bore if r_bore > 1e-6 else 0.0  # inner radius of a hollow shaft (its bore is air in the mesh)
    body = (f"a free ring of its own (hollow shaft, bore r = {r_bore:.4g} mm with a free surface)" if r_bore
            else "a free solid disc of its own")
    if joint == "none" and r_shaft:
        notes.append("Shaft: non-magnetic ('Air') with a free bore – no shaft in the mechanical model; the lamination "
                     "is solved with a free bore (the shaft holds nothing).")
    elif joint == "free":
        notes.append("Shaft–hub joint: free bore – the shaft touches the lamination without any connection (clearance "
                     "or slip fit, or a press fit that has opened). Exact for a joint without interference; a press "
                     "fit adds its pressure to the bore stress – choose 'Press fit' to include it. The shaft is "
                     f"solved as {body}.")
    elif joint == "press":
        notes.append("Shaft–hub joint: press fit with the interference δ as a pre-stress, joint bonded (sticking). "
                     "Valid while the contact pressure is positive everywhere: above the local lift-off speed the "
                     "joint opens and the bonded model would carry tension – the results beyond it are not valid."
                     + (f" Hollow shaft (bore r = {r_bore:.4g} mm, free inner surface): the joint pressure and its "
                        "lift-off follow the ring." if r_bore else ""))
    elif joint == "bonded" and r_shaft:
        notes.append("Shaft–hub joint: bonded – shaft and lamination as one piece (the joint carries tension). "
                     "Only valid for a one-piece rotor or a joint that holds tension; otherwise the bore stress is "
                     "underestimated (a free bore is the conservative choice).")
    r_in = getattr(mm, "r_sleeve_in", 0.0)
    delta = getattr(mm, "interference", 0.0)
    surface = False
    if r_in and (region == "sleeve").any() and (region == "magnet").any():
        # surface magnets under the sleeve: the sleeve presses them radially – their real stiffness (a compliant layer
        # would absorb the interference and understate the sleeve's pre-stress); the adhesive is not credited with
        # tension: the sleeve's strength check includes the retention of the magnets (see sleeve_figures)
        surface = bool(len(np.intersect1d(np.unique(tri[region == "magnet"]), np.unique(tri[region == "sleeve"]))))
        if surface and materials["magnet"].E < MAGNET_E:
            materials["magnet"] = MechMaterial(MAGNET_E, materials["magnet"].nu, materials["magnet"].rho)
            notes.append("Surface magnets under the sleeve: modelled with their real stiffness (160 GPa) – they are "
                         "pressed between sleeve and lamination ('Mass only' would understate the sleeve's pre-stress).")
    eigen = {}
    if r_in and delta:
        eigen["sleeve"] = -delta / r_in  # shrink of the sleeve by the interference
    d_shaft = getattr(mm, "shaft_interference", 0.0)
    if joint == "press" and d_shaft and r_shaft:
        eigen["shaft"] = d_shaft / r_shaft  # expansion of the shaft by the interference
    out = solve_centrifugal(nodes, tri, region, materials, mm.sector_deg, eigen=eigen or None,
                            detach="shaft" if joint == "free" else None)
    xy, tri2, reg, u, stress = out[:5]
    u0, stress0 = out[5:] if eigen else (None, None)
    if r_in:
        notes.append("Sleeve: bonded to the rotor (linear model) – exact while every joint under it is pressed. The "
                     "sleeve's strength check takes the larger of this model and the retention of the magnets by "
                     "the sleeve alone (adhesive without tension) where magnets sit under it. Composites are "
                     "taken as isotropic with their hoop modulus.")
    if r_in and delta or joint == "press" and d_shaft:
        notes.append("Interference fits at assembly temperature: thermal expansion is not modelled – enter δ at the "
                     "operating temperature (a hot steel hub grows more than a CFRP sleeve, less than an aluminium "
                     "one).")
    e1, e2 = xy[tri2[:, 1]] - xy[tri2[:, 0]], xy[tri2[:, 2]] - xy[tri2[:, 0]]
    area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2 * 1e-6  # [m²]
    masses = {k: float(area[reg == k].sum() * materials[k].rho) * mm.repeats for k in REGIONS if (reg == k).any()}
    return MechResult(nodes=xy, tri=tri2, region=reg, u=u, stress=stress, sector_deg=mm.sector_deg,
                      repeats=mm.repeats, yield_strength=mm.yield_strength, r_out=mm.r_out, air_gap=mm.air_gap,
                      pole_pairs=int(mm.geom["Zp"]), h=mm.h, materials=materials, mass_kg_per_m=sum(masses.values()),
                      warnings=warnings, outer=mm.outer, r_gap=mm.r_gap, label=mm.label, u0=u0, stress0=stress0,
                      r_sleeve_in=r_in, interference=delta, sleeve=getattr(mm, "sleeve", None), shaft_joint=joint,
                      shaft_interference=d_shaft if joint == "press" else 0.0, r_shaft=r_shaft,
                      shaft_strength=getattr(mm, "shaft_strength", 300e6), surface_magnets=surface, notes=notes,
                      mass_by_region=masses)
