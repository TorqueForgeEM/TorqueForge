"""Layered geometry of an axial-flux machine: discs along the axis z, each cut into axial *layers* whose cross-section
(the x-y plane, polar r, θ) is a set of 2D faces.

One description serves every model:

* **3D** (:mod:`.fem3d`): all layers share one 2D mesh (the overlay of their faces), extruded in z – prisms;
* **2.5D** (:mod:`.slices`): every layer cut by a circle of radius r and unrolled (x = r·θ, y = z) – planar FEMM
  models at several radii;
* views (:mod:`.views`) and the 3D viewer.

Construction (all exact in polar terms, so that arcs and corners of different layers coincide):

* the smallest symmetric sector of the machine (``torqueforge.femm.model.model_symmetry``), starting at the centre of
  slot 0; full machine for ``full=True``;
* slot ``j`` centred at θ_j = j·360°/Q with parallel walls (width ``b_s``); tooth ``j`` between slots ``j`` and
  ``j + 1``; tooth shoes leave the opening ``b_s0``;
* tooth coil ``j``: a ring around tooth ``j`` of width ``w_c = (b_s − clearance)/2`` (coil sides in the slots, end
  turns beyond R_i and R_o), height ``h_s``; its positive current circulates counter-clockwise seen from +z, i.e. it
  drives flux along +z through the tooth;
* pole ``k`` of the rotor centred at θ_rotor + (k + ½)·τ_p; its magnets point along ``d_layer · (−1)^k · e_z``.

Magnet directions along the stack (``d_layer``): the first magnet layer points along +z; an iron core of a rotor or a
stator yoke between two magnet layers reverses the direction (the flux closes in that iron, "NN"), a yokeless stator or
a coreless rotor keeps it (the flux passes through, "NS"). Every coil current is multiplied by the direction of the
magnets across its air gap, so all coils of a phase add up and pole 0 is the d-axis seen by all stators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from torqueforge.femm.model import Symmetry, model_symmetry
from torqueforge.winding import PHASE_NAMES, WindingLayout, generate_winding

from .params import coil_width

ARC_STEP_DEG = 0.5  # discretisation of the arcs of the 2D faces (the CAD/mesh rebuilds true arcs)

# kinds of faces (material classes)
AIR, RIRON, SIRON, MAGNET, COIL, TOOTH = "air", "riron", "siron", "magnet", "coil", "tooth"
# kinds of layers
END, RYOKE, RCORE, MAG, GAP, SHOE, COILS, SYOKE = "end", "rotor_yoke", "rotor_core", "magnet", "gap", "shoe", "coil", \
    "stator_yoke"


@dataclass
class Face:
    poly: Polygon
    kind: str  # AIR | RIRON | SIRON | MAGNET | COIL | TOOTH
    mag: int = 0  # magnets: +1 / -1 along z
    coil: int = -1  # COIL / TOOTH: tooth index j (in the sector) of the coil
    tag: str = ""
    full: Polygon | None = None  # a face that may be cut at a sector side: its whole outline (2.5D: the whole coil
    # side of a coil; 3D view: whole coils, teeth and magnets)


@dataclass
class Layer:
    kind: str
    z0: float
    z1: float
    element: int  # index of the disc (stack element)
    faces: list[Face] = field(default_factory=list)
    background: str = AIR
    mag_dir: int = 0  # magnet layers: direction of pole 0 (+1 / -1 along z)
    gap_rotor: int = 0  # air gaps: +1 rotor below the gap, -1 rotor above
    sigma: int = 0  # coil layers: direction of the magnets across the gap of this face
    gaps: tuple[int, ...] = ()  # coil layers: layer indices of the gap(s) the coils face

    @property
    def thickness(self) -> float:
        return self.z1 - self.z0


@dataclass
class Element:
    kind: str  # "rotor" | "stator"
    layers: list[int]  # layer indices, bottom to top
    label: str = ""

    def z_range(self, layers: list[Layer]) -> tuple[float, float]:
        return layers[self.layers[0]].z0, layers[self.layers[-1]].z1


@dataclass
class Coil:
    layer: int  # coil layer
    tooth: int  # tooth index j in the sector
    phase: int  # 0, 1, 2
    sign: int  # winding sign × magnet direction across its gap (+1: current of the phase drives +z flux at pole 0)

    @property
    def label(self) -> str:
        return f"{PHASE_NAMES[self.phase]}{'+' if self.sign > 0 else '-'}"


@dataclass
class AfmModel:
    params: dict
    layers: list[Layer]
    elements: list[Element]
    coils: list[Coil]
    symmetry: Symmetry
    winding: WindingLayout
    rotor_angle: float  # [deg mech.]
    r_min: float  # radial extent of the model domain [mm]
    r_max: float
    phase_axes_el: tuple[float, float, float]  # electrical angle of the positive flux axis of each phase [deg]
    currents: tuple[float, float, float] = (0.0, 0.0, 0.0)  # phase currents at this rotor position [A]

    # ---- dimensions
    @property
    def p(self) -> int:
        return int(self.params["Zp"])

    @property
    def Q(self) -> int:
        return int(self.params["N_slot"])

    @property
    def sector_deg(self) -> float:
        return self.symmetry.angle_deg

    @property
    def full(self) -> bool:
        return self.symmetry.kind == "full"

    @property
    def antiperiodic(self) -> bool:
        return self.symmetry.kind == "antiperiodic"

    @property
    def repeats(self) -> int:
        return self.symmetry.repeats

    @property
    def z_range(self) -> tuple[float, float]:
        return self.layers[0].z0, self.layers[-1].z1

    @property
    def coil_width(self) -> float:
        return coil_width(self.params)

    @property
    def coil_height(self) -> float:
        return float(self.params["h_s"])

    @property
    def d_axis_el(self) -> float:
        """Electrical angle of the d-axis (centre of pole 0) [deg]."""
        tau = 180.0 / self.p
        return self.p * (self.rotor_angle + tau / 2)

    def gap_layers(self) -> list[int]:
        return [i for i, la in enumerate(self.layers) if la.kind == GAP]

    def coil_layers(self) -> list[int]:
        return [i for i, la in enumerate(self.layers) if la.kind == COILS]

    @property
    def coils_per_phase(self) -> int:
        """Coils of one phase in the whole machine (all stator faces)."""
        return len(self.coil_layers()) * self.Q // 3

    def tooth_offset(self, r: float) -> float:
        """Angle [deg] by which the skewed teeth at radius ``r`` are turned against the mean radius (0: no skew)."""
        from .shapes import skew_offset, tooth_options

        o = tooth_options(self.params)
        if not o["skew"]:
            return 0.0
        return float(skew_offset(r, float(self.params["R_i"]), float(self.params["R_o"]), o["skew"], o["shape"]))

    @property
    def series_turns(self) -> float:
        return self.coils_per_phase * int(self.params["turns"]) / int(self.params["parallel_paths"])

    def coil_current(self, c: Coil, currents=None) -> float:
        """Ampere-turns of a coil [A] (counter-clockwise positive)."""
        i = (currents if currents is not None else self.currents)[c.phase]
        return c.sign * int(self.params["turns"]) * i / int(self.params["parallel_paths"])

    def dq(self, abc) -> tuple[float, float]:
        """d and q components (amplitude invariant) of phase quantities at this rotor position."""
        v = 2 / 3 * sum(x * np.exp(1j * math.radians(a)) for x, a in zip(abc, self.phase_axes_el, strict=True))
        v *= np.exp(-1j * math.radians(self.d_axis_el))
        return float(v.real), float(v.imag)

    def summary(self) -> dict:
        p = self.params
        r_in, r_out = self.envelope
        return {"topology": p["topology"], "symmetry": self.symmetry.description, "layers": len(self.layers),
                "coils_in_sector": len(self.coils), "coils_per_phase": self.coils_per_phase,
                "series_turns": self.series_turns, "stack_length_mm": self.stack_length,
                "outer_diameter_mm": 2 * r_out, "inner_diameter_mm": 2 * r_in,
                "model_length_mm": self.z_range[1] - self.z_range[0]}

    @property
    def envelope(self) -> tuple[float, float]:
        """Smallest and largest radius of the machine parts [mm]: the coil end turns, magnets and irons (the active
        part R_i … R_o plus the end turns and a magnet overhang) – the space the machine needs without housing."""
        radii = [math.hypot(x, y) for la in self.layers for f in la.faces if f.kind != AIR
                 for ring in (f.poly.exterior, *f.poly.interiors) for x, y in ring.coords]
        return (min(radii), max(radii)) if radii else (float(self.params["R_i"]), float(self.params["R_o"]))

    @property
    def stack_length(self) -> float:
        """Axial length of all discs (without the end air)."""
        e0, e1 = self.elements[0], self.elements[-1]
        return e1.z_range(self.layers)[1] - e0.z_range(self.layers)[0]


# ---------------------------------------------------------------------------------------------------- 2D shapes
def _arc(r: float, a0: float, a1: float) -> list[tuple[float, float]]:
    # at least 3 points: two points become a chord in the CAD model (occ.EdgeCache), 1e-4 mm beside the true arc of
    # the neighbouring layers for a 0.2° sliver of a magnet at the sector side – the 3D mesh degenerated there
    n = max(2, math.ceil(abs(a1 - a0) / ARC_STEP_DEG - 1e-9))
    return [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n + 1)]


def annular_sector(r0: float, r1: float, a0: float, a1: float) -> Polygon:
    """Ring sector between the radii r0 < r1 and the angles a0 < a1 [deg]; a full ring for a1 − a0 ≥ 360°."""
    if a1 - a0 >= 360.0 - 1e-9:
        outer = _arc(r1, 0.0, 360.0)[:-1]
        inner = _arc(r0, 0.0, 360.0)[:-1]
        return Polygon(outer, [inner[::-1]])
    return Polygon(_arc(r1, a0, a1) + _arc(r0, a1, a0))


def _line_angle(alpha: float, d: float, r: float) -> float:
    """Angle [deg] at radius r of the line parallel to the radial line at ``alpha``, offset by ``d`` towards +θ."""
    return alpha + math.degrees(math.asin(max(-1.0, min(1.0, d / r))))


def band(alpha_a: float, d_a: float, alpha_b: float, d_b: float, r0: float, r1: float) -> Polygon:
    """Region between the line offset +d_a from the radial line at ``alpha_a`` and the line offset −d_b from the
    radial line at ``alpha_b`` (alpha_a < alpha_b), between the radii r0 and r1 (ends are arcs)."""
    a0, a1 = _line_angle(alpha_a, d_a, r0), _line_angle(alpha_b, -d_b, r0)
    b0, b1 = _line_angle(alpha_a, d_a, r1), _line_angle(alpha_b, -d_b, r1)
    return Polygon(_arc(r0, a0, a1) + _arc(r1, b1, b0))


CORNER_ARC_POINTS = 12  # points of a rounded coil corner (a quarter circle about the tooth corner)


def _round_corner(centre, p_from, p_to) -> list[tuple[float, float]]:
    """Points of the arc about ``centre`` from ``p_from`` to ``p_to`` (the shorter way; both ends excluded)."""
    cx, cy = centre
    r = math.hypot(p_from[0] - cx, p_from[1] - cy)
    a0 = math.atan2(p_from[1] - cy, p_from[0] - cx)
    a1 = math.atan2(p_to[1] - cy, p_to[0] - cx)
    sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    return [(cx + r * math.cos(a0 + sweep * k / CORNER_ARC_POINTS), cy + r * math.sin(a0 + sweep * k / CORNER_ARC_POINTS))
            for k in range(1, CORNER_ARC_POINTS)]


def coil_outline(alpha_a: float, alpha_b: float, half_slot: float, w: float, r_i: float, r_o: float) -> Polygon:
    """Outer outline of a tooth coil wound around the tooth between the slot centre lines ``alpha_a`` < ``alpha_b``:
    the coil sides of width ``w`` along the tooth sides (offset ``half_slot`` from the slot centre lines), the end
    turns of the same width beyond R_i and R_o, and round outer corners (radius ``w`` about the tooth corners) – the
    cross-section of the coil is the same all the way round, as in a wound coil."""

    def corner(alpha, d, r):  # a tooth corner and the unit normal of its tooth side pointing into the slot
        ang = math.radians(_line_angle(alpha, d, r))
        e_perp = (-math.sin(math.radians(alpha)), math.cos(math.radians(alpha)))
        sgn = -1.0 if d > 0 else 1.0
        return (r * math.cos(ang), r * math.sin(ang)), (sgn * e_perp[0], sgn * e_perp[1])

    def at(t, n, k):
        return (t[0] + k * n[0], t[1] + k * n[1])

    def scaled(t, r_new):
        r = math.hypot(*t)
        return (t[0] * r_new / r, t[1] * r_new / r)

    ta0, na = corner(alpha_a, half_slot, r_i)
    ta1, _ = corner(alpha_a, half_slot, r_o)
    tb0, nb = corner(alpha_b, -half_slot, r_i)
    tb1, _ = corner(alpha_b, -half_slot, r_o)
    qa0, qb0 = scaled(ta0, r_i - w), scaled(tb0, r_i - w)
    qa1, qb1 = scaled(ta1, r_o + w), scaled(tb1, r_o + w)
    pa0, pa1 = at(ta0, na, w), at(ta1, na, w)
    pb0, pb1 = at(tb0, nb, w), at(tb1, nb, w)

    mid = 0.5 * (alpha_a + alpha_b)

    def angle(q):  # [deg], continuous about the tooth centre (a coil may straddle ±180° in a full machine)
        a = math.degrees(math.atan2(q[1], q[0]))
        return a + 360.0 * round((mid - a) / 360.0)

    pts = _arc(r_i - w, angle(qa0), angle(qb0))  # inner end turn
    pts += _round_corner(tb0, qb0, pb0) + [pb0, pb1] + _round_corner(tb1, pb1, qb1)
    pts += _arc(r_o + w, angle(qb1), angle(qa1))  # outer end turn
    pts += _round_corner(ta1, qa1, pa1) + [pa1, pa0] + _round_corner(ta0, pa0, qa0)
    return Polygon(pts)


def magnet_faces(p: dict, rotor_angle: float, a_lo: float, a_hi: float, mag_dir: int) -> list[Face]:
    """Magnets of one magnet layer inside the angles [a_lo, a_hi] (pieces cut at the sector sides)."""
    from . import shapes

    zp = int(p["Zp"])
    tau = 180.0 / zp
    hw = float(p["alpha_m"]) * tau / 2
    full = a_hi - a_lo >= 360.0 - 1e-9
    r_i, r_o = shapes.rotor_radii(p)
    if shapes.rotor_generic(p):
        return _shaped_magnet_faces(p, rotor_angle, a_lo, a_hi, mag_dir, full)
    out = []
    for k in range(2 * zp):
        c = rotor_angle + (k + 0.5) * tau
        sign = mag_dir * (1 if k % 2 == 0 else -1)
        if full:
            out.append(Face(annular_sector(r_i, r_o, c - hw, c + hw), MAGNET, sign, tag=f"m{k}"))
            continue
        for shift in (-720.0, -360.0, 0.0, 360.0, 720.0):
            a0, a1 = max(c - hw + shift, a_lo), min(c + hw + shift, a_hi)
            if a1 - a0 > 1e-6:
                whole = annular_sector(r_i, r_o, c - hw + shift, c + hw + shift)
                out.append(Face(annular_sector(r_i, r_o, a0, a1), MAGNET, sign, tag=f"m{k}", full=whole))
    return out


def _shaped_magnet_faces(p: dict, rotor_angle: float, a_lo: float, a_hi: float, mag_dir: int,
                         full: bool) -> list[Face]:
    """Magnets with a shifted focal point or skewed (:mod:`.shapes`), cut at the sector sides."""
    from . import shapes

    zp = int(p["Zp"])
    tau = 180.0 / zp
    skew = abs(shapes.magnet_options(p)["skew"])
    r_i, r_o = shapes.rotor_radii(p)
    out = []
    for k in range(2 * zp):
        sign = mag_dir * (1 if k % 2 == 0 else -1)
        for shift in ((0.0,) if full else (-720.0, -360.0, 0.0, 360.0, 720.0)):
            c = rotor_angle + (k + 0.5) * tau + shift
            if not full and (c + tau + skew < a_lo or c - tau - skew > a_hi):
                continue
            poly = shapes.magnet_outline(p, c)
            pieces = [poly] if full else shapes.clip_to_sector(_turned(poly, -a_lo), a_hi - a_lo, (r_i, r_o))
            for pc in pieces:
                out.append(Face(_turned(pc, a_lo) if not full else pc, MAGNET, sign, tag=f"m{k}", full=poly))
    return out


def _turned(poly: Polygon, deg: float) -> Polygon:
    if not deg:
        return poly
    from shapely import affinity

    return affinity.rotate(poly, deg, origin=(0.0, 0.0))


def tooth_faces(p: dict, n_teeth: int, kind: str, a_hi: float | None = None) -> list[Face]:
    """Teeth of the sector: ``kind`` "shoe" (opening b_s0) or "body" (slot width b_s), and the coil rings."""
    from . import shapes

    q = int(p["N_slot"])
    pitch = 360.0 / q
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    if shapes.stator_generic(p):
        return _shaped_tooth_faces(p, n_teeth, kind, n_teeth * pitch if a_hi is None else a_hi)
    out = []
    for j in range(n_teeth):
        a, b = j * pitch, (j + 1) * pitch
        if kind == "shoe":
            out.append(Face(band(a, float(p["b_s0"]) / 2, b, float(p["b_s0"]) / 2, r_i, r_o), SIRON, tag=f"s{j}"))
            continue
        body = band(a, float(p["b_s"]) / 2, b, float(p["b_s"]) / 2, r_i, r_o)
        w = coil_width(p)
        outer = coil_outline(a, b, float(p["b_s"]) / 2, w, r_i, r_o)
        ring = Polygon(outer.exterior.coords, [body.exterior.coords])
        out.append(Face(body, TOOTH, coil=j, tag=f"t{j}"))
        out.append(Face(ring, COIL, coil=j, tag=f"c{j}"))
    return out


def _shaped_tooth_faces(p: dict, n_teeth: int, kind: str, a_hi: float) -> list[Face]:
    """Skewed / rounded teeth (:mod:`.shapes`): the teeth around the sector, cut
    at its sides (a tooth −1 is the tooth Q − 1 of the machine). Coil rings only on the wound teeth."""
    from . import shapes

    q = int(p["N_slot"])
    pitch = 360.0 / q
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    o = shapes.tooth_options(p)
    full = a_hi >= 360.0 - 1e-9
    width = float(p["b_s0"] if kind == "shoe" else p["b_s"])
    w = coil_width(p)
    coils = shapes.tooth_coils(p)
    extra = 0 if full else math.ceil(abs(o["skew"]) / pitch) + 2
    js = list(range(-extra, n_teeth + extra))
    ang = shapes.slot_angles(p, len(js) + 1, start=js[0])
    radii = (r_i, r_o, r_i - w, r_o + w)

    def pieces(poly):
        return [poly] if full else shapes.clip_to_sector(poly, a_hi, radii)

    out = []
    for idx, j in enumerate(js):
        wound = kind != "shoe" and coils[j % q] is not None
        tooth, outer = shapes.tooth_shape(p, ang[idx], ang[idx + 1], width, o["fillet"], r_i, r_o,
                                          coil=w if wound else None)
        if kind == "shoe":
            out += [Face(pc, SIRON, tag=f"s{j}", full=tooth) for pc in pieces(tooth)]
            continue
        out += [Face(pc, TOOTH, coil=j, tag=f"t{j}", full=tooth) for pc in pieces(tooth)]
        if wound:
            ring = shapes.coil_ring(tooth, outer)
            out += [Face(pc, COIL, coil=j, tag=f"c{j}", full=ring) for pc in pieces(ring)]
    return out


# ---------------------------------------------------------------------------------------------------- the stack
def _elements(p: dict) -> list[tuple[str, list[str], str]]:
    """Discs bottom to top: (kind, layer kinds bottom to top, label)."""
    top = p["topology"]
    shoes = [SHOE] if float(p.get("h_s0", 0.0)) > 0 else []
    end_lo = ("rotor", [RYOKE, MAG], "Rotor")
    end_hi = ("rotor", [MAG, RYOKE], "Rotor")
    inner_rotor = ("rotor", [MAG, RCORE, MAG] if p.get("rotor_core") == "iron" else ["through"], "Rotor")
    face_lo = ("stator", [*shoes, COILS, SYOKE], "Stator")  # slots facing down
    face_hi = ("stator", [SYOKE, COILS, *shoes], "Stator")  # slots facing up
    yokeless = p.get("stator_yoke", "yokeless") == "yokeless"
    both = ("stator", [*shoes, COILS, *shoes] if yokeless else [*shoes, COILS, SYOKE, COILS, *shoes[::-1]], "Stator")
    if top == "sssr":
        return [end_lo, face_lo]
    if top == "double_rotor":
        return [end_lo, both, end_hi]
    if top == "double_stator":
        return [face_hi, inner_rotor, face_lo]
    if top == "multistack":
        n = int(p["n_stators"])
        if p.get("stack_ends", "rotors") == "stators":  # stator | rotor | stator (both faces) | … | rotor | stator
            out = [face_hi]
            for k in range(n - 1):
                out.append(inner_rotor)
                out.append(face_lo if k == n - 2 else both)
            return out
        out = [end_lo]
        for k in range(n):
            out.append(both)
            out.append(end_hi if k == n - 1 else inner_rotor)
        return out
    raise ValueError(f"Unknown topology '{top}'.")


def _thickness(p: dict, kind: str) -> float:
    return float({RYOKE: p["h_ry"], RCORE: p.get("h_rc", 6.0), MAG: p["h_m"], "through": p.get("h_mt", 8.0),
                  SHOE: p.get("h_s0", 0.0), COILS: p["h_s"], SYOKE: p["h_sy"], GAP: p["g"]}[kind])


def build_afm(p: dict, *, rotor_angle: float | None = None, full: bool = False, end_space: float | None = None,
              currents: tuple[float, float, float] | None = None) -> AfmModel:
    """The layered model of the machine ``p`` (see :mod:`.params`) at the rotor position ``rotor_angle`` [deg mech.]
    (default ``p["rotor_angle"]``). ``currents``: phase currents [A]; default from Î, γ and the rotor position."""
    from .params import check

    errors = check(p)
    if errors:
        raise ValueError(" ".join(errors))
    zp, q = int(p["Zp"]), int(p["N_slot"])
    rotor_angle = float(p.get("rotor_angle", 0.0) if rotor_angle is None else rotor_angle)
    sym = afm_symmetry(p, full)
    a_hi = sym.angle_deg
    n_teeth = q if sym.kind == "full" else sym.n_slots
    w = coil_width(p)
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    from .shapes import rotor_radii, tooth_coils

    rr_i, rr_o = rotor_radii(p)
    margin = float(p.get("end_space", 12.0) if end_space is None else end_space)
    inner, outer = min(r_i - w, rr_i), max(r_o + w, rr_o)
    r_min = max(inner - margin, 0.5 * inner)
    r_max = outer + margin

    disc = annular_sector(r_i, r_o, 0.0, a_hi)
    rotor_disc = disc if (rr_i, rr_o) == (r_i, r_o) else annular_sector(rr_i, rr_o, 0.0, a_hi)
    layers: list[Layer] = [Layer(END, -margin, 0.0, -1)]
    elements: list[Element] = []
    z = 0.0
    d_last, flip = None, False  # magnet direction walk (see the module docstring)
    specs = _elements(p)
    for e, (kind, lkinds, label) in enumerate(specs):
        if e > 0:  # air gap below every disc but the first
            layers.append(Layer(GAP, z, z + float(p["g"]), -1))
            z += float(p["g"])
        idx = []
        for lk in lkinds:
            h = _thickness(p, lk)
            la = Layer(MAG if lk == "through" else lk, z, z + h, e)
            if lk in (MAG, "through"):
                d = 1 if d_last is None else (-d_last if flip else d_last)
                d_last, flip = d, False
                la.mag_dir = d
                la.faces = magnet_faces(p, rotor_angle, 0.0, a_hi, d)
            elif lk in (RYOKE, RCORE):
                la.faces = [Face(rotor_disc, RIRON)]
                if lk == RCORE:
                    flip = True
            elif lk == SYOKE:
                la.faces = [Face(disc, SIRON)]
                flip = True
            elif lk == SHOE:
                la.faces = tooth_faces(p, n_teeth, "shoe", a_hi)
            elif lk == COILS:
                la.faces = tooth_faces(p, n_teeth, "body", a_hi)
            layers.append(la)
            idx.append(len(layers) - 1)
            z += h
        if kind == "stator" and p.get("stator_yoke", "yokeless") == "yokeless" and SYOKE not in lkinds:
            pass  # yokeless: the flux passes, no flip
        elements.append(Element(kind, idx, f"{label} {sum(1 for x in elements if x.kind == kind) + 1}"))
    layers.append(Layer(END, z, z + margin, -1))

    # centre the stack at z = 0
    zc = z / 2
    for la in layers:
        la.z0 -= zc
        la.z1 -= zc

    # air gaps: which side the rotor is on; coil layers: their gap(s) and the magnet direction across it
    for i, la in enumerate(layers):
        if la.kind != GAP:
            continue
        below = next(x for x in elements if i - 1 in x.layers)
        la.gap_rotor = 1 if below.kind == "rotor" else -1
    for i, la in enumerate(layers):
        if la.kind != COILS:
            continue
        el = elements[la.element]
        lo, hi = el.layers[0] - 1, el.layers[-1] + 1
        # the face of this coil layer: towards the nearer end of its stator (one-sided / yokeless: the gaps it touches)
        gaps = []
        k = el.layers.index(i)
        if all(layers[j].kind != SYOKE for j in el.layers[:k]) and layers[lo].kind == GAP:
            gaps.append(lo)
        if all(layers[j].kind != SYOKE for j in el.layers[k + 1:]) and hi < len(layers) and layers[hi].kind == GAP:
            gaps.append(hi)
        la.gaps = tuple(gaps)
        g = gaps[0]
        rotor_mag = g - 1 if layers[g].gap_rotor > 0 else g + 1
        la.sigma = layers[rotor_mag].mag_dir

    winding = generate_winding(q, 2 * zp, 1)
    pattern = tooth_coils(p)  # (phase, sign) per tooth of the machine, None: unwound
    coils = []
    for i in (j for j, la in enumerate(layers) if la.kind == COILS):
        teeth = sorted({f.coil for f in layers[i].faces if f.kind == COIL})  # (with the pieces of cut coils)
        for j in teeth:
            c = pattern[j % q]
            if c is not None:
                coils.append(Coil(i, j, c[0], c[1] * layers[i].sigma))
    axes = phase_axes(pattern, zp)
    m = AfmModel(dict(p), layers, elements, coils, sym, winding, rotor_angle, r_min, r_max, axes)
    m.currents = tuple(currents) if currents is not None else operating_currents(m)
    return m


def afm_symmetry(p: dict, full: bool = False) -> Symmetry:
    """The modelled sector: the smallest sector of slots and poles (TorqueForge)."""
    q, zp = int(p["N_slot"]), int(p["Zp"])
    return model_symmetry(q, 2 * zp, full=full, antiperiodic=True)


def phase_axes(winding, zp: int) -> tuple[float, float, float]:
    """Electrical angle [deg] of the positive flux axis of each phase: sum of the coil axes (tooth centres) with the
    coil signs. ``winding``: a TorqueForge :class:`WindingLayout` (a coil on every tooth) or the (phase, sign) per
    tooth of :func:`.shapes.tooth_coils` (None: unwound)."""
    if isinstance(winding, WindingLayout):
        pattern = [(c.phase, c.sign) for c in winding.top[:winding.slots]]
    else:
        pattern = list(winding)
    q = len(pattern)
    s = [0j, 0j, 0j]
    for j, c in enumerate(pattern):
        if c is not None:
            s[c[0]] += c[1] * np.exp(1j * math.radians(zp * (j + 0.5) * 360.0 / q))
    return tuple(math.degrees(np.angle(v)) % 360.0 for v in s)


def operating_currents(m: AfmModel, current: float | None = None, gamma: float | None = None) -> tuple:
    """Phase currents [A] at the rotor position of ``m``: current vector at γ from the q-axis
    (i_d = −Î sin γ, i_q = Î cos γ)."""
    i_hat = float(m.params.get("current", 0.0) if current is None else current)
    g = float(m.params.get("gamma", 0.0) if gamma is None else gamma)
    ang = m.d_axis_el + 90.0 + g
    return tuple(i_hat * math.cos(math.radians(ang - a)) for a in m.phase_axes_el)


def masses(p: dict) -> dict[str, float]:
    """Active masses of the whole machine [kg] from the exact face areas and layer heights of the model: stator iron
    (yokes, teeth, shoes: stacking factor × density of the lamination), rotor iron (back irons, cores), magnets
    (density of the grade) and the coils (conductor density × fill factor; the coil rings with their end turns).
    Shaft, housing, insulation and the end connections between the coils are not included."""
    from torqueforge.femm.copper import CONDUCTOR_DENSITY
    from torqueforge.femm.materials import lamination, magnet_density

    m = build_afm(p)
    copies = 1 if m.full else m.repeats
    lam = {part: lamination(p, part)[2] for part in ("stator", "rotor")}
    conductor = p.get("winding_conductor", "copper")
    rho = {SIRON: lam["stator"].stacking * lam["stator"].density, TOOTH: lam["stator"].stacking * lam["stator"].density,
           RIRON: lam["rotor"].stacking * lam["rotor"].density, MAGNET: magnet_density(p),
           COIL: CONDUCTOR_DENSITY.get(conductor, CONDUCTOR_DENSITY["copper"]) * float(p["fill_factor"])}
    names = {SIRON: "Stator iron", TOOTH: "Stator iron", RIRON: "Rotor iron", MAGNET: "Magnets",
             COIL: f"Coils ({conductor}, with end turns)"}
    out: dict[str, float] = {}
    for la in m.layers:
        for f in la.faces:
            if f.kind in rho:
                kg = rho[f.kind] * f.poly.area * (la.z1 - la.z0) * 1e-9 * copies
                out[names[f.kind]] = out.get(names[f.kind], 0.0) + kg
    return out
