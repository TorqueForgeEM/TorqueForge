"""Geometry of a transverse-flux machine: one phase, one pole pair, as a stack of radial layers.

Coordinates
-----------
``u`` – arc length at the mid-gap radius r_g [mm] (θ = u / r_g), ``z`` – axial [mm], ``r`` – radius [mm]. The modelled
sector is one pole pair (τ the pole pitch at r_g): u ∈ [−τ, τ], centred on the U-core (UI, U; the I-core split in two
halves at the sides) or on the claw of the half at +z (CP; the claw of the half at −z split at the sides); Z-core:
u ∈ [−τ/2, 3τ/2], the leg at −z at u = 0, the leg at +z at u = τ. It repeats periodically (p times around).

Rotors: surface magnets (SM, radially magnetised, on a back iron) or flux concentrating (FC: tangentially magnetised
magnets centred at u = (k + ½)τ + shift between soft-magnetic pole pieces centred at u = kτ + shift, alternating – each
pole piece fed from both sides – on a non-magnetic hub).

The machine is cut into **radial layers** (air inside, stator parts, air gap, magnets, rotor back iron, air outside).
Every layer has a cross-section on the cylinder surface (u, z): a set of faces (:class:`Face` – polygon, material
class, magnet direction). All parts of the cores are radial extrusions of these faces: the U-core legs and back, the
I-core, the claws (trapezoids), side walls, yoke, the hoop coil (a full band), magnets, rotor back iron.

Radial profiles – exact
-----------------------
The faces are drawn in one **reference frame** (:mod:`.morph`). Edges that move with the radius are **tracks**: the
tapered or shoe-shaped pole tips (the inner flank of a U-core leg, z(r)), the chamfered I-core (its axial ends, z(r)),
the chamfered outer corners of the U-core back (z(r)), the sides of a cut-out in a claw-pole side wall (u(r), a
rectangle, trapezoid or polygonal arch in the θ–r plane) and the sides of parallel-sided laminated cores
(``core_shape = "parallel"``: the width in mm constant, u_edge(r) = uc + (u − uc)·r_g/r). The layer boundaries lie on
the kinks of the profiles, so every profile is linear in r within a layer; the mesh moves the points of every radial
level onto the profiles – straight flanks, no staircase.

Placement in u: UI and U – the U-core centred at u = 0, the I-core at u = ±τ; CP – the claw of the half at +z centred
at u = 0, the claw of the half at −z at u = ±τ (TD: the teeth of the discs, as claws). Magnets: centred at u = kτ + shift, shift = θ_el/180°·τ.

Signs: the magnets are oriented so that the no-load flux linkage of the coil is positive and maximal at θ_el = 0 (the
d-axis); a positive coil current flows in +θ (counter-clockwise seen from +z).
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

from .morph import Morph, Track
from .params import (
    ARCH_SEGMENTS,
    ARCH_TOP,
    CLAW_CORES,
    claw_dims,
    claw_like,
    cutout,
    magnet_row_centre,
    pole_pitch,
    radii,
)

AIR, GAP, SIRON, RIRON, MAGNET, COIL = "air", "gap", "siron", "riron", "magnet", "coil"
STATOR, ROTOR = "stator", "rotor"


@dataclass
class Face:
    poly: Polygon  # (u, z) [mm], reference frame
    kind: str  # SIRON | RIRON | MAGNET | COIL
    mag: int = 0  # magnets: +1 magnetised along +e_r, −1 along −e_r; ±2 along ±e_θ (flux-concentrating rotor)
    name: str = ""  # part name (display): "U-core", "I-core", "claw +z", "wall −z", "yoke", "magnet", ...
    uc: float | None = None  # parallel-sided core: its centre in u (its side edges are tracks), None: wedge


@dataclass
class Layer:
    kind: str  # AIR | GAP | STATOR | ROTOR
    r0: float
    r1: float
    faces: list[Face] = field(default_factory=list)

    @property
    def thickness(self) -> float:
        return self.r1 - self.r0


@dataclass
class TfmModel:
    params: dict
    layers: list[Layer]
    tau: float  # pole pitch at r_g [mm]
    r_g: float
    u0: float
    u1: float
    z_max: float  # the domain is |z| ≤ z_max
    theta_el: float
    coil: dict  # r0, r1, z0, z1 [mm] of the hoop coil (E-core: of the coil at +z; ``coils`` lists both)
    half: bool = False  # only z ≥ 0 (axial mirror symmetry)
    info: dict = field(default_factory=dict)
    tracks: list = field(default_factory=list)  # :class:`.morph.Track` – edges moving with the radius
    zones: dict = field(default_factory=dict)  # zones of the level maps (:class:`.morph.Morph`)
    full_faces: list | None = None  # faces per layer of the whole model (a half model: before the cut at z = 0)

    @property
    def pole_pairs(self) -> int:
        return int(self.params["p"])

    @property
    def sector_deg(self) -> float:
        return 360.0 / self.pole_pairs

    @property
    def stator_inner(self) -> bool:
        return self.params["stator_side"] == "inner"

    @property
    def z_min(self) -> float:
        return 0.0 if self.half else -self.z_max

    @property
    def glide(self) -> bool:
        """A half model with the glide symmetry (claw pole) instead of the mirror (UI, U)."""
        return self.half and glide(self.params)

    @property
    def antisymmetric(self) -> bool:
        """A half model of an E-core: the mirror with B_z odd (n × A = 0 on the mid-plane)."""
        return self.half and antisymmetric(self.params)

    def gap_layer(self) -> int:
        return next(i for i, la in enumerate(self.layers) if la.kind == GAP)

    @property
    def r_min(self) -> float:
        return self.layers[0].r0

    @property
    def r_max(self) -> float:
        return self.layers[-1].r1

    @functools.cached_property
    def morph(self) -> Morph:
        """The level maps (:mod:`.morph`) – from the faces of the whole model."""
        faces = self.full_faces if self.full_faces is not None else [la.faces for la in self.layers]
        return Morph(faces, self.tracks, self.zones, (self.u0, self.u1, -self.z_max, self.z_max), self.r_g)

    def physical(self, u, z, r: float, layers) -> tuple[np.ndarray, np.ndarray]:
        """Reference points (u, z) at the radius ``r`` of a level between ``layers`` (indices; a face of layer ``li``
        at its own r0 or r1: ``{li}``)."""
        return self.morph.apply(u, z, r, layers)

    def summary(self) -> str:
        p = self.params
        lines = [(f"TFM {p['core'].upper()} {'IS' if self.stator_inner else 'OS'}: p = {self.pole_pairs}, "
                 f"τ = {self.tau:.3f} mm at r_g = {self.r_g:.2f} mm, θ = {self.theta_el:g}° el."),
                 (f"  domain r {self.r_min:.2f} … {self.r_max:.2f} mm, z {self.z_min:g} … {self.z_max:g} mm"
                 f"{' (half: symmetry)' if self.half else ''}"),
                 (f"  coil r {self.coil['r0']:.2f} … {self.coil['r1']:.2f}, z {self.coil['z0']:.2f} … "
                 f"{self.coil['z1']:.2f} mm")]
        for i, la in enumerate(self.layers):
            kinds = sorted({f.name or f.kind for f in la.faces})
            lines.append(f"  L{i:<2} {la.kind:6} r {la.r0:8.3f} … {la.r1:8.3f}  {', '.join(kinds)}")
        if self.tracks:
            lines.append(f"  {len(self.tracks)} moving edges (radial profiles): "
                         f"{', '.join(sorted({t.name for t in self.tracks if t.name}))}")
        if self.info.get("stepped"):
            lines.append(f"  stepped (too steep for the exact mesh): {', '.join(self.info['stepped'])}")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ helpers
def _rect(u0: float, u1: float, z0: float, z1: float) -> Polygon:
    return box(min(u0, u1), min(z0, z1), max(u0, u1), max(z0, z1))


def _uniq(vals, tol: float = 1e-9) -> list[float]:
    out = []
    for v in sorted(vals):
        if not out or v - out[-1] > tol:
            out.append(float(v))
    return out


def _wrap(poly: Polygon, u0: float, u1: float) -> list[Polygon]:
    """The parts of ``poly`` and its periodic copies (± one sector) inside u0 … u1."""
    out = []
    period = u1 - u0
    clip = box(u0, -1e6, u1, 1e6)
    for k in (-1, 0, 1):
        q = affinity.translate(poly, xoff=k * period).intersection(clip)
        for g in getattr(q, "geoms", [q]):
            if isinstance(g, Polygon) and g.area > 1e-9:
                out.append(shapely.geometry.polygon.orient(g, 1.0))
    return out


def symmetric(p: dict) -> bool:
    """The model has the axial symmetry used for the half model (parameter ``axial_symmetry``): UI and U – a mirror
    (the magnet rows of opposite polarity at the same angle, the coil current the same on both sides: the flux crosses
    the mid-plane at right angles, a natural boundary); CP – a glide (the half at −z is the half at +z mirrored and
    turned by one pole pitch, the magnets reversed by the turn: the mid-plane points (u, 0) and (u + τ, 0) are
    periodic partners, :mod:`.fem3d`); TD as CP."""
    return bool(p.get("axial_symmetry", True)) and p["core"] in ("ui", "u", "cp", "td", "e")  # (Z-core: none)


def antisymmetric(p: dict) -> bool:
    """The half model of an E-core: the two coils carry opposite currents and the outer magnet rows have the same
    polarity – the problem is odd under the mirror (B_z odd): n × A = 0 on the mid-plane."""
    return p["core"] == "e"


def u_range(p: dict) -> tuple[float, float]:
    """The modelled sector u0 … u1 [mm]: one pole pair."""
    tau = pole_pitch(p)
    return (-0.5 * tau, 1.5 * tau) if p["core"] == "z" else (-tau, tau)


def glide(p: dict) -> bool:
    """The half model uses the glide symmetry (claw pole, toothed discs) instead of the mirror."""
    return claw_like(p)


def parallel_cores(p: dict) -> bool:
    """U- and I-cores of constant circumferential width (stacked laminations): the mesh is morphed per radius."""
    return p["core"] in ("ui", "u") and p.get("core_shape", "parallel") == "parallel"


def _profile_r(prof, r_of_d) -> tuple:
    """A depth profile ((d, coordinate), …) as a radius profile ((r, coordinate), …) of increasing r."""
    pts = sorted(((r_of_d(d), v) for d, v in prof), key=lambda t: t[0])
    out = []
    for r, v in pts:
        if out and abs(r - out[-1][0]) < 1e-12:
            continue
        out.append((r, v))
    return tuple(out)


def _neg(prof):
    return [(d, -v) for d, v in prof]


# ------------------------------------------------------------------------------------------------ stator
@dataclass
class _Stator:
    cuts: list  # radial band limits, depth from the air-gap surface into the stator [mm]
    faces: object  # depth -> list[Face] (reference frame)
    tracks: list  # (axis, ref, depth profile, zone, uc, name)
    zones: dict
    stepped: list = field(default_factory=list)  # features too steep for the exact mesh: radial steps
    shear: float = 0.0  # the largest movement / free gap of the exact r–z profiles
    pin_ref: set = field(default_factory=set)  # references of z-tracks held at their gap position beyond the stator


SHEAR_MAX = 1.5  # an edge moving more than this many times the free gap to the next core: stepped (see _Edge)
MAX_STEPS = 8


class _Edge:
    """An r–z profile of a core edge (a pole tip flank, the I-core end, the back chamfer): ``prof`` ((depth, z), …),
    its reference ``ref`` (its position at the air gap). Exact – a track of the level maps – if it moves at most
    :data:`SHEAR_MAX` times the free gap ``room`` to the neighbouring core (beyond, the air between the cores would be
    sheared into slivers or fold: a steep chamfer next to a straight leg); else **stepped**: the sloped part split into
    radial steps (about one per gap width of movement, the edge at the profile's mean in every step – the volume
    kept). Calibrated on 500 random geometries; should a mesh fold all the same (a coarse 2D mesh across a narrow gap),
    :func:`.fem3d.model_and_mesh` falls back to stepped profiles for every position of the run."""

    def __init__(self, prof: list, ref: float, room: float, name: str, exact: bool = True):
        self.prof, self.ref, self.name = prof, ref, name
        zs = [v for _d, v in prof]
        move = max(zs) - min(zs)
        self.move, self.room = move, room
        self.ratio = move / room if room > 0 else math.inf  # movement / free gap to the neighbouring core
        self.exact = True
        self.steps = []
        if not exact or move > SHEAR_MAX * room + 1e-9:
            self.stepped()

    def stepped(self) -> None:
        """Use radial steps instead of the exact flank."""
        self.exact = False
        n = min(MAX_STEPS, max(2, math.ceil(self.move / max(min(self.room, self.move), 1e-9))))
        self.steps = []
        for (d0, v0), (d1, v1) in itertools.pairwise(self.prof):
            k = n if abs(v1 - v0) > 1e-9 else 1
            self.steps += [d0 + (d1 - d0) * j / k for j in range(k)]
        self.steps.append(self.prof[-1][0])

    @property
    def cuts(self) -> list:
        return [d for d, _v in self.prof] + self.steps

    def at(self, d: float) -> float:
        """The edge coordinate of the faces at the depth ``d`` (reference frame)."""
        if self.exact:
            return self.ref
        k = max(0, min(len(self.steps) - 2, int(np.searchsorted(self.steps, d, side="right")) - 1))
        ds = [d for d, _v in self.prof]
        return float(np.interp(0.5 * (self.steps[k] + self.steps[k + 1]), ds, [v for _d, v in self.prof]))

    def tracks(self, zone: str) -> list:
        if not self.exact:
            return []
        return [("z", self.ref, self.prof, zone, None, self.name), ("z", -self.ref, _neg(self.prof), zone, None,
                                                                   self.name)]


def _rotor_z(p: dict) -> list[float]:
    """The axial positions (z ≥ 0) of the edges of the rotor faces (magnet rows, back iron, its split)."""
    L = float(p["L_ph"])
    lm = float(p["l_m"])
    zm = magnet_row_centre(p) if p["core"] in ("ui", "u") else 0.0
    out = [abs(zm - lm / 2), zm + lm / 2, 0.5 * (float(p.get("L_r", 0) or 0) or L)]
    s = float(p.get("rotor_split", 0) or 0) if p["core"] == "ui" else 0.0
    return out + ([s / 2] if s > 0 else [])


def _ucore_stator(p: dict, tau: float, u0: float, u1: float) -> _Stator:
    L = float(p["L_ph"])
    c = float(p["coil_clear"])
    hw, hp, hb = float(p["h_win"]), float(p["h_pole"]), float(p["h_back"])
    hs = hp + hw + hb
    b_leg = float(p["b_leg"])
    b_tip = float(p.get("b_tip", 0) or 0) or b_leg
    h_tip = min(max(float(p.get("h_tip", 0) or 0), 0.0), hp)
    wu = float(p["alpha_U"]) * tau
    wi = float(p["alpha_I"]) * tau
    ui = p["core"] == "ui"
    e_core = p["core"] == "e"
    par = parallel_cores(p)
    zl, zt = L / 2 - b_leg, L / 2 - b_tip
    zc = zl - c
    zm = 0.5 * float(p.get("b_mid", 12.0)) if e_core else 0.0  # (E-core) half the middle leg
    room = tau - (wu + wi) / 2 if ui else math.inf  # free gap between the U- and the I-cores (zones of the z-map)
    exact = bool(p.get("exact_profiles", True))  # False: every r–z profile stepped (the fallback of fem3d)
    tracks, cuts, stepped = [], [0.0, hp, hp + c, hp + hw - c, hp + hw, hs], []
    # pole tips: tapered (b_tip < b_leg) or a pole shoe (b_tip > b_leg), linear below the full-width height h_tip
    tip = None
    if abs(b_tip - b_leg) > 1e-9 and h_tip < hp - 1e-9:
        prof = [(0.0, zt)] + ([(h_tip, zt)] if h_tip > 1e-9 else []) + [(hp, zl)]
        tip = _Edge(prof, zt, room, "pole tip", exact)
        if tip.exact and zt < zc + 1e-6:
            # a shoe reaching past the coil edge: the reference at the window (keeps the order with the coil edge),
            # held at its gap position across the air gap and the rotor (pin) – no skewed gap prisms; stepped if a
            # rotor edge (magnet row, back iron) lies in between (the pinned edge would cross it)
            tip.ref = zl
            if any(zt - 1e-6 < z < zl + 1e-6 for z in _rotor_z(p)):
                tip.stepped()
        tracks += tip.tracks("U")
        cuts += tip.cuts
        stepped += [] if tip.exact else ["pole tips"]
    # chamfered outer corners of the back
    cb = float(p.get("c_back", 0) or 0)
    back = None
    if cb > 0:
        cr = min(float(p.get("c_back_r", 0) or 0) or cb, hb)
        # (the I-core zone has no edges in the back layers: it follows the U-core's map – no shear, always exact)
        back = _Edge([(0.0, L / 2), (hs - cr, L / 2), (hs, L / 2 - cb)], L / 2, math.inf, "back chamfer", exact)
        tracks += back.tracks("U")
        cuts += back.cuts
        stepped += [] if back.exact else ["back chamfer"]
    # I-core: length L_I at the gap, chamfered to L_I,top at the coil below the full-length height h_I
    li = float(p.get("L_I", 0) or 0) or L
    lt = float(p.get("L_I_top", 0) or 0) or li
    h_i = min(max(float(p.get("h_I", 0) or 0), 0.0), hp)
    iend = None
    if ui and abs(lt - li) > 1e-9 and h_i < hp - 1e-9:
        iend = _Edge([(0.0, li / 2)] + ([(h_i, li / 2)] if h_i > 1e-9 else []) + [(hp, lt / 2)], li / 2, room,
                     "I-core chamfer", exact)
        tracks += iend.tracks("I")
        cuts += iend.cuts
        stepped += [] if iend.exact else ["I-core chamfer"]
    # parallel-sided laminated cores: their side edges keep the width in mm
    ucu = 0.0 if par else None
    if par:
        tracks += [("u", -wu / 2, (), None, 0.0, "U-core side"), ("u", wu / 2, (), None, 0.0, "U-core side")]
        if ui:
            tracks += [("u", tau - wi / 2, (), None, tau, "I-core side"),
                       ("u", -tau + wi / 2, (), None, -tau, "I-core side")]

    def faces(d: float) -> list[Face]:
        out: list[Face] = []
        zo = back.at(d) if back is not None else L / 2  # outer edge of the U (the back chamfer)
        name = "E-core" if e_core else "U-core"
        if e_core and d < hp + hw:  # the middle leg
            out.append(Face(_rect(-wu / 2, wu / 2, -zm, zm), SIRON, name=name, uc=ucu))
        if d < hp:  # pole region: U pole tips, I-core
            zp = tip.at(d) if tip is not None else zt
            out += [Face(_rect(-wu / 2, wu / 2, zp, zo), SIRON, name=name, uc=ucu),
                    Face(_rect(-wu / 2, wu / 2, -zo, -zp), SIRON, name=name, uc=ucu)]
            if ui:
                zi = iend.at(d) if iend is not None else li / 2
                out += [Face(_rect(tau - wi / 2, tau, -zi, zi), SIRON, name="I-core", uc=tau if par else None),
                        Face(_rect(-tau, -tau + wi / 2, -zi, zi), SIRON, name="I-core", uc=-tau if par else None)]
        elif d < hp + hw:  # coil window: legs, coil
            zw = tip.ref if tip is not None and tip.exact else zl
            out += [Face(_rect(-wu / 2, wu / 2, zw, zo), SIRON, name=name, uc=ucu),
                    Face(_rect(-wu / 2, wu / 2, -zo, -zw), SIRON, name=name, uc=ucu)]
            if hp + c < d < hp + hw - c:
                if e_core:  # two coils: at +z (current −i) and at −z (+i), in series
                    out += [Face(_rect(u0, u1, zm + c, zc), COIL, name="coil +z"),
                            Face(_rect(u0, u1, -zc, -zm - c), COIL, name="coil −z")]
                else:
                    out.append(Face(_rect(u0, u1, -zc, zc), COIL, name="coil"))
        else:  # back of the U
            out.append(Face(_rect(-wu / 2, wu / 2, -zo, zo), SIRON, name=name, uc=ucu))
        return out

    zones = {"z": [("U", -wu / 2, wu / 2)]}
    if ui:
        zones["z"] = [("I", -tau, -tau + wi / 2), ("U", -wu / 2, wu / 2), ("I", tau - wi / 2, tau)]
    pin = {tip.ref, -tip.ref} if tip is not None and tip.exact and abs(tip.ref - zt) > 1e-9 else set()
    st = _Stator(_uniq(cuts), faces, tracks, zones, stepped, pin_ref=pin)
    st.shear = max([e.ratio for e in (tip, back, iend) if e is not None and e.exact and math.isfinite(e.ratio)],
                   default=0.0)
    return st


def _zcore_stator(p: dict, tau: float, u0: float, u1: float) -> _Stator:
    """Z-cores (one every 2τ): the leg at −z centred at u = 0, the leg at +z at u = τ, both from the air gap to the back,
    joined in the back layers by a diagonal band (a hexagon on (u, z) covering both leg feet); the coil in the window.
    Pole tips tapered or shoe-shaped as the U-core (their reference at the window, held at the gap position across the
    air gap and the rotor – the slanted back stays undistorted)."""
    L = float(p["L_ph"])
    c = float(p["coil_clear"])
    hw, hp, hb = float(p["h_win"]), float(p["h_pole"]), float(p["h_back"])
    b_leg = float(p["b_leg"])
    b_tip = float(p.get("b_tip", 0) or 0) or b_leg
    h_tip = min(max(float(p.get("h_tip", 0) or 0), 0.0), hp)
    w = float(p["alpha_U"]) * tau
    zl, zt = L / 2 - b_leg, L / 2 - b_tip
    zc = zl - c
    cuts, tracks, stepped, pin = [0.0, hp, hp + c, hp + hw - c, hp + hw, hp + hw + hb], [], [], set()
    tip = None
    if abs(b_tip - b_leg) > 1e-9 and h_tip < hp - 1e-9:
        prof = [(0.0, zt)] + ([(h_tip, zt)] if h_tip > 1e-9 else []) + [(hp, zl)]
        tip = _Edge(prof, zl, tau - w, "pole tip", False)  # (Z-core: always stepped – the slanted back, the narrow
        # gap between the legs of neighbouring cores)
        if tip.exact and any(min(zt, zl) - 1e-6 < z < max(zt, zl) + 1e-6 for z in _rotor_z(p)):
            tip.stepped()
        if tip.exact:
            # the leg at +z (zone L+) has the flank at +z, the leg at −z (zone L−) at −z
            tracks += [("z", zl, prof, "L+", None, "pole tip"), ("z", -zl, _neg(prof), "L−", None, "pole tip")]
            pin = {zl, -zl}
        else:
            stepped.append("pole tips")
        cuts += tip.cuts

    def faces(d: float) -> list[Face]:
        if d < hp + hw:
            zw = zl if d >= hp or tip is None else (tip.ref if tip.exact else tip.at(d))
            out = [Face(_rect(-w / 2, w / 2, -L / 2, -zw), SIRON, name="Z-core"),
                   Face(_rect(tau - w / 2, tau + w / 2, zw, L / 2), SIRON, name="Z-core")]
            if hp + c < d < hp + hw - c:
                out.append(Face(_rect(u0, u1, -zc, zc), COIL, name="coil"))
            return out
        hexagon = Polygon([(-w / 2, -L / 2), (w / 2, -L / 2), (tau + w / 2, zl), (tau + w / 2, L / 2),
                           (tau - w / 2, L / 2), (-w / 2, -zl)])
        return [Face(shapely.geometry.polygon.orient(hexagon, 1.0), SIRON, name="Z-core")]

    zones = {"z": [("L−", -w / 2, w / 2), ("L+", tau - w / 2, tau + w / 2)]}
    return _Stator(_uniq(cuts), faces, tracks, zones, stepped, pin_ref=pin)


def _cutout_profile(cut: dict, hc: float, tau: float) -> list[tuple[float, float]]:
    """Half width [mm] of the side-wall cut-out over the depth (from the claws, ``hc``, to its top)."""
    w0, h = cut["w0"] * tau, cut["h"]
    if cut["shape"] == "rect":
        return [(hc, w0), (hc + h, w0)]
    if cut["shape"] == "trapezoid":
        return [(hc, w0), (hc + h, cut["w1"] * tau)]
    # arch: polygonal semi-ellipse through (w0 cos φ, H sin φ), φ = 0 … φ_max (flat top of ARCH_TOP of the width)
    phi_max = math.acos(ARCH_TOP)
    big_h = h / math.sin(phi_max)
    return [(hc + big_h * math.sin(f), w0 * math.cos(f)) for f in np.linspace(0.0, phi_max, ARCH_SEGMENTS + 1)]


def _cp_stator(p: dict, tau: float, u0: float, u1: float) -> _Stator:
    """Claw pole – and the toothed discs (TD): claws as long as the side walls (the discs) are thick, of constant
    width (the teeth); the cut-out of the whole space between the teeth (the slot bottom, :func:`.params.cutout`)."""
    L = float(p["L_ph"])
    c = float(p["coil_clear"])
    hw, hb = float(p["h_win"]), float(p["h_back"])
    cd = claw_dims(p)
    hc, tw, lc = cd["hc"], cd["tw"], cd["lc"]
    br, bt = cd["a_root"] * tau, cd["a_tip"] * tau
    td = p["core"] == "td"
    claw_name, wall_name = ("tooth", "disc") if td else ("claw", "wall")
    zc = L / 2 - tw - c
    cuts = [0.0, hc, hc + c, hc + hw - c, hc + hw, hc + hw + hb]
    claws = []
    for uc, sz, name in ((0.0, 1.0, f"{claw_name} +z"), (tau, -1.0, f"{claw_name} −z")):
        root, tip = sz * L / 2, sz * (L / 2 - lc)
        pts = [(uc - br / 2, root), (uc + br / 2, root), (uc + bt / 2, tip), (uc - bt / 2, tip)]
        if bt <= 1e-9:
            pts = [pts[0], pts[1], (uc, tip)]
        claws += [Face(q, SIRON, name=name) for q in _wrap(Polygon(pts), u0, u1)]
    cut = cutout(p)
    tracks, zones, prof, steps = [], {}, None, None
    if cut is not None:
        prof = _cutout_profile(cut, hc, tau)
        cuts += [d for d, _w in prof]
        w0 = prof[0][1]
        if cut["shape"] != "rect" and not p.get("exact_profiles", True):  # the fallback: two steps per segment
            steps = sorted({d for (d0, _a), (d1, _b) in itertools.pairwise(prof) for d in (d0, 0.5 * (d0 + d1), d1)})
            cuts += steps
        elif cut["shape"] != "rect":  # the cut-out sides move with the radius (rect: fixed edges)
            # wall +z: the cut-out centred at u = ±τ (between the claws of its half), wall −z: centred at u = 0
            tracks += [("u", tau - w0, [(d, tau - w) for d, w in prof], "W+", None, "wall cut-out"),
                       ("u", -tau + w0, [(d, -tau + w) for d, w in prof], "W+", None, "wall cut-out"),
                       ("u", w0, list(prof), "W−", None, "wall cut-out"),
                       ("u", -w0, _neg(prof), "W−", None, "wall cut-out")]
            zones["u"] = [("W−", -L / 2, -L / 2 + tw), ("W+", L / 2 - tw, L / 2)]
    h_top = prof[-1][0] if prof else hc

    def faces(d: float) -> list[Face]:
        out: list[Face] = []
        if d < hc:  # claws: trapezoids from the end faces
            return list(claws)
        if d < hc + hw:  # side walls and coil
            if prof is not None and d < h_top:
                w0 = prof[0][1]
                if steps is not None:  # (stepped: the half width at the middle of the step)
                    k = max(0, min(len(steps) - 2, int(np.searchsorted(steps, d, side="right")) - 1))
                    w0 = float(np.interp(0.5 * (steps[k] + steps[k + 1]), *zip(*prof, strict=True)))
                out += [Face(_rect(-tau + w0, tau - w0, L / 2 - tw, L / 2), SIRON, name=f"{wall_name} +z"),
                        Face(_rect(u0, -w0, -L / 2, -L / 2 + tw), SIRON, name=f"{wall_name} −z"),
                        Face(_rect(w0, u1, -L / 2, -L / 2 + tw), SIRON, name=f"{wall_name} −z")]
            else:
                out += [Face(_rect(u0, u1, L / 2 - tw, L / 2), SIRON, name=f"{wall_name} +z"),
                        Face(_rect(u0, u1, -L / 2, -L / 2 + tw), SIRON, name=f"{wall_name} −z")]
            if hc + c < d < hc + hw - c:
                out.append(Face(_rect(u0, u1, -zc, zc), COIL, name="coil"))
            return out
        return [Face(_rect(u0, u1, -L / 2, L / 2), SIRON, name="yoke")]

    return _Stator(_uniq(cuts), faces, tracks, zones)


# ------------------------------------------------------------------------------------------------ rotor
SNAP_U = 0.02  # magnet edges closer than this to a sector side or a stator edge are moved onto it [mm]


def _magnet_sign(p: dict) -> int:
    """Radial direction (+1: +e_r) of the magnet centred at u = 0 (row −z for UI / U) at θ_el = 0, chosen so that the
    no-load flux linkage is positive and maximal there.

    UI / U: the magnet of row −z at u = 0 points towards the stator – the flux enters the leg −z, crosses the U-back
    from −z to +z: B_z > 0 inside the coil loop for the inner stator (the back lies inside the coil); for the outer
    stator the back lies outside, the flux inside the loop is the return path – reversed. CP: the flux of the magnet
    at u = 0 enters the claw of the half at +z and crosses the yoke from +z to −z: reversed for the inner stator."""
    inner = p["stator_side"] == "inner"
    towards_stator = -1 if inner else +1  # radial direction pointing from the rotor to the stator
    if p["core"] in ("ui", "u", "z", "e"):  # (Z: the leg at −z over the magnet at u = 0, as in the U-core)
        return towards_stator if inner else -towards_stator
    return -towards_stator if inner else towards_stator  # (CP, TD)


def _magnet_faces(p: dict, tau: float, u0: float, u1: float, shift: float, stator_u: list[float]) -> list[Face]:
    """The magnet layer: SM – the magnets of the rows; FC – the tangential magnets and the pole pieces between them.

    FC signs: the pole piece k (at kτ + shift) carries the flux of the SM magnet k (radial direction d_k = s0·(−1)^k,
    times the row sign): it sends it towards the stator if d_k points there – both neighbouring magnets then point
    into it (the magnet between the pole pieces k and k + 1 along −e_θ), else away from it (+e_θ)."""
    fc = p.get("rotor_type", "sm") == "fc"
    am = float(p["alpha_fc"] if fc else p["alpha_m"]) * tau
    lm = float(p["l_m"])
    s0 = _magnet_sign(p)
    if p["core"] in ("ui", "u"):
        zm = magnet_row_centre(p)
        rows = [(-zm - lm / 2, -zm + lm / 2, 1), (zm - lm / 2, zm + lm / 2, -1)]
    elif p["core"] == "e":  # the outer rows of the same polarity, the middle row reversed
        from .params import middle_row_length

        zm, lmid = magnet_row_centre(p), middle_row_length(p)
        rows = [(-zm - lm / 2, -zm + lm / 2, 1), (-lmid / 2, lmid / 2, -1), (zm - lm / 2, zm + lm / 2, 1)]
    else:
        rows = [(-lm / 2, lm / 2, 1)]
    anchors = [u0, u1, *stator_u]
    towards = -1 if p["stator_side"] == "inner" else 1
    out = []
    k0 = math.floor((u0 - shift) / tau) - 1
    k1 = math.ceil((u1 - shift) / tau) + 1
    pieces = []  # (a, b, kind, sign or None, name) before snapping, per k
    for k in range(k0, k1 + 1):
        d_k = s0 * (1 if k % 2 == 0 else -1)
        if not fc:
            pieces.append((k * tau + shift - am / 2, k * tau + shift + am / 2, MAGNET, d_k, "magnet"))
            continue
        c = (k + 0.5) * tau + shift
        pieces.append((c - tau + am / 2, c - am / 2, RIRON, None, "pole piece"))
        pieces.append((c - am / 2, c + am / 2, MAGNET, d_k, "magnet"))
    for a, b, kind, d_k, name in pieces:
        a = _snap_u(a, anchors)
        b = _snap_u(b, anchors)
        a, b = max(a, u0), min(b, u1)
        if b - a <= SNAP_U:
            continue
        for z0, z1, rs in rows:
            if kind == RIRON:
                out.append(Face(_rect(a, b, z0, z1), RIRON, name=name))
            elif fc:  # into the pole piece k (−e_θ) if it sends its flux towards the stator
                out.append(Face(_rect(a, b, z0, z1), MAGNET, mag=(-2 if d_k * rs * towards > 0 else 2), name=name))
            else:
                out.append(Face(_rect(a, b, z0, z1), MAGNET, mag=d_k * rs, name=name))
    return out


def _snap_u(u: float, anchors) -> float:
    for a in anchors:
        if abs(u - a) < SNAP_U:
            return a
    return u


def _rotor_iron(p: dict, u0: float, u1: float) -> list[Face]:
    L = float(p["L_ph"])
    lr = float(p.get("L_r", 0) or 0) or L
    s = float(p.get("rotor_split", 0) or 0) if p["core"] == "ui" else 0.0
    if s > 0:
        return [Face(_rect(u0, u1, s / 2, lr / 2), RIRON, name="rotor back iron"),
                Face(_rect(u0, u1, -lr / 2, -s / 2), RIRON, name="rotor back iron")]
    return [Face(_rect(u0, u1, -lr / 2, lr / 2), RIRON, name="rotor back iron")]


# ------------------------------------------------------------------------------------------------ model
def build_tfm(p: dict, *, theta_el: float | None = None, half: bool | None = None) -> TfmModel:
    """The layer model of one phase and one pole pair at the rotor position ``theta_el`` [° el.] (default
    ``p["theta_el"]``). ``half``: only z ≥ 0 (default: the axial symmetry where it exists, :func:`symmetric`)."""
    from .params import check

    p = dict(p)
    err = check(p)
    if err:
        raise ValueError("; ".join(err))
    theta = float(p.get("theta_el", 0.0) if theta_el is None else theta_el)
    half = symmetric(p) if half is None else bool(half)
    tau = pole_pitch(p)
    rr = radii(p)
    r_g, r_gs, r_gr = rr["r_g"], rr["r_gs"], rr["r_gr"]
    inner = p["stator_side"] == "inner"
    sgn_s = -1.0 if inner else 1.0  # r = r_gs + sgn_s · d (d: depth into the stator)
    sgn_r = 1.0 if inner else -1.0  # r = r_gr + sgn_r · e (e: depth into the rotor)
    u0, u1 = u_range(p)
    L = float(p["L_ph"])
    lr = float(p.get("L_r", 0) or 0) or L
    z_max = 0.5 * max(L, lr, float(p["l_m"]) if p["core"] in (*CLAW_CORES, "z") else 0.0) + float(p.get("end_space", 5.0))
    air = float(p.get("air_space", 4.0))

    # stator bands
    design = {"cp": _cp_stator, "td": _cp_stator, "z": _zcore_stator}.get(p["core"], _ucore_stator)(p, tau, u0, u1)
    st = []
    for d0, d1 in itertools.pairwise(design.cuts):
        ra, rb = sorted((r_gs + sgn_s * d0, r_gs + sgn_s * d1))
        st.append(Layer(STATOR, ra, rb, design.faces(0.5 * (d0 + d1))))
    stator_u = {round(v, 9) for la in st for f in la.faces for v in np.asarray(f.poly.exterior.coords)[:, 0]}
    if half:  # where slanted stator edges cross the mid-plane (corners of the half model): the magnets snap there too
        mid = shapely.geometry.LineString([(u0 - 1.0, 0.0), (u1 + 1.0, 0.0)])
        for la in st:
            for f in la.faces:
                cut = f.poly.exterior.intersection(mid)
                stator_u |= {round(q.x, 9) for q in getattr(cut, "geoms", [cut]) if q.geom_type == "Point"}
    stator_u = sorted(stator_u)
    # rotor bands
    shift = theta / 180.0 * tau
    hm, hry = float(p["h_m"]), float(p["h_ry"])
    rt = []
    mags = _magnet_faces(p, tau, u0, u1, shift, stator_u)
    bands = [(0.0, hm, mags)]
    if p.get("rotor_type", "sm") != "fc":  # (FC: a non-magnetic hub behind the pole pieces – air in the model)
        bands.append((hm, hm + hry, _rotor_iron(p, u0, u1)))
    for e0, e1, faces in bands:
        ra, rb = sorted((r_gr + sgn_r * e0, r_gr + sgn_r * e1))
        rt.append(Layer(ROTOR, ra, rb, faces))
    gap = Layer(GAP, min(r_gs, r_gr), max(r_gs, r_gr))
    body = sorted(st + rt + [gap], key=lambda la: la.r0)
    lo, hi = body[0].r0, body[-1].r1
    layers = [Layer(AIR, max(lo - air, 0.5), lo), *body, Layer(AIR, hi, hi + air)]

    # coil
    c = float(p["coil_clear"])
    top = claw_dims(p)["hc"] if claw_like(p) else float(p["h_pole"])
    hw = float(p["h_win"])
    ra, rb = sorted((r_gs + sgn_s * (top + c), r_gs + sgn_s * (top + hw - c)))
    zc = 0.5 * L - (claw_dims(p)["tw"] if claw_like(p) else float(p["b_leg"])) - c
    coil = {"r0": ra, "r1": rb, "z0": -zc, "z1": zc, "coils": [(-zc, zc, 1)]}
    if p["core"] == "e":  # two coils, in series, opposite currents: (z0, z1, sign)
        zi = 0.5 * float(p.get("b_mid", 12.0)) + c
        coil = {"r0": ra, "r1": rb, "z0": zi, "z1": zc, "coils": [(-zc, -zi, 1), (zi, zc, -1)]}

    r_of_d = lambda d: r_gs + sgn_s * d
    beyond = (r_gs, math.inf) if inner else (0.0, r_gs)  # the air gap and the rotor side of the stator surface
    tracks = [Track(ax, float(ref), _profile_r(prof, r_of_d) if prof else (), zone, uc, name,
                    beyond if ax == "z" and any(abs(ref - q) < 1e-9 for q in design.pin_ref) else None)
              for ax, ref, prof, zone, uc, name in design.tracks]
    info = {"stepped": list(design.stepped), "shear": float(design.shear)}
    if not p.get("exact_profiles", True):
        info["stepped"] = ["all r–z profiles (the exact mesh folded)"] if design.stepped or design.shear else []
    m = TfmModel(p, layers, tau, r_g, u0, u1, z_max, theta, coil, half, info,
                 tracks=tracks, zones=design.zones, full_faces=[list(la.faces) for la in layers])
    if half:
        clip = box(u0 - 1, 0.0, u1 + 1, z_max + 1)
        for la in m.layers:
            kept = []
            for f in la.faces:
                q = f.poly.intersection(clip)
                if q.area > 1e-9:
                    kept.append(Face(_largest(q), f.kind, f.mag, f.name, f.uc))
            la.faces = kept
    return m


def _largest(geom) -> Polygon:
    if isinstance(geom, Polygon):
        return geom
    return max(geom.geoms, key=lambda g: g.area)


# ------------------------------------------------------------------------------------------------ physical shapes
def face_at(m: TfmModel, li: int, f: Face, r: float) -> Polygon:
    """The face ``f`` of layer ``li`` at the radius ``r`` (within the layer) as a polygon (u, z) [mm]."""
    ring = np.asarray(f.poly.exterior.coords)
    u, z = m.physical(ring[:, 0], ring[:, 1], r, {li})
    holes = []
    for h in f.poly.interiors:
        hc = np.asarray(h.coords)
        hu, hz = m.physical(hc[:, 0], hc[:, 1], r, {li})
        holes.append(np.column_stack([hu, hz]))
    return Polygon(np.column_stack([u, z]), holes)


# ------------------------------------------------------------------------------------------------ masses
DENSITY = {"siron": 7650.0, "riron": 7850.0, "magnet": 7500.0, "copper": 8900.0, "smc": 7400.0}
_GAUSS = np.polynomial.legendre.leggauss(6)


def face_volume(m: TfmModel, li: int, f: Face) -> float:
    """Volume of the face ``f`` of layer ``li`` in one sector [mm³]: ∫ A(r)·r/r_g dr (A the area of its physical
    cross-section on (u, z), u the arc length at r_g), Gauss–Legendre over the layer – exact for the radial profiles
    (linear in r) and the parallel-sided cores (width ∝ 1/r in u)."""
    la = m.layers[li]
    if m.morph.identity:
        return f.poly.area * (la.r1 ** 2 - la.r0 ** 2) / 2 / m.r_g
    x, w = _GAUSS
    rm, hr = 0.5 * (la.r0 + la.r1), 0.5 * (la.r1 - la.r0)
    return sum(wk * face_at(m, li, f, rm + hr * xk).area * (rm + hr * xk) / m.r_g for xk, wk in zip(x, w, strict=True)) \
        * hr


def masses(p: dict) -> dict:
    """Active masses of one phase [kg] from the layer model (exact volumes of the faces, :func:`face_volume`), the coil
    copper with the fill factor."""
    m = build_tfm(p, theta_el=0.0, half=False)
    out = {"stator": 0.0, "rotor": 0.0, "magnet": 0.0, "copper": 0.0}
    smc = p["core"] == "cp" or (p["core"] == "td" and "SMC" in str(p.get("stator_bh", "")))
    for li, la in enumerate(m.layers):
        for f in la.faces:
            v = face_volume(m, li, f) * 1e-9 * p["p"]
            if f.kind == SIRON:
                out["stator"] += v * (DENSITY["smc"] if smc else DENSITY["siron"] * float(p.get("stator_stacking", 1)))
            elif f.kind == RIRON:
                out["rotor"] += v * DENSITY["riron"]
            elif f.kind == MAGNET:
                out["magnet"] += v * DENSITY["magnet"]
            elif f.kind == COIL:
                out["copper"] += v * DENSITY["copper"] * float(p["fill_factor"])
    out["total"] = sum(out.values())
    return out


def coil_mean_length(p: dict) -> float:  # (each coil of an E-core: the same)
    """Mean turn length of the hoop coil [m]."""
    m = build_tfm(p, theta_el=0.0, half=False)
    return math.pi * (m.coil["r0"] + m.coil["r1"]) * 1e-3


def _check_layers(m: TfmModel) -> None:  # (debug) faces of a layer must not overlap
    for la in m.layers:
        polys = [f.poly for f in la.faces]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                if polys[i].intersection(polys[j]).area > 1e-9:
                    raise ValueError(f"overlapping faces in layer r {la.r0:.3f} … {la.r1:.3f}")
