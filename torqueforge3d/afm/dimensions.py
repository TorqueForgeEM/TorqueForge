"""Dimension overlays of an axial-flux machine: which length a parameter controls, or which component a material /
excitation input belongs to – drawn with :func:`torqueforge.dimensions.draw_dimensions` like the radial-flux
cross-section while a field is hovered or edited.

Two kinds of views (:mod:`.views`):

* the unrolled axial section at a radius ``r`` (x = r·θ [mm], y = z [mm]) – thicknesses, slot and magnet widths;
* the front view (x-y) of a layer – radii, slot width, magnet arc and the components of that layer.

Keys: the geometry parameters of :mod:`.params`, ``"group:<id>"`` of a TorqueForge material group
(:data:`torqueforge.femm.settings.MATERIAL_GROUPS`) and the winding / excitation inputs (their coils).
"""

from __future__ import annotations

import itertools
import math

from shapely.geometry import box
from shapely.ops import unary_union

from torqueforge.dimensions import Dim

from .geometry import AIR, COIL, COILS, GAP, MAG, MAGNET, RCORE, RIRON, RYOKE, SHOE, SIRON, SYOKE, TOOTH, AfmModel
from .section import Interval

# component of the material groups / inputs: (face kinds, layer kinds of the background or of air intervals)
_STATOR_IRON = ({SIRON, TOOTH}, ())
_COILS = ({COIL}, ())
GROUP_REGIONS = {
    "stator_lamination": _STATOR_IRON,
    "stator_winding": _COILS,
    "slot_opening": ({AIR}, (SHOE, COILS)),  # the air of the slots and slot openings
    "air_gap": (set(), (GAP,)),
    "rotor_lamination": ({RIRON}, ()),
    "magnets": ({MAGNET}, ()),
    "magnet_gaps": ({AIR}, (MAG,)),  # air between the magnets
}
# winding and excitation inputs: the coils
COIL_KEYS = {"turns_per_coil", "parallel_paths", "connection", "cu_fill", "current_peak", "J_cu", "current_angle",
             "phase_angle", "angle_ref", "cu_temp", "winding_conductor", "afm_coil_span"}
GROUP_OF_KEY = {"N_slot": "stator_lamination", "Zp": "magnets", "magnet_temp": "magnets",
                # the shape options: the parts they shape
                "tooth_skew": "stator_lamination", "tooth_skew_shape": "stator_lamination",
                "tooth_fillet": "stator_lamination",
                "magnet_focus": "magnets", "magnet_skew": "magnets",
                "magnet_skew_shape": "magnets", "mag_overhang_i": "magnets", "mag_overhang_o": "magnets"}

_THICKNESS = {"g": (GAP, "g"), "h_m": (MAG, "h_m"), "h_mt": (MAG, "h_mt"), "h_ry": (RYOKE, "h_ry"),
              "h_rc": (RCORE, "h_rc"), "h_s": (COILS, "h_s"), "h_s0": (SHOE, "h_s0"), "h_sy": (SYOKE, "h_sy")}
_SYMBOL = {"g": "g", "h_m": "h_m", "h_mt": "h_mt", "h_ry": "h_ry", "h_rc": "h_rc", "h_s": "h_s", "h_s0": "h_s0",
           "h_sy": "h_sy", "b_s": "b_s", "b_s0": "b_s0", "coil_clearance": "c", "R_o": "R_o", "R_i": "R_i"}


def _mm(sym: str, v: float) -> str:
    return f"{sym} = {v:.2f} mm"


def region_of(key: str) -> tuple[set, tuple] | None:
    """(face kinds, layer kinds) of the component a key highlights, None for a dimension."""
    if key.startswith("group:"):
        return GROUP_REGIONS.get(key.removeprefix("group:"), (set(), ()))
    if key in COIL_KEYS:
        return _COILS
    if key in GROUP_OF_KEY:
        return GROUP_REGIONS[GROUP_OF_KEY[key]]
    from torqueforge.femm.settings import MATERIAL_GROUP_OF

    g = MATERIAL_GROUP_OF.get(key)
    return GROUP_REGIONS.get(g.id, (set(), ())) if g is not None else None


# ---------------------------------------------------------------------------------------------------- section
def _kind(iv: Interval) -> str:
    return AIR if iv.face is None else iv.face.kind


def _layer_of(m: AfmModel, kind: str, key: str) -> int | None:
    """The layer a thickness parameter belongs to (``h_m``: a magnet layer with back iron, ``h_mt``: a magnet
    magnetised through, i.e. the only layer of its rotor)."""
    for i, la in enumerate(m.layers):
        if la.kind != kind:
            continue
        if kind == MAG:
            alone = len(m.elements[la.element].layers) == 1
            if alone != (key == "h_mt"):
                continue
        return i
    return None


def section_dims(m: AfmModel, sec: list[list[Interval]], r: float, key: str) -> list[Dim]:
    """Dimensions of ``key`` on the unrolled section at radius ``r`` (``sec``: :func:`.section.model_section`)."""
    k = math.pi / 180 * r
    p = m.params
    reg = region_of(key)
    if reg is not None:
        kinds, layer_kinds = reg
        boxes = []
        for la, ivs in zip(m.layers, sec, strict=True):
            if la.kind == GAP and GAP in layer_kinds:
                boxes.append(box(ivs[0].a0 * k if ivs else 0.0, la.z0, ivs[-1].a1 * k if ivs else 1.0, la.z1))
                continue
            for iv in ivs:
                if _kind(iv) in kinds and (_kind(iv) != AIR or la.kind in layer_kinds):
                    boxes.append(box(iv.a0 * k, la.z0, iv.a1 * k, la.z1))
        return [Dim("region", geom=unary_union(boxes))] if boxes else []
    if key in _THICKNESS:
        kind, pk = _THICKNESS[key]
        i = _layer_of(m, kind, key)
        if i is None:
            return []
        la, ivs = m.layers[i], sec[i]
        pick = {MAG: MAGNET, COILS: TOOTH, SHOE: SIRON}.get(kind)
        iv = next((iv for iv in ivs if pick is None or _kind(iv) == pick), ivs[0] if ivs else None)
        x = (iv.mid if iv is not None else 0.0) * k
        return [Dim("linear", _mm(_SYMBOL[key], float(p[pk])), p1=(x, la.z0), p2=(x, la.z1))]
    if key in ("b_s", "coil_clearance", "b_s0"):
        layer = SHOE if key == "b_s0" else COILS
        i = next((j for j, la in enumerate(m.layers) if la.kind == layer), None)
        if i is None:
            return []
        la, ivs = m.layers[i], sec[i]
        z = la.z0 + 0.5 * la.thickness
        if key == "b_s0":
            iv = next((iv for iv in ivs if iv.face is None and 0 < iv.a0), None)
            span = (iv.a0, iv.a1) if iv is not None else None
        elif key == "coil_clearance":
            span = next(((a.a1, b.a0) for a, b in itertools.pairwise(ivs)
                         if _kind(a) == COIL and _kind(b) in (AIR, COIL) and b.a0 > 0), None)
            mid = next((j for j, iv in enumerate(ivs[1:-1], 1)
                        if _kind(iv) == AIR and _kind(ivs[j - 1]) == COIL and _kind(ivs[j + 1]) == COIL), None)
            if mid is not None:
                span = (ivs[mid].a0, ivs[mid].a1)
        else:  # the slot: from one tooth to the next
            teeth = [iv for iv in ivs if _kind(iv) == TOOTH]
            span = next(((a.a1, b.a0) for a, b in itertools.pairwise(teeth)), None)
        if span is None:
            return []
        text = _mm(_SYMBOL[key], float(p[key]))
        if key == "b_s":
            text += f" (arc at r: {(span[1] - span[0]) * k:.2f} mm)"
        return [Dim("linear", text, p1=(span[0] * k, z), p2=(span[1] * k, z))]
    if key == "alpha_m":
        i = _layer_of(m, MAG, "h_m")
        i = i if i is not None else _layer_of(m, MAG, "h_mt")
        if i is None:
            return []
        la, ivs = m.layers[i], sec[i]
        tau = 180.0 / m.p
        full = [iv for iv in ivs if _kind(iv) == MAGNET and iv.a1 - iv.a0 > 0.99 * float(p["alpha_m"]) * tau]
        if not full:
            return []
        iv = full[0]
        z = la.z0 + 0.5 * la.thickness
        return [Dim("linear", f"α_m·τ_p = {float(p['alpha_m']):.3f} × {tau * k:.1f} mm = {(iv.a1 - iv.a0) * k:.1f} mm",
                    p1=(iv.a0 * k, z), p2=(iv.a1 * k, z))]
    return []


# ---------------------------------------------------------------------------------------------------- front views
def _front_region(m: AfmModel, layer: int, kinds: set, layer_kinds: tuple):
    la = m.layers[layer]
    polys = [f.poly for f in la.faces if f.kind in kinds]
    if AIR in kinds and la.kind in layer_kinds:  # air: the disc minus the faces of the layer
        from .geometry import annular_sector

        a_hi = 360.0 if m.full else m.sector_deg
        disc = annular_sector(float(m.params["R_i"]), float(m.params["R_o"]), 0.0, a_hi)
        polys.append(disc.difference(unary_union([f.poly for f in la.faces])))
    return unary_union(polys) if polys else None


def front_dims(m: AfmModel, layer: int, key: str) -> list[Dim]:
    """Dimensions of ``key`` on the front view (x-y) of the layer ``layer``."""
    p = m.params
    la = m.layers[layer]
    a_hi = 360.0 if m.full else m.sector_deg
    reg = region_of(key)
    if reg is not None:
        g = _front_region(m, layer, *reg)
        return [Dim("region", geom=g)] if g is not None and not g.is_empty else []
    if key in ("R_o", "R_i"):
        th = math.radians(min(a_hi, 360.0) * (0.62 if key == "R_o" else 0.38))
        r = float(p[key])
        return [Dim("radius", _mm(key, r), center=(0.0, 0.0), p2=(r * math.cos(th), r * math.sin(th)))]
    r_mid = 0.5 * (float(p["R_i"]) + float(p["R_o"]))
    if key in ("b_s", "coil_clearance") and la.kind == COILS:
        from .shapes import slot_angles

        a1 = slot_angles(p, 1, start=1)[0] + m.tooth_offset(r_mid)  # slot 1 (slot 0 may be cut by the sector side)
        a = math.radians(a1 if a1 < a_hi else 0.5 * a_hi)
        half = float(p["b_s"]) / 2 if key == "b_s" else float(p["coil_clearance"]) / 2
        c, s = math.cos(a), math.sin(a)
        pt = lambda d: (r_mid * c - d * s, r_mid * s + d * c)
        return [Dim("linear", _mm(_SYMBOL[key], 2 * half), p1=pt(-half), p2=pt(half))]
    if key == "alpha_m" and la.kind == MAG:
        tau = 180.0 / m.p
        hw = float(p["alpha_m"]) * tau / 2
        c = m.rotor_angle + 0.5 * tau
        if c - hw < 0 or c + hw > a_hi:
            c += tau
        r = 1.06 * float(p["R_o"])
        return [Dim("angle", f"α_m·τ_p = {2 * hw:.2f}°", center=(0.0, 0.0), r=r, th1=math.radians(c - hw),
                    th2=math.radians(c + hw))]
    return []
