"""The drawings of the web front end as plain data: polygon layers of a section of the machine (no Qt here).

:func:`drawing_of` gives the picture of one view of a session's machine, :func:`views_of` the views it has:

* radial flux: the cross-section (one pole or the full machine);
* axial flux: the section at the mean radius, unrolled, and the front views of the magnets and of the teeth with their
  coils;
* transverse flux (one pole pair of one phase): the r-z sections through both cores, the unrolled section through the
  legs or side walls and the unrolled surfaces on both sides of the air gap.

A layer is ``{"part", "title", "legend", "fill", "line", "opacity", "rings"}`` with closed rings [mm] to be filled by the
even-odd rule; ``legend`` "-": no entry of its own in the legend. The layers come from back to front.
"""

from __future__ import annotations

import numpy as np

RADIAL_VIEWS = (("pole", "One pole"), ("full", "Full machine"))
AXIAL_VIEWS = (("section", "Axial section"), ("magnets", "Magnets"), ("teeth", "Teeth and coils"))
# transverse flux: the names of the two r-z sections (at u = 0 and one pole pitch further) per stator core
CORE_SECTIONS = {"ui": ("U-core", "I-core"), "u": ("U-core", "Between the cores"), "e": ("E-core", "Between the cores"),
                 "cp": ("Claw +z", "Claw −z"), "td": ("Tooth +z", "Tooth −z"), "z": ("Leg −z", "Leg +z")}


def views_of(session) -> list[tuple[str, str]]:
    """The views of the machine: ``[(id, title), ...]``, the first one is shown first."""
    if session.machine_class == "axial":
        return list(AXIAL_VIEWS)
    if session.machine_class == "transverse":
        first, second = CORE_SECTIONS.get(session.get("stator_core"), ("First core", "Second core"))
        return [("core", first), ("core2", second), ("wall", "Section across"), ("stator", "Stator surface"),
                ("magnets", "Magnets")]
    return list(RADIAL_VIEWS)


def drawing_of(session, view: str) -> dict:
    """The view ``view`` of the session's machine; ValueError (or another one) if the inputs give no geometry."""
    if session.machine_class == "axial":
        return _axial(session.machine(), view)
    if session.machine_class == "transverse":
        return _transverse(session.machine(), view)
    return _radial(session.machine(full=view == "full"))


class _Layers:
    """Collects the layers of a drawing."""

    def __init__(self) -> None:
        self.layers: list[dict] = []
        self.labels: list[dict] = []
        self._parts: dict[tuple, list] = {}

    def add(self, part, geom, title, fill, line="#4D4D4D", opacity=1.0, legend=None) -> None:
        rings = [] if geom is None or geom.is_empty else _rings(geom)
        if rings:
            self.layers.append({"part": part, "title": title, "legend": legend or title, "fill": fill, "line": line,
                                "opacity": opacity, "rings": rings})

    def join(self, part, geom, title, fill, legend=None) -> None:
        """A piece of a part that is drawn as one shape with its other pieces (see :meth:`joined`)."""
        self._parts.setdefault((part, title, fill, legend), []).append(geom)

    def joined(self) -> None:
        """Add the parts collected with :meth:`join`."""
        from shapely.ops import unary_union

        for (part, title, fill, legend), pieces in self._parts.items():
            self.add(part, unary_union(pieces), title, fill, legend=legend)
        self._parts.clear()

    def result(self, name: str, caption: str = "", valid: bool = True) -> dict:
        xs = [x for la in self.layers for ring in la["rings"] for x, _ in ring]
        ys = [y for la in self.layers for ring in la["rings"] for _, y in ring]
        return {"valid": valid, "name": name, "caption": caption, "layers": self.layers, "labels": self.labels,
                "bounds": [min(xs), min(ys), max(xs), max(ys)] if xs else [0, 0, 1, 1]}


def _rings(geom) -> list[list[list[float]]]:
    from ..geometry.shapes import regions

    return [[[round(x, 4), round(y, 4)] for x, y in ring.coords]
            for poly in regions(geom) for ring in (poly.exterior, *poly.interiors)]


# ---------------------------------------------------------------------------------------------- radial flux
def _radial(machine) -> dict:
    """The cross-section in the look of the desktop program, with the phase labels."""
    from ..plotting import DEFAULT_COLORS as C
    from ..plotting import magnet_parts, phase_color

    d = _Layers()
    add = d.add
    r, s = machine.rotor, machine.stator
    add("rotor", r.get("shaft"), "Shaft", C["shaft"], "#666666")
    add("rotor", r.get("bore"), "Shaft bore (air)", C["air"], "#666666")
    add("rotor", r.get("iron"), "Rotor core", C["rotorIron"])
    add("rotor", r.get("barriers"), "Flux barriers", C["barrier"], "#595959")
    for key in ("inter_magnet_air", "air"):
        add("rotor", r.get(key), "Air", C["air"], "none", 0.5)
    magnets, halves, _arrows = magnet_parts(machine)
    for piece, north in halves:
        add("rotor", piece, f"Magnet ({'N' if north else 'S'} half)", C["magnetNorth" if north else "magnetSouth"],
            "none")
    for piece in magnets:
        add("rotor", piece, "Magnet", "none", "#3F1D1D", legend="-")
    for key in ("coil_left", "coil_right", "coil"):
        add("rotor", r.get(key), "Field winding", C["rotorCoil"], "#80331A")
    add("rotor", r.get("wedge"), "Rotor wedge", C["wedge"], "#336633")
    for key in ("separator_left", "separator_right"):
        add("rotor", r.get(key), "Pole separator", C["separator"], "#99801A")
    add("rotor", r.get("sleeve"), "Rotor sleeve", "#64748B", "#334155")

    add("stator", s.get("iron"), "Stator core", C["statorIron"])
    add("stator", s.get("wedge"), "Slot wedge", C["wedge"], "#336633")
    add("stator", s.get("slot_air"), "Slot opening", C["air"], "none", 0.6)
    if machine.winding is None:
        for key in ("coil_left", "coil_right"):
            add("stator", s.get(key), "Stator coil", C["statorCoil"], "#80331A")
    else:
        sides = machine.coil_assignment()
        for cs, a in zip(machine.coil_sides, sides, strict=True):
            text = a["label"].replace("-", "−")
            add("stator", cs["geometry"], f"Slot {a['slot'] + 1}: phase {text}",
                phase_color("ABC".index(a["phase"]), a["sign"]), "#3A1A0A",
                legend=f"Phase {text}")
            d.labels.append({"text": text, "x": round(a["point"][0], 3), "y": round(a["point"][1], 3)})
        if len({a["slot"] for a in sides}) > 24:  # no room for them
            d.labels.clear()
    add("airgap", machine.airgap, "Air gap", C["air"], "#99B3E6", 0.4)
    return d.result(machine.name, valid=machine.valid)


# ---------------------------------------------------------------------------------------------- axial flux
def _axial(m, view: str) -> dict:
    return _axial_section(m) if view not in ("magnets", "teeth") else _axial_front(m, view)


def _coils(m) -> dict:
    return {(c.layer, c.tooth): c for c in m.coils}


def _phase(phase: int, sign: int) -> tuple[str, str]:
    """(label, colour) of a coil side."""
    from ..plotting import phase_color

    return f"{'ABC'[phase]}{'+' if sign > 0 else '−'}", phase_color(phase, sign)


def _axial_section(m) -> dict:
    """The section at the mean radius, unrolled over the modelled sector: x = r·θ, y = z."""
    from shapely.geometry import box

    from torqueforge3d.afm.geometry import COIL, GAP, MAGNET, RIRON, SIRON, TOOTH
    from torqueforge3d.afm.section import coil_side_sign, model_section

    from ..plotting import DEFAULT_COLORS as C

    r = 0.5 * (float(m.params["R_i"]) + float(m.params["R_o"]))
    k = np.pi / 180 * r
    coils, d = _coils(m), _Layers()
    iron = {RIRON: ("rotor", "Rotor core", C["rotorIron"]), SIRON: ("stator", "Stator core", C["statorIron"]),
            TOOTH: ("stator", "Stator core", C["statorIron"])}
    coil_sides, gaps = [], []
    for li, (layer, intervals) in enumerate(zip(m.layers, model_section(m, r), strict=True)):
        if layer.kind == GAP and intervals:
            gaps.append(box(intervals[0].a0 * k, layer.z0, intervals[-1].a1 * k, layer.z1))
        for iv in intervals:
            if iv.face is None:
                continue
            piece = box(iv.a0 * k, layer.z0, iv.a1 * k, layer.z1)
            if iv.face.kind == MAGNET:
                d.join("rotor", piece, *_axial_magnet(iv.face.mag))
            elif iv.face.kind == COIL:
                c = coils.get((li, iv.face.coil))
                if c is not None:
                    coil_sides.append((c, *_phase(c.phase, c.sign * coil_side_sign(m, iv)), piece))
            elif iv.face.kind in iron:
                d.join(iron[iv.face.kind][0], piece, *iron[iv.face.kind][1:])
    d.joined()
    for c, text, color, piece in coil_sides:
        d.add("stator", piece, f"Coil of tooth {c.tooth % m.Q + 1}: phase {text}", color, "#3A1A0A",
              legend=f"Phase {text}")
        width = piece.bounds[2] - piece.bounds[0]
        d.labels.append({"text": text, "x": round(piece.centroid.x, 3), "y": round(piece.centroid.y, 3),
                         "size": round(min(0.6 * width, m.sector_deg * k / 60), 3)})
    for g in gaps:
        d.add("airgap", g, "Air gap", C["air"], "#99B3E6", 0.4)
    if len(d.labels) > 48:  # no room for them
        d.labels.clear()
    return d.result("Axial section", f"Section at the mean radius r = {r:.4g} mm, unrolled: circumference to the right, "
                                     "axial direction upwards. A+: current of phase A flows outwards.")


def _axial_magnet(mag: int) -> tuple[str, str]:
    from ..plotting import DEFAULT_COLORS as C

    return ("Magnet, magnetised +z", C["magnetNorth"]) if mag > 0 else ("Magnet, magnetised −z", C["magnetSouth"])


def _axial_front(m, view: str) -> dict:
    """The first magnet or coil layer seen along the axis, all sectors of the machine."""
    from shapely import affinity

    from torqueforge3d.afm.geometry import COIL, COILS, MAG, MAGNET
    from torqueforge3d.afm.views import coil_parts

    from ..plotting import DEFAULT_COLORS as C

    magnets = view == "magnets"
    li = next(i for i, la in enumerate(m.layers) if la.kind == (MAG if magnets else COILS))
    layer, coils, d = m.layers[li], _coils(m), _Layers()
    disc = next((f.poly for i in (li - 1, li + 1) for f in m.layers[i].faces if m.layers[i].element == layer.element
                 and len(m.layers[i].faces) == 1), None)  # the yoke behind the magnets or teeth
    for s in range(1 if m.full else m.repeats):
        flip = -1 if m.antiperiodic and s % 2 else 1

        def turned(poly, angle=s * m.sector_deg):
            return affinity.rotate(poly, angle, origin=(0, 0)) if angle else poly

        if disc is not None:
            d.join("yoke", turned(disc), *(("Rotor core", C["rotorIron"]) if magnets
                                           else ("Stator yoke", C["statorIron"])))
        for f in layer.faces:
            if f.kind == MAGNET:
                d.join("rotor", turned(f.poly), *_axial_magnet(f.mag * flip))
            elif f.kind == COIL:
                c = coils.get((li, f.coil))
                if c is None:
                    continue
                known = {_phase(c.phase, sign)[1].lower(): _phase(c.phase, sign)[0] for sign in (1, -1)}
                for poly, color, copy_color in coil_parts(m, f, li):
                    color = (color if flip > 0 else copy_color).lower()
                    text = known.get(color)  # (the end turns: a colour between those of the two sides)
                    d.join("coils", turned(poly), f"Phase {text}" if text else f"End turns, phase {'ABC'[c.phase]}",
                           color, None if text else "-")
            elif not magnets:
                d.join("stator", turned(f.poly), "Teeth", C["statorIron"])
    d.joined()
    what = "first magnet layer" if magnets else "first layer of teeth and coils"
    return d.result("Magnets" if magnets else "Teeth and coils", f"The {what} seen along the axis, all of it.")


# ---------------------------------------------------------------------------------------------- transverse flux
def _transverse(m, view: str) -> dict:
    """One pole pair of one phase: a section or a surface (:mod:`torqueforge3d.tfm.views`)."""
    from shapely.geometry import Polygon, box

    from torqueforge3d.tfm.views import section_polys, section_ur_polys, wall_z

    gap = m.gap_layer()
    layer = m.layers[gap]
    if view in ("stator", "magnets"):
        li = gap + (1 if (view == "stator") != m.stator_inner else -1)
        pieces = [(f.poly, f) for f in m.layers[li].faces]
        air = None
        caption = ("Stator" if view == "stator" else "Rotor") + (" at the air gap, unrolled: circumference to the "
                                                                 "right, axial direction upwards.")
    elif view == "wall":
        z = wall_z(m)
        pieces, air = section_ur_polys(m, z), box(m.u0, layer.r0, m.u1, layer.r1)
        caption = f"Section at z = {z:.4g} mm, unrolled: circumference to the right, radius upwards."
    else:
        pieces = section_polys(m, m.tau if view == "core2" else 0.0)
        zs = [z for pts, _f in pieces for z, _r in pts]
        air = box(min(zs), layer.r0, max(zs), layer.r1) if zs else None
        caption = "Section along the axis: axial direction to the right, radius upwards."
    d = _Layers()
    for shape, f in pieces:
        shape = shape if hasattr(shape, "geom_type") else Polygon(shape)
        if shape.area > 1e-9:
            d.join(*_transverse_part(f, shape))
    d.joined()
    if air is not None:
        from ..plotting import DEFAULT_COLORS as C

        d.add("airgap", air, "Air gap", C["air"], "#99B3E6", 0.4)
    return d.result("One pole pair of one phase", f"One pole pair of one phase. {caption}")


def _transverse_part(f, shape) -> tuple:
    """(part, shape, title, colour, legend) of a face."""
    from torqueforge3d.tfm.geometry import COIL, MAGNET, RIRON

    from ..plotting import DEFAULT_COLORS as C

    if f.kind == MAGNET:
        axis = "outwards" if f.mag == 1 else "inwards" if f.mag == -1 else "along the circumference"
        return "rotor", shape, f"Magnet, magnetised {axis}", C["magnetNorth" if f.mag > 0 else "magnetSouth"], None
    if f.kind == COIL:
        return "stator", shape, "Coil", C["statorCoil"], None
    if f.kind == RIRON:
        return "rotor", shape, "Rotor core", C["rotorIron"], None
    name = f.name or "Stator core"
    return "stator", shape, name[0].upper() + name[1:], C["statorIron"], "Stator core"
