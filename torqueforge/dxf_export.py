"""The cross-section of a machine as a DXF drawing (ezdxf, MIT licence).

Every region outline becomes a closed polyline on a layer per part and region – ``STATOR_IRON``,
``STATOR_COIL_LEFT``, ``ROTOR_MAGNETS_NORTH``, … – in millimetres (``$INSUNITS`` = 4). The drawing shows the machine
as the FEMM model draws it:

* the circles of the model centred on the axis (bore and outside of the stator, rotor surface, shaft and the bore of
  a hollow shaft, back iron of surface magnets, sleeve) are exact arcs (polyline bulges); every other edge is the
  polygon edge of the geometry;
* the rotor regions are cut at the air gap (the pole shoe of a salient-pole rotor, e.g., is drawn up to the gap
  radius);
* one magnet is one closed outline: the geometry splits a magnet into a north and a south half for the colours of
  the cross-section, the export joins halves of one magnetisation again (touching magnets of different
  magnetisation, as the segments of a Halbach array, stay separate).

The drawing can be read again by :mod:`torqueforge.dxf_import`; export and import give the same machine.
"""

from __future__ import annotations

import math

import shapely
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

# regions that are not drawn: the air between surface magnets (leftover air, bounded by the other outlines), the
# single layers of the reluctance barriers (they are part of "barriers") and the bore of a hollow shaft (air: the
# inner outline of the shaft ring)
_SKIP = ("inter_magnet_air", "barrier_layer_", "bore")
# parameters that are radii of circles around the axis (outer rotor of a double-rotor machine: prefix "o_")
_CIRCLE_KEYS = ("R_in", "R_out", "R_gap", "r_in", "r_out", "r_iron_out", "r_iron_in", "r_bore")
_MAGNETS = ("magnets_north", "magnets_south")
_SIDES = {"coil_left": "coil", "coil_right": "coil", "separator_left": "separator", "separator_right": "separator"}
_MAX_ARC = 90.0  # [deg] largest arc of one polyline segment


def _polygons(g: BaseGeometry | None) -> list:
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for part in getattr(g, "geoms", ()) for q in _polygons(part)]


def _circles(machine, mt) -> tuple[float, ...]:
    """Radii of the circles around the axis that the FEMM model draws as exact arcs."""
    from .geometry.rotors.sleeve import sleeve_thickness

    p = machine.params
    radii = set()
    for src in (p, machine.stator_para or {}):
        for k, v in src.items():
            if k.removeprefix("o_") in _CIRCLE_KEYS and isinstance(v, int | float) and not isinstance(v, bool) \
                    and v > 0:
                radii.add(float(v))
    try:
        r_gap = float(mt.outer_radius(p))
        radii.add(r_gap)
        if mt.arrangement == "inner" and sleeve_thickness(p):
            radii.add(r_gap + sleeve_thickness(p))
    except (KeyError, TypeError, ValueError):
        pass
    return tuple(sorted(radii))


def _join_sides(outlines: list[tuple[str, object]]) -> list[tuple[str, object]]:
    """The two halves of a slot (coil sides "coil_left" / "coil_right") or of a pole separator joined into one
    outline on the layer without the side ("coil", "separator") where they touch along an edge."""
    out = [(k, q) for k, q in outlines if k not in _SIDES]
    for joined in dict.fromkeys(_SIDES.values()):
        halves = [(k, q) for k, q in outlines if _SIDES.get(k) == joined]
        if not halves:
            continue
        u = shapely.union_all([q for _, q in halves], grid_size=1e-7)
        u = u.buffer(1e-7, join_style="mitre").buffer(-1e-7, join_style="mitre")
        tree = shapely.STRtree([q for _, q in halves])
        for g in _polygons(u):
            inside = [halves[i] for i in tree.query(g) if g.intersection(halves[i][1]).area > 0.5 * halves[i][1].area]
            keys = {k for k, _ in inside}
            out.append((joined if len(keys) > 1 else (keys.pop() if keys else joined), g))
    return out


def _magnet_outlines(machine, mt, pieces: list[tuple[str, object]]) -> list[tuple[str, object]]:
    """``(region key, polygon)`` of the magnets: the halves of one magnet (north and south colour, touching along
    an edge, one magnetisation) joined into one polygon on the layer of the larger half."""
    from .femm.model import _explicit_direction, _magnet_direction

    para = machine.rotor_para or {}
    if para.get("magdir_expr") or len(pieces) < 2:  # a magnetisation that varies in the magnet: as drawn
        return pieces
    explicit = para.get("magnet_dirs") or []
    zp = machine.params.get("Zp", machine.params.get("z_p"))
    pitch = math.pi / zp if zp else None
    start = math.radians(para.get("pole_offset_deg", 0.0))
    # surface magnets of the parametric SPM rotor (also the inner rotor of a double-rotor machine): FEMM draws one
    # magnet per pole, magnetised along its pole axis
    spm = (mt.id == "spmsm" or (mt.arrangement == "double" and mt.rotor_parts[0] == "spmsm")) and \
        machine.params.get("rotor_import") is None
    r_spm = machine.params.get("r_out", 0.0) + 1e-6

    def direction(q):
        d = _explicit_direction(q, explicit)
        if d is not None:
            return ("dir", d)
        if spm and max(math.hypot(x, y) for x, y in q.exterior.coords) <= r_spm:
            return ("spm", None)
        return ("dir", _magnet_direction(q, pitch, start)) if pitch else ("none", id(q))

    def same(a, b) -> bool:
        if a[0] != b[0]:
            return False
        if a[0] == "spm":
            return True
        if a[0] == "none":
            return False
        return abs((a[1] - b[1] + 180.0) % 360.0 - 180.0) < 1e-6

    dirs = [direction(q) for _, q in pieces]
    parent = list(range(len(pieces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = shapely.STRtree([q for _, q in pieces])
    for i, (ki, qi) in enumerate(pieces):
        for j in tree.query(qi.buffer(1e-6)):
            if j <= i or not same(dirs[i], dirs[j]):
                continue
            shared = qi.buffer(1e-6).intersection(pieces[j][1].buffer(1e-6)).area / 2e-6  # length of the common edge
            if shared > 1e-3:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(pieces)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) == 1:
            out.append(pieces[members[0]])
            continue
        u = shapely.union_all([pieces[i][1] for i in members], grid_size=1e-7)
        u = u.buffer(1e-7, join_style="mitre").buffer(-1e-7, join_style="mitre")
        if u.geom_type != "Polygon":  # not one region after all: as drawn
            out += [pieces[i] for i in members]
            continue
        key = max(members, key=lambda i: pieces[i][1].area)
        out.append((pieces[key][0], u))
    return out


def _bulged(coords, radii: tuple[float, ...]) -> list[tuple[float, float, float, float, float]]:
    """Vertices ``(x, y, start width, end width, bulge)`` of a closed ring: vertices within 0.02 mm of a circle of
    the model moved onto it and its short chords (< 5°) drawn as arcs of it – as :mod:`torqueforge.femm.model`
    draws the model – runs of them joined into arcs of up to 90°."""
    from .femm.model import _chord_radius, _snap_point

    pts = []
    for c in list(coords)[:-1]:
        q = _snap_point(c, radii)
        if not pts or q != pts[-1]:
            pts.append(q)
    while len(pts) > 1 and pts[-1] == pts[0]:
        pts.pop()
    n = len(pts)
    if n < 3:
        return [(x, y, 0.0, 0.0, 0.0) for x, y in pts]
    rad, sweep = [], []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        rad.append(_chord_radius(a, b, radii))
        sweep.append(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))
    cont = lambda i: rad[i] is not None and rad[i] == rad[i - 1] and sweep[i] * sweep[i - 1] > 0
    b0 = next((i for i in range(n) if not cont(i)), 0)  # start where no arc runs through (0: a full circle)
    out, k = [], 0
    while k < n:
        e = (b0 + k) % n
        if rad[e] is None:
            out.append((*pts[e], 0.0, 0.0, 0.0))
            k += 1
            continue
        total, m = sweep[e], 1
        while k + m < n:
            f = (b0 + k + m) % n
            if rad[f] != rad[e] or sweep[f] * sweep[e] <= 0 or abs(total + sweep[f]) > _MAX_ARC:
                break
            total += sweep[f]
            m += 1
        out.append((*pts[e], 0.0, 0.0, math.tan(math.radians(total) / 4)))
        k += m
    return out


def write_dxf(machine, path: str) -> int:
    """Write ``machine`` (``geometry.Machine``: full machine or modelled sector, as generated) to ``path``. Returns
    the number of polylines."""
    import ezdxf

    from .geometry import MACHINE_TYPES

    mt = MACHINE_TYPES[machine.type_id]
    clip = None
    if mt.arrangement in ("inner", "outer"):  # the rotor as FEMM cuts it at the gap radius
        disk = Point(0.0, 0.0).buffer(mt.outer_radius(machine.params), 4096)
        clip = disk if mt.arrangement == "inner" else Point(0.0, 0.0).buffer(1e5, 64).difference(disk)
    radii = _circles(machine, mt)
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4  # mm
    msp = doc.modelspace()
    n = 0
    for part, regions in (("stator", machine.stator), ("rotor", machine.rotor)):
        outlines, magnets = [], []
        for key, g in regions.items():
            if g is None or key.startswith(_SKIP):
                continue
            if part == "rotor" and clip is not None and key != "sleeve":  # (the sleeve lies outside the gap radius)
                g = g.intersection(clip)
            if part == "rotor" and key in _MAGNETS:
                magnets += [(key, q) for q in _polygons(g)]
                continue
            if len(_polygons(g)) > 1:  # pieces of one region that touch (a pocket cut at 0°): one outline
                g = shapely.union_all(_polygons(g), grid_size=1e-7)
                g = g.buffer(1e-7, join_style="mitre").buffer(-1e-7, join_style="mitre")
            outlines += [(key, q) for q in _polygons(g)]
        outlines = _join_sides(outlines)
        if magnets:
            outlines += _magnet_outlines(machine, mt, magnets)
        for key, q in outlines:
            layer = f"{part}_{key}".upper()
            if layer not in doc.layers:
                doc.layers.add(layer)
            for ring in (q.exterior, *q.interiors):
                msp.add_lwpolyline(_bulged(ring.coords, radii), format="xyseb", close=True,
                                   dxfattribs={"layer": layer})
                n += 1
    doc.saveas(path)
    return n
