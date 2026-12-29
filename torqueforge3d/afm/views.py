"""Matplotlib views of an axial-flux machine: unrolled axial section at a radius, front views of the layers."""

from __future__ import annotations

import math

import numpy as np
from matplotlib import rcParams
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import FancyArrow, PathPatch
from matplotlib.path import Path

from torqueforge.plotting import DEFAULT_COLORS, negative_color
from torqueforge.winding import PHASE_NAMES

from .geometry import AIR, COIL, MAGNET, RIRON, SIRON, TOOTH, AfmModel
from .section import coil_side_sign, model_section

# the default colours of the TorqueForge cross-section (Display › Colors): magnets N red / S green, the phases A, B, C
# orange / magenta / cyan, negative coil sides darker
COLORS = {RIRON: DEFAULT_COLORS["rotorIron"], SIRON: DEFAULT_COLORS["statorIron"], TOOTH: DEFAULT_COLORS["statorIron"],
          "N": DEFAULT_COLORS["magnetNorth"], "S": DEFAULT_COLORS["magnetSouth"], AIR: "#ffffff",
          COIL: DEFAULT_COLORS["statorCoil"]}
PHASE_COLORS = tuple(DEFAULT_COLORS[f"phase{x}"] for x in "ABC")  # A, B, C (positive coil sides)
# the colour keys of the TorqueForge cross-section (Display › Colors) for the AFM components
TF_COLOR_KEYS = {RIRON: "rotorIron", SIRON: "statorIron", TOOTH: "statorIron", "N": "magnetNorth", "S": "magnetSouth",
                 COIL: "statorCoil"}


def palette(colors: dict | None = None) -> tuple[dict, tuple]:
    """Component colours and phase colours: the AFM defaults, or those of the TorqueForge colour scheme ``colors``
    (keys of :data:`torqueforge.plotting.COLOR_KEYS`); air: see :func:`face_color`."""
    if not colors:
        return COLORS, PHASE_COLORS
    out = dict(COLORS) | {k: colors[v] for k, v in TF_COLOR_KEYS.items() if v in colors}
    phases = tuple(colors.get(k, d) for k, d in zip(("phaseA", "phaseB", "phaseC"), PHASE_COLORS, strict=True))
    return out, phases


def coil_color(phases: tuple, phase: int, sign: int) -> str:
    """Colour of a coil (side) as in the TorqueForge cross-section: the phase colour, darker for negative sides."""
    return phases[phase] if sign > 0 else negative_color(phases[phase])


def face_color(m: AfmModel, face, layer=None, colors: dict | None = None, by_phase: bool = True,
               sign: int | None = None) -> str:
    """Colour of a face; coils by phase and the sign of the coil (``sign``: of its side in a section)."""
    cols, phases = palette(colors)
    if face is None or face.kind == AIR:  # the colour of the plot behind it (white, dark in the dark theme)
        return rcParams["axes.facecolor"]
    if face.kind == MAGNET:
        return cols["N"] if face.mag > 0 else cols["S"]
    if face.kind == COIL:
        c = next((c for c in m.coils if c.tooth == face.coil and (layer is None or c.layer == layer)), None)
        if c is None or not by_phase:
            return cols[COIL]
        return coil_color(phases, c.phase, c.sign if sign is None else sign)
    return cols.get(face.kind, "#cccccc")


def plot_section(m: AfmModel, ax, radius: float | None = None, *, unroll: bool = True, labels: bool = True,
                 colors: dict | None = None, by_phase: bool = True, magdir: bool = True, sec=None) -> list:
    """Axial section at ``radius`` (default: mean radius), unrolled: x = r·θ [mm] along the circumference, z up.
    ``colors``: TorqueForge colour scheme; ``by_phase``: coils in their phase colour; ``labels``: phase and current
    direction in the coils; ``magdir``: magnetisation arrows; ``sec``: the section if already computed. All
    rectangles are one collection (fast to redraw while the radius is dragged); returns the artists drawn."""
    p = m.params
    r = radius or 0.5 * (float(p["R_i"]) + float(p["R_o"]))
    sec = model_section(m, r) if sec is None else sec
    k = math.pi / 180 * (r if unroll else 1.0)
    verts, faces, edges, extra = [], [], [], []
    for li, (la, ivs) in enumerate(zip(m.layers, sec, strict=True)):
        for iv in ivs:
            sign = None
            if iv.face is not None and iv.face.kind == COIL:  # the current direction of this coil side
                c = next((c for c in m.coils if c.layer == li and c.tooth == iv.face.coil), None)
                sign = c.sign * coil_side_sign(m, iv) if c is not None else None
            x0, x1 = iv.a0 * k, iv.a1 * k
            verts.append([(x0, la.z0), (x1, la.z0), (x1, la.z1), (x0, la.z1)])
            faces.append(face_color(m, iv.face, li, colors, by_phase, sign))
            edges.append("#555555" if iv.face is not None else (0, 0, 0, 0))
            if magdir and iv.face is not None and iv.face.kind == MAGNET and (iv.a1 - iv.a0) * k > 2.0:
                xm = iv.mid * k
                d = la.thickness * 0.6 * iv.face.mag
                extra.append(ax.add_artist(FancyArrow(xm, la.z0 + la.thickness / 2 - d / 2, 0, d, width=0.4,
                                                      head_width=1.6, head_length=min(1.5, abs(d) / 2),
                                                      length_includes_head=True, color="white", zorder=2)))
            if labels and iv.face is not None and iv.face.kind == COIL:
                c = next(c for c in m.coils if c.layer == li and c.tooth == iv.face.coil)
                s = coil_side_sign(m, iv) * c.sign
                extra.append(ax.text(iv.mid * k, la.z0 + la.thickness / 2,
                                     f"{PHASE_NAMES[c.phase]}{'⊙' if s > 0 else '⊗'}", ha="center", va="center",
                                     fontsize=7, zorder=3))
    coll = ax.add_collection(PolyCollection(verts, facecolors=faces, edgecolors=edges, linewidths=0.4, zorder=1),
                             autolim=False)
    ax.set_xlim(0, (360.0 if m.full else m.sector_deg) * k)
    ax.set_ylim(*m.z_range)
    ax.set_aspect("equal")
    ax.set_xlabel("r·θ [mm]" if unroll else "θ [°]")
    ax.set_ylabel("z [mm]")
    ax.set_title(f"Axial section at r = {r:.1f} mm (unrolled; ⊙ current outwards +r)", fontsize=9)
    return [coll, *extra]


def coil_parts(m: AfmModel, face, layer: int, colors: dict | None = None, by_phase: bool = True) -> list:
    """A tooth coil (a ring around its tooth) in the parts of its winding direction, coloured as the coil sides of the
    2D section: the side in the slot whose current flows outwards (+r) in the coil colour, the side flowing inwards in
    the darker colour, the end turns (beyond R_i and R_o) in between. Returns (polygon, colour, colour of the
    anti-periodic copy – currents reversed) per part."""
    from .geometry import annular_sector

    c = next((c for c in m.coils if c.layer == layer and c.tooth == face.coil), None)
    if c is None:
        col = face_color(m, face, layer, colors, by_phase)
        return [(face.poly, col, col)]
    light = to_rgb(face_color(m, face, layer, colors, by_phase, 1))
    dark = to_rgb(face_color(m, face, layer, colors, by_phase, -1))
    mid = to_hex(tuple(0.5 * (a + b) for a, b in zip(light, dark, strict=True)))
    light, dark = to_hex(light), to_hex(dark)
    p = m.params
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    centre = (face.coil + 0.5) * 360.0 / m.Q
    span = 0.5 * 360.0 / m.Q + 30.0
    from .shapes import half_cells, stator_generic

    if stator_generic(p):  # skewed teeth: the halves on either side of the (skewed) tooth centre line
        halves = half_cells(p, face.coil, span)
        slot = halves[0].union(halves[1])
    else:
        halves = [annular_sector(r_i, r_o, centre - span, centre), annular_sector(r_i, r_o, centre, centre + span)]
        slot = annular_sector(r_i, r_o, centre - span, centre + span)
    out = []
    for side, half in ((1, halves[0]), (-1, halves[1])):  # coil_side_sign
        leg = face.poly.intersection(half)
        s = side * c.sign
        for poly in _polygons(leg):
            out.append((poly, light if s > 0 else dark, dark if s > 0 else light))
    for poly in _polygons(face.poly.difference(slot)):
        out.append((poly, mid, mid))
    return out or [(face.poly, mid, mid)]


def _polygons(g) -> list:
    """The polygons (of some area) of a shapely geometry."""
    geoms = getattr(g, "geoms", [g])
    return [x for x in geoms if x.geom_type == "Polygon" and x.area > 1e-9]


def plot_layer(m: AfmModel, ax, layer: int, *, sectors: int = 1, colors: dict | None = None,
               by_phase: bool = True) -> None:
    """Front view (x-y) of one layer; ``sectors`` copies of the sector around the axis."""
    la = m.layers[layer]
    cols, _ = palette(colors)
    patches, fc = [], []
    for s in range(sectors if not m.full else 1):
        rot = s * m.sector_deg
        flip = (-1) ** s if m.antiperiodic else 1
        for f in la.faces:
            if f.kind == COIL:  # the coil sides in the colours of their current direction
                for poly, col, alt in coil_parts(m, f, layer, colors, by_phase):
                    patches.append(_poly_patch(poly, rot))
                    fc.append(alt if flip < 0 else col)
                continue
            col = face_color(m, f, layer, colors, by_phase)
            if f.kind == MAGNET and flip < 0:
                col = cols["S"] if f.mag > 0 else cols["N"]
            patches.append(_poly_patch(f.poly, rot))
            fc.append(col)
    ax.add_collection(PatchCollection(patches, facecolors=fc, edgecolors="#444444", linewidths=0.4), autolim=False)
    lim = m.r_max
    ax.set_xlim(-lim if sectors > 1 or m.full else -0.05 * lim, lim)
    ax.set_ylim(-lim if sectors > 1 or m.full else -0.05 * lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"Layer {layer}: {la.kind} (z = {la.z0:.1f} … {la.z1:.1f} mm)", fontsize=9)


RADIUS_COLOR = "#E08A2E"  # the section radius in the front views (and the marks of the solved slices)


def draw_radius(m: AfmModel, ax, r: float, solved=()) -> list:
    """The section radius ``r`` as a bold arc over the front view of a layer (orange on a white halo, visible on every
    material); ``solved``: radii of solved 2.5D slices as thin dotted arcs. Returns the
    artists."""
    import matplotlib.patheffects as pe

    ang = np.linspace(0, math.radians(m.sector_deg if not m.full else 360.0), 120)
    out = []
    for rs in solved:
        out += ax.plot(rs * np.cos(ang), rs * np.sin(ang), ":", color=RADIUS_COLOR, lw=0.9, alpha=0.9, zorder=5)
    halo = [pe.Stroke(linewidth=4.2, foreground="white", alpha=0.85), pe.Normal()]
    out += ax.plot(r * np.cos(ang), r * np.sin(ang), "-", color=RADIUS_COLOR, lw=2.2, zorder=6, path_effects=halo)
    return out


def _poly_patch(poly, rot: float, **kw) -> PathPatch:
    """Patch of a polygon with its holes (exterior counter-clockwise, holes clockwise: the holes stay empty)."""
    from shapely.geometry.polygon import orient

    poly = orient(poly, 1.0)
    verts, codes = [], []
    for ring in (poly.exterior, *poly.interiors):
        xy = _rot(np.asarray(ring.coords), rot)
        verts += xy.tolist()
        codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
    return PathPatch(Path(verts, codes), **kw)


def _rot(xy: np.ndarray, deg: float) -> np.ndarray:
    if not deg:
        return xy
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return xy @ np.array([[c, s], [-s, c]])


def overview(m: AfmModel, path: str | None = None, radius: float | None = None):
    """Figure with the unrolled section and the front views of a magnet, a shoe/coil layer."""
    import matplotlib

    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for kind in ("magnet", "coil", "shoe"):
        i = next((i for i, la in enumerate(m.layers) if la.kind == kind), None)
        if i is not None:
            picks.append(i)
    fig = plt.figure(figsize=(4 * len(picks) + 2, 8), layout="constrained")
    gs = fig.add_gridspec(2, len(picks))
    plot_section(m, fig.add_subplot(gs[0, :]), radius)
    for k, i in enumerate(picks):
        plot_layer(m, fig.add_subplot(gs[1, k]), i)
    fig.suptitle(f"{m.params['topology']} – {m.symmetry.description}")
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
