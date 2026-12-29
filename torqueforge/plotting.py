"""Matplotlib rendering of a machine cross-section (port of ``plot_machine_geometry``)."""

from __future__ import annotations

import itertools
import math

import numpy as np
from matplotlib import rcParams
from matplotlib.axes import Axes
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from .geometry.machine import Machine
from .geometry.shapes import regions


def _rgb(*c: float) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(round(v * 255) for v in c))


# (key, label shown in the colour editor)
COLOR_KEYS: tuple[tuple[str, str], ...] = (
    ("statorIron", "Stator Core"),
    ("rotorIron", "Rotor Core"),
    ("statorCoil", "Stator Windings"),
    ("phaseA", "Phase A Coils"),
    ("phaseB", "Phase B Coils"),
    ("phaseC", "Phase C Coils"),
    ("rotorCoil", "Rotor Coils (EESM)"),
    ("magnetNorth", "Magnets North (N)"),
    ("magnetSouth", "Magnets South (S)"),
    ("barrier", "Flux Barriers"),
    ("shaft", "Rotor Shaft"),
    ("wedge", "Slot Wedges"),
    ("separator", "Separators (EESM)"),
    ("air", "Air Gap / Regions"),
)

_PRESET_ORDER = ("statorIron", "rotorIron", "shaft", "statorCoil", "rotorCoil", "wedge",
                 "separator", "air", "barrier", "magnetNorth", "magnetSouth")


def _preset(*rgb: tuple[float, float, float]) -> dict[str, str]:
    return {k: _rgb(*c) for k, c in zip(_PRESET_ORDER, rgb, strict=True)}


# Phase colours: (positive, negative) per phase A, B, C
PHASE_COLORS = (("#F2A04A", "#B45F12"), ("#A98BD6", "#7556A8"), ("#5DB4C9", "#2B7F96"))
PHASE_LINES = ("#D9760C", "#7A4FC0", "#1585A0")  # the phases as curves and thin lines (stronger than the areas)
# coils coloured by phase: colour of the positive coil sides, the negative ones are darker (``negative_color``)
PHASE_DEFAULTS = {f"phase{p}": PHASE_COLORS[i][0] for i, p in enumerate("ABC")}

COLOR_PRESETS: dict[str, dict[str, str]] = {
    "Default (Standard)": dict(zip(_PRESET_ORDER, (
        "#D3DAE3", "#AFBAC8", "#EEF1F5", "#D9853B", "#E8A24F", "#8FB79A", "#E9C46A", "#F4F7FA", "#FFFFFF", "#D64545",
        "#3E9B5B"), strict=True)),
    "CAD Blueprint": _preset(
        (0.25, 0.35, 0.50), (0.20, 0.28, 0.42), (0.60, 0.70, 0.80), (0.95, 0.65, 0.15), (1.00, 0.80, 0.30),
        (0.20, 0.70, 0.60), (0.85, 0.75, 0.30), (0.85, 0.92, 0.98), (0.90, 0.95, 1.00), (0.90, 0.25, 0.30),
        (0.15, 0.80, 0.50)),
    "High Contrast": _preset(
        (0.50, 0.50, 0.50), (0.35, 0.35, 0.35), (0.85, 0.85, 0.85), (0.85, 0.15, 0.05), (1.00, 0.50, 0.00),
        (0.10, 0.55, 0.20), (1.00, 0.85, 0.00), (0.75, 0.90, 1.00), (1.00, 1.00, 1.00), (0.90, 0.00, 0.00),
        (0.00, 0.65, 0.20)),
    "Pastel / Modern": _preset(
        (0.82, 0.85, 0.90), (0.75, 0.78, 0.85), (0.90, 0.92, 0.95), (0.94, 0.68, 0.56), (0.98, 0.80, 0.55),
        (0.65, 0.82, 0.70), (0.98, 0.90, 0.60), (0.90, 0.96, 1.00), (1.00, 1.00, 1.00), (0.94, 0.55, 0.55),
        (0.55, 0.85, 0.65)),
    "Monochrome": _preset(
        (0.75, 0.75, 0.75), (0.60, 0.60, 0.60), (0.90, 0.90, 0.90), (0.40, 0.40, 0.40), (0.50, 0.50, 0.50),
        (0.30, 0.30, 0.30), (0.80, 0.80, 0.80), (0.95, 0.95, 0.95), (1.00, 1.00, 1.00), (0.35, 0.35, 0.35),
        (0.65, 0.65, 0.65)),
}
COLOR_PRESETS = {name: preset | PHASE_DEFAULTS for name, preset in COLOR_PRESETS.items()}
DEFAULT_COLORS = COLOR_PRESETS["Default (Standard)"]
# the standard colours of earlier versions: a project that stores them gets the current ones
FORMER_DEFAULTS = {"statorIron": "#CCD4DB", "rotorIron": "#ADBAC7", "shaft": "#EDF2F7", "statorCoil": "#D16B1F",
                   "rotorCoil": "#EB942E", "wedge": "#52A659", "separator": "#F2C240", "air": "#E0F0FA",
                   "magnetNorth": "#D93333", "magnetSouth": "#33BF40", "phaseA": "#F97316", "phaseB": "#D946EF",
                   "phaseC": "#06B6D4"}


def geometry_path(geom) -> Path | None:
    """Matplotlib path for a (multi)polygon, holes included."""
    verts, codes = [], []
    for poly in regions(geom):
        poly: Polygon = orient(poly, 1.0)
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)
            verts.append(xy)
            codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
    if not verts:
        return None
    return Path(np.concatenate(verts), codes)


def _draw(ax: Axes, geom, face: str, edge, alpha: float = 1.0, **kw) -> PathPatch | None:
    path = geometry_path(geom)
    if path is None:
        return None
    patch = PathPatch(path, facecolor=face, edgecolor=edge, alpha=alpha, linewidth=0.6, **kw)
    ax.add_patch(patch)
    return patch


def phase_color(phase: int, sign: int) -> str:
    return PHASE_COLORS[phase][0 if sign > 0 else 1]


def negative_color(color: str) -> str:
    """Darker shade of a phase colour for the negative coil sides (the default colours keep their pair)."""
    for pos, neg in PHASE_COLORS:
        if color.upper() == pos.upper():
            return neg
    r, g, b = (int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02X}{:02X}{:02X}".format(*(round(v * 0.75) for v in (r, g, b)))


def _ink(face) -> str:
    """Dark or white text, whichever is easier to read on ``face``."""
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(face)
    return "#16202E" if 0.299 * r + 0.587 * g + 0.114 * b > 0.56 else "white"


def _draw_phase_coils(ax: Axes, machine: Machine, legend: list, show_labels: bool, colors: dict) -> None:
    """Colour every stator coil side by phase/direction (``colors``: phaseA/B/C); label it if there is room."""
    seen = {}
    assignment = machine.coil_assignment()
    label_text = show_labels and len({a["slot"] for a in assignment}) <= 24
    for cs, a in zip(machine.coil_sides, assignment, strict=True):
        phase = "ABC".index(a["phase"])
        face = colors.get(f"phase{a['phase']}", PHASE_COLORS[phase][0])
        patch = _draw(ax, cs["geometry"], face if a["sign"] > 0 else negative_color(face), "#4A5668")
        if patch is not None and a["label"] not in seen:
            seen[a["label"]] = patch
        if label_text:
            x, y = a["point"]
            ax.text(x, y, a["label"].replace("-", "−"), ha="center", va="center", fontsize=7,
                    color=_ink(patch.get_facecolor() if patch is not None else face), fontweight="bold")
    for ph in "ABC":  # (one entry per phase: the darker sides carry the current back)
        side = next((seen[lbl] for lbl in (f"{ph}+", f"{ph}-", ph) if lbl in seen), None)
        if side is not None:
            legend.append((side, f"Phase {ph}"))


def bottom_legend(ax: Axes, handles, labels, fontsize: float = 9):
    """The components as one quiet row below the drawing (two or more rows where the figure is too narrow)."""
    from matplotlib.patches import Patch

    width = ax.figure.get_figwidth() * 72.0
    need = sum(len(s) * 0.5 * fontsize + 2.75 * fontsize for s in labels)
    rows = max(1, math.ceil(need / max(width - 24.0, 60.0)))
    swatch = [Patch(facecolor=h.get_facecolor(), edgecolor="#8893A5", linewidth=0.7) if hasattr(h, "get_facecolor")
              and hasattr(h, "get_hatch") else h for h in handles]
    leg = ax.legend(swatch, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), bbox_transform=_below(ax),
                    ncols=math.ceil(len(labels) / rows), frameon=False, fontsize=fontsize, handlelength=0.95,
                    handleheight=0.95, handletextpad=0.55, columnspacing=1.2, borderaxespad=0.0)
    leg._tf_bottom = (handles, labels, fontsize)
    return leg


def _below(ax: Axes):
    """The axes box, moved down below the tick labels and the x label."""
    from matplotlib.transforms import ScaledTranslation

    return ax.transAxes + ScaledTranslation(0.0, -38.0 / 72.0, ax.figure.dpi_scale_trans)


def refit_bottom_legends(fig) -> None:
    """The rows of :func:`bottom_legend` for the present width of the figure, and the place of a cross-section in it
    (called before it is drawn): fixed margins for the tick labels, the units and the legend – the constrained layout
    underestimates them for axes of equal scale."""
    for ax in fig.axes:
        leg = ax.get_legend()
        spec = getattr(leg, "_tf_bottom", None)
        if spec is not None and getattr(leg, "_tf_width", None) != fig.get_figwidth():
            bottom_legend(ax, *spec)._tf_width = fig.get_figwidth()
    if len(fig.axes) == 1 and getattr(fig.axes[0], "_tf_section", None) is fig.axes[0].title:
        ax = fig.axes[0]
        w, h = (72.0 * v for v in fig.get_size_inches())
        leg = ax.get_legend()
        rows = 0 if leg is None else math.ceil(len(leg.get_texts()) / max(leg._ncols, 1))
        left, right, top, bottom = 34.0, 12.0, 22.0, 32.0 + (16.0 + 14.0 * rows if rows else 0.0)
        if w > left + right + 40 and h > top + bottom + 40:
            fig.set_layout_engine("none")
            ax.set_position([left / w, bottom / h, 1 - (left + right) / w, 1 - (top + bottom) / h])


def _points(region_points: dict):
    for v in region_points.values():
        for xy in (v if isinstance(v, list) else [v]):
            if not any(math.isnan(c) for c in xy):
                yield xy


def magnet_layout(machine: Machine) -> tuple[list, list[tuple[float, float, float, float]]]:
    """Magnets as drawn: ``(halves, arrows)`` (see :func:`magnet_parts`)."""
    _, halves, arrows = magnet_parts(machine)
    return halves, arrows


def magnet_parts(machine: Machine) -> tuple[list, list, list[tuple[float, float, float, float]]]:
    """Magnets as drawn: ``(magnets, halves, arrows)`` – ``magnets`` the outlines of the single magnets / segments.

    Every magnet (every segment of a segmented magnet: Halbach, arc segments) is split in the middle of its
    magnetisation lines into the half its north pole lies in (``(polygon, True)``, drawn red) and the south half
    (``(polygon, False)``, green): the split runs across the magnetisation – across the thickness of a radially or
    parallel magnetised magnet, through the middle of a spoke, diagonally through a Halbach segment magnetised
    at 45°. Interior magnets the rotor builders deliver as two halves (pole face / core face) are first joined
    into one magnet. Arrows: ``(x, y, direction [deg], length [mm])``, S -> N inside the magnet, one per magnet
    or segment; directions from the rotor builder where given, else the rule of the FEMM model (perpendicular to
    the magnet's long side, into its pole for north poles; arc magnets along the pole axis).
    """
    import math

    from shapely.geometry import Point
    from shapely.ops import unary_union

    from .femm.model import _magnet_direction, _pole_of

    r = machine.rotor
    keyed = [g for g in (r.get("magnets_north"), r.get("magnets_south")) if g is not None and not g.is_empty]
    if not keyed:
        return [], [], []
    dirs = machine.rotor_para.get("magnet_dirs", []) or []
    pitch = math.pi / machine.params["Zp"]
    arc_magnets = machine.type_id in ("spmsm", "double_spmsm")  # plain arc magnets of the inner rotor
    radial_mag = machine.params.get("magnetization") == "radial"

    def spread(angles) -> float:
        ref = angles[0]
        return max(abs((a - ref + 180.0) % 360.0 - 180.0) for a in angles)

    units, halves, arrows = [], [], []
    frames = _magnet_frames(machine)

    def add(piece, ang: float, radial: bool = False) -> None:
        units.append(piece)
        whole = next((f for pt, *f in frames if piece.buffer(0.05).contains(Point(pt))), None)
        north, south = split_magnet(piece, ang, radial, whole=whole)
        halves.extend([(q, True) for q in regions(north) if q.area > 1e-4]
                      + [(q, False) for q in regions(south) if q.area > 1e-4])

    for piece in regions(unary_union(keyed)):
        if piece.area < 0.05:
            continue
        centre = _middle(piece)
        thick = 2 * piece.area / max(piece.length, 1e-9)
        length = min(8.0, max(2.0, 1.3 * thick))
        inside = [(pt, float(ang)) for pt, ang in dirs if piece.buffer(0.05).contains(Point(pt))]
        if len(inside) > 1 and spread([a for _, a in inside]) > 15.0:  # segments with their own directions
            # the segments themselves: the builders keep neighbouring segments under different keys
            segs = [q for g in keyed for q in regions(g.intersection(piece)) if q.area > 0.01]
            law = _magdir_law(machine, piece)
            seg_len = min(length, max(2.0, 0.8 * math.sqrt(piece.area / len(inside))))
            for seg in segs:
                c = _middle(seg)
                if law is not None:  # ideal Halbach: the direction at the segment centre
                    c_, th_c, off = law
                    deg = math.degrees(math.atan2(c.y, c.x))
                    add(seg, deg + c_ * (deg - th_c) + off)
                    continue
                grown = seg.buffer(0.05)
                own = [a for pt, a in inside if grown.contains(Point(pt))]
                if own:
                    add(seg, own[0])
                    arrows.append((c.x, c.y, own[0], seg_len))
            if law is not None:  # the direction turns continuously – arrows at the segment centres and in between
                c_, th_c, off = law
                pts = sorted((math.atan2(pt[1], pt[0]), math.hypot(pt[0], pt[1])) for pt, _ in inside)
                gaps = [b[0] - a[0] for a, b in itertools.pairwise(pts)]
                step = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
                extra_pts = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in itertools.pairwise(pts)
                             if 0 < b[0] - a[0] < 1.5 * step]
                for th, rr in pts + extra_pts:
                    deg = math.degrees(th)
                    arrows.append((rr * math.cos(th), rr * math.sin(th), deg + c_ * (deg - th_c) + off,
                                   0.8 * seg_len))
            continue
        radial = False
        if inside:
            ang = inside[0][1]
        elif arc_magnets:  # on the pole axis, radial
            k, _ = _pole_of(piece, pitch)
            axis = math.atan2(piece.centroid.y, piece.centroid.x)
            rr = math.hypot(centre.x, centre.y)
            centre = Point(rr * math.cos(axis), rr * math.sin(axis))
            ang = math.degrees(axis) + (0.0 if k % 2 == 0 else 180.0)
            radial = radial_mag
        else:
            ang = _magnet_direction(piece, pitch)
        arrows.append((centre.x, centre.y, ang, length))
        add(piece, ang, radial)
    return units, halves, arrows


def _clip(piece, ring):
    """``piece`` inside the polygon ``ring``, without zero-width spikes."""
    import shapely
    from shapely.geometry import Polygon as ShPolygon

    cut = piece.intersection(shapely.make_valid(ShPolygon(ring)))
    return shapely.union_all([q.buffer(0) for q in regions(cut)]) if not cut.is_empty else cut


def arc_frame(piece):
    """``(θ_c, r_min, r_max, Δθ)`` if ``piece`` is a ring segment (bounded by two concentric arcs and two radial
    lines: surface magnets, Halbach segments), else None."""
    xy = np.asarray(piece.exterior.coords)
    c = piece.centroid
    th_c = math.atan2(c.y, c.x)
    th = (np.arctan2(xy[:, 1], xy[:, 0]) - th_c + math.pi) % (2 * math.pi) - math.pi
    r = np.hypot(xy[:, 0], xy[:, 1])
    lo, hi, r0, r1 = float(th.min()), float(th.max()), float(r.min()), float(r.max())
    if hi - lo >= math.pi or r0 <= 0 or piece.interiors or len(xy) < 8:  # a quadrilateral (bar magnet) is no arc
        return None
    sector = 0.5 * (r1**2 - r0**2) * (hi - lo)
    if abs(piece.area - sector) > 0.01 * sector:
        return None
    return th_c + (lo + hi) / 2, r0, r1, hi - lo


def _split_arc(piece, ang_deg: float, th_m: float, r0: float, r1: float, dth: float):
    """Split of a ring segment through its middle, perpendicular to the magnetisation in the unrolled segment
    (x along the arc at the mid radius, y radial): radial magnetisation – the mid-thickness arc, tangential – the
    radial line through the middle, in between – the diagonal."""
    import shapely
    from shapely.geometry import Polygon as ShPolygon

    r_m = (r0 + r1) / 2
    phi = math.radians(ang_deg) - th_m  # magnetisation relative to the radial direction at the middle
    d = np.array([math.sin(phi), math.cos(phi)])
    X, Y = r_m * dth / 2 + 1.0, min((r1 - r0) / 2 + 1.0, 0.99 * r_m)
    t = np.array([-d[1], d[0]])
    far = 4 * (X + Y)
    box = ShPolygon([(-X, -Y), (X, -Y), (X, Y), (-X, Y)])

    def back(g):
        out = []
        for q in regions(shapely.segmentize(g, 0.2)):
            uv = np.asarray(q.exterior.coords)
            th, rr = th_m + uv[:, 0] / r_m, r_m + uv[:, 1]
            out.append(ShPolygon(np.column_stack([rr * np.cos(th), rr * np.sin(th)])))
        return shapely.union_all(out) if out else ShPolygon()

    halves = []
    for sign in (1, -1):
        half = ShPolygon([tuple(far * t), tuple(far * t + sign * far * d), tuple(-far * t + sign * far * d),
                          tuple(-far * t)])
        halves.append(_clip(piece, list(back(box.intersection(half)).exterior.coords)))
    return halves[0], halves[1]


def _magnet_frames(machine: Machine) -> list:
    """``(point, middle [deg], arc [deg])`` of the Halbach segments (both rotors of a double rotor)."""
    para = machine.rotor_para
    out = list(para.get("magnet_frames", []))
    for sub in ("inner", "outer"):
        out += para.get(sub, {}).get("magnet_frames", []) if isinstance(para.get(sub), dict) else []
    return out


def split_magnet(piece, ang_deg: float, radial: bool = False, n: int = 64, whole: tuple | None = None):
    """``(north half, south half)`` of a magnet magnetised along ``ang_deg`` (uniformly, parallel lines) or, with
    ``radial``, along the rays from the machine centre (``ang_deg`` then only says outwards or inwards): every
    magnetisation line through the magnet is cut in the middle of its chord; the part on the side the
    magnetisation points to is the north half."""
    from shapely import affinity
    from shapely.geometry import LineString
    from shapely.geometry import Polygon as ShPolygon

    arc = arc_frame(piece)
    if arc is not None and whole is not None:  # a segment cut at the sector edge: split at the whole one's middle
        arc = (math.radians(whole[0]), arc[1], arc[2], math.radians(whole[1]))
    if arc is not None:  # ring segment (surface magnets, Halbach segments): straight split in the unrolled arc
        return _split_arc(piece, ang_deg, *arc)
    if radial:
        c = piece.centroid
        th_c = math.atan2(c.y, c.x)
        xy = np.asarray(piece.exterior.coords)
        th = (np.arctan2(xy[:, 1], xy[:, 0]) - th_c + math.pi) % (2 * math.pi) - math.pi
        r_far = 4 * float(np.hypot(xy[:, 0], xy[:, 1]).max()) + 1.0
        lo, hi = float(th.min()), float(th.max())
        mids = []
        for t in np.linspace(lo, hi, n)[1:-1]:
            u = (math.cos(th_c + t), math.sin(th_c + t))
            cut = piece.intersection(LineString([(0.0, 0.0), (r_far * u[0], r_far * u[1])]))
            if cut.is_empty or cut.length <= 0:
                continue
            ds = [math.hypot(*q) for g in getattr(cut, "geoms", [cut]) for q in g.coords]
            mids.append((float(t), (min(ds) + max(ds)) / 2))
        if len(mids) < 2:
            return piece, ShPolygon()
        mids = [(lo - 0.01, mids[0][1]), *mids, (hi + 0.01, mids[-1][1])]
        curve = [(rm * math.cos(th_c + t), rm * math.sin(th_c + t)) for t, rm in mids]
        outer = _clip(piece, curve + [(r_far * math.cos(th_c + t), r_far * math.sin(th_c + t)) for t, _ in reversed(mids)])
        inner = _clip(piece, curve + [(0.0, 0.0)])
        outwards = math.cos(math.radians(ang_deg) - th_c) > 0
        return (outer, inner) if outwards else (inner, outer)
    # parallel: the magnetisation along +x in a turned frame, the chords along x
    turned = affinity.rotate(piece, -ang_deg, origin=(0.0, 0.0))
    x0, y0, x1, y1 = turned.bounds
    mids = []
    for y in np.linspace(y0, y1, n)[1:-1]:
        cut = turned.intersection(LineString([(x0 - 1.0, y), (x1 + 1.0, y)]))
        if cut.is_empty or cut.length <= 0:
            continue
        bx0, _, bx1, _ = cut.bounds
        mids.append(((bx0 + bx1) / 2, float(y)))
    if len(mids) < 2:
        return piece, ShPolygon()
    far = (x1 - x0) + 1.0
    curve = [(mids[0][0], y0 - 1.0), *mids, (mids[-1][0], y1 + 1.0)]
    north = _clip(turned, curve + [(x1 + far, y1 + 1.0), (x1 + far, y0 - 1.0)])
    south = _clip(turned, curve + [(x0 - far, y1 + 1.0), (x0 - far, y0 - 1.0)])
    return (affinity.rotate(north, ang_deg, origin=(0.0, 0.0)), affinity.rotate(south, ang_deg, origin=(0.0, 0.0)))


def field_coil_signs(machine: Machine) -> list[tuple[float, float, int]]:
    """Field coil sides with their current direction ``(x, y, ±1)`` (+: current out of the plane), by the rule
    of the FEMM model: the counter-clockwise side of a north pole carries +J (same for an outer rotor)."""
    import math

    from shapely import affinity
    from shapely.ops import unary_union

    from .femm.model import _pole_of
    from .geometry.shapes import interior_point, regions

    r = machine.rotor
    coils = [r[k] for k in ("coil_left", "coil_right", "coil") if k in r and not r[k].is_empty]
    if not coils:
        return []
    pitch = math.pi / machine.params["Zp"]
    rot = float(machine.view.get("rotate_rotor_deg", 0.0))
    out = []
    for piece in regions(unary_union(coils)):
        if piece.area < 0.05:
            continue
        k, offset = _pole_of(affinity.rotate(piece, -rot, origin=(0.0, 0.0)), pitch)  # as modelled: rotor at 0°
        sign = (1 if offset > 0 else -1) * (1 if k % 2 == 0 else -1)
        x, y = interior_point(piece)
        out.append((float(x), float(y), sign))
    return out


def _middle(piece):
    """Middle of a magnet for its arrow: the centroid when it lies inside (rectangles, thick arcs), else (thin
    arcs) the middle of the piece along the ray from the machine centre through the centroid."""
    import math

    from shapely.geometry import LineString
    from shapely.ops import polylabel

    c = piece.centroid
    if piece.buffer(-0.05).contains(c):
        return c
    r = math.hypot(c.x, c.y)
    if r > 1e-9:
        far = 4 * max(abs(v) for v in piece.bounds) / r
        cut = piece.intersection(LineString([(0.0, 0.0), (c.x * far, c.y * far)]))
        if not cut.is_empty and cut.length > 0:
            segs = getattr(cut, "geoms", [cut])
            seg = max(segs, key=lambda g: g.length)
            return seg.interpolate(0.5, normalized=True)
    try:
        return polylabel(piece, tolerance=0.02)
    except Exception:  # noqa: BLE001 – degenerate piece
        return piece.representative_point()


def _magdir_law(machine: Machine, piece):
    """``(c, θ_c, offset)`` of an ideal Halbach array the magnet piece belongs to (θ_M = θ + c·(θ − θ_c) +
    offset, degrees), else None. Double rotor: the law of the inner or the outer rotor."""
    import math

    para = machine.rotor_para
    if "inner" in para or "outer" in para:  # double rotor
        outer = math.hypot(piece.centroid.x, piece.centroid.y) > machine.params.get("R_out", math.inf)
        para = para.get("outer" if outer else "inner", {})
    return para.get("magdir_law")


def magnet_arrows(machine: Machine) -> list[tuple[float, float, float, float]]:
    """Magnetisation arrows ``(x, y, direction [deg], length [mm])`` (see :func:`magnet_layout`)."""
    return magnet_layout(machine)[1]


def draw_magnet_arrows(ax: Axes, machine: Machine, arrows=None) -> None:
    """White arrows with a dark outline in the magnetisation direction (S -> N inside the magnet)."""
    import math

    import matplotlib.patheffects as pe

    for x, y, ang, length in (magnet_arrows(machine) if arrows is None else arrows):
        dx, dy = length * math.cos(math.radians(ang)), length * math.sin(math.radians(ang))
        ax.annotate("", xy=(x + dx / 2, y + dy / 2), xytext=(x - dx / 2, y - dy / 2), zorder=6,
                    arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.5, "mutation_scale": 9,
                                "shrinkA": 0, "shrinkB": 0,
                                "path_effects": [pe.withStroke(linewidth=2.2, foreground="#1F293766")]})


def plot_machine(
    machine: Machine,
    ax: Axes,
    *,
    colors: dict[str, str] | None = None,
    show_region_points: bool = False,
    show_air: bool = True,
    show_shaft: bool = True,
    show_legend: bool = True,
    show_grid: bool = False,
    color_by_phase: bool = True,
    show_phase_labels: bool = True,
    show_magnetisation: bool = True,
    show_stator: bool = True,
    show_rotor: bool = True,
) -> None:
    """Cross-section of ``machine``; ``show_stator`` / ``show_rotor`` False hide that part (with its air)."""
    c = {**DEFAULT_COLORS, **(colors or {})}
    ax.clear()
    legend: list[tuple[PathPatch, str]] = []

    def add(geom, face, edge, label=None, alpha=1.0, **kw):
        patch = _draw(ax, geom, face, edge, alpha, **kw)
        if patch is not None and label:
            legend.append((patch, label))

    r, s = machine.rotor, machine.stator
    g = lambda d, k: d.get(k, Polygon())

    # Rotor
    arrows = None
    if show_rotor:
        if show_shaft:
            add(g(r, "shaft"), c["shaft"], "#666666", "Shaft")
            if show_air:  # the bore of a hollow shaft: air
                add(g(r, "bore"), c["air"], "#666666", "Shaft Bore (air)", alpha=0.5)
        add(g(r, "iron"), c["rotorIron"], "#4D4D4D", "Rotor")
        magnets, halves, arrows = magnet_parts(machine)
        labels = {True: "Magnet N", False: "Magnet S"}
        for piece, north in sorted(halves, key=lambda h: not h[1]):  # every magnet split into its N and S half
            add(piece, c["magnetNorth"] if north else c["magnetSouth"], "none", labels.pop(north, None))
        for piece in magnets:  # outline of every magnet / segment
            add(piece, "none", "#3F1D1D")
        if "coil_left" in r:
            add(g(r, "coil_left"), c["rotorCoil"], "#80331A", "Rotor Coils (F+ / F−)")
            add(g(r, "coil_right"), c["rotorCoil"], "#80331A")
        else:
            add(g(r, "coil"), c["rotorCoil"], "#80331A", "Rotor Coils (F+ / F−)")
        if show_phase_labels:
            for x, y, sign in field_coil_signs(machine):
                ax.text(x, y, "F+" if sign > 0 else "F−", ha="center", va="center", fontsize=7, color="white",
                        fontweight="bold", zorder=5)
        add(g(r, "wedge"), c["wedge"], "#336633", "Rotor Wedges")
        add(g(r, "separator_left"), c["separator"], "#99801A", "Separators")
        add(g(r, "separator_right"), c["separator"], "#99801A")
        add(g(r, "barriers"), c["barrier"], "#595959", None if magnets else "Flux Barriers")
        add(g(r, "sleeve"), c.get("sleeve", "#64748B"), "#334155", "Rotor Sleeve")
        if show_air:
            add(g(r, "inter_magnet_air"), c["air"], "none", alpha=0.5)
            add(g(r, "air"), c["air"], "none", alpha=0.5)

    # Stator
    if show_stator:
        add(g(s, "iron"), c["statorIron"], "#4D4D4D", "Stator")
        add(g(s, "wedge"), c["wedge"], "#336633", "Slot Wedge")
        if machine.winding is not None and color_by_phase:
            _draw_phase_coils(ax, machine, legend, show_phase_labels, c)
        else:
            add(g(s, "coil_left"), c["statorCoil"], "#80331A", "Stator Coils")
            add(g(s, "coil_right"), c["statorCoil"], "#80331A")
        if show_air:
            add(g(s, "slot_air"), c["air"], "none", alpha=0.6)
    if show_air and (show_stator or show_rotor):
        add(machine.airgap, c["air"], "#99B3E6", alpha=0.4, linestyle="--")

    if show_region_points:
        for x, y in _points(machine.rotor_para.get("region_points", {}) if show_rotor else {}):
            ax.plot(x, y, "r*", markersize=6)
        for x, y in _points(machine.stator_para.get("region_points", {}) if show_stator else {}):
            ax.plot(x, y, "bo", markersize=4, markerfacecolor="none")

    ax.set_aspect("equal")
    ax.margins(0.02)
    ax.autoscale_view()
    ax._tf_section = ax.title  # (a cross-section: :func:`refit_bottom_legends`; ax.clear() makes a new title)
    ax.set_xlabel("x [mm]")
    muted = rcParams["xtick.color"]
    ax.set_ylabel("y [mm]")
    ax.yaxis.label.set_visible(False)  # (upright above its axis instead)
    ax.annotate("y [mm]", (0.0, 1.0), xytext=(-24, 9), xycoords="axes fraction", textcoords="offset points",
                ha="left", va="bottom", fontsize=ax.yaxis.label.get_fontsize(), color=muted)
    ax.xaxis.label.set_color(muted)
    ax.grid(show_grid)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if show_magnetisation and show_rotor:
        draw_magnet_arrows(ax, machine, arrows)
    if show_legend and legend:
        order = ("Shaft", "Shaft Bore (air)", "Rotor", "Stator", "Slot Wedge")
        legend.sort(key=lambda e: order.index(e[1]) if e[1] in order else len(order))
        bottom_legend(ax, *zip(*legend))
