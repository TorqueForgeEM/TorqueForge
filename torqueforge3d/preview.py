"""Picture of a 3D model (matplotlib): a 3D view of the solid parts and an exact axial (r–z) section.

Drawn from the regions of the layout (no CAD kernel needed). Air is left out of the 3D view.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from torqueforge.plotting import DEFAULT_COLORS, phase_color

from .layout import AIR, Region

_MATERIAL_COLORS = {"Stator iron": "statorIron", "Rotor iron": "rotorIron", "Shaft": "shaft", "Sleeve": "wedge"}
_AIR_COLOR = "#EEF4FA"


def _magnet_north(r: Region) -> bool:
    """Magnetised outwards (radially) at the centroid of the magnet."""
    c = r.polygon.centroid
    theta = math.degrees(math.atan2(c.y, c.x))
    d = r.magdir
    if isinstance(d, str):  # FEMM formula, e.g. "theta+180"
        from torqueforge.femm.formula import evaluate

        d = evaluate(d, {"theta": theta, "x": c.x, "y": c.y, "r": math.hypot(c.x, c.y), "pi": math.pi})
    return math.cos(math.radians(float(d) - theta)) >= 0


def region_color(r: Region, flip: bool = False) -> str:
    """Colour of a region (``flip``: in the copy of an anti-periodic sector the poles and currents swap)."""
    m = r.material
    if not r.active or m == AIR:
        return _AIR_COLOR
    if m.startswith("Coil ") and len(m) > 6 and m[5] in "ABC":
        sign = 1 if m[6] == "+" else -1
        return phase_color("ABC".index(m[5]), -sign if flip else sign)
    if m.startswith("Field"):
        return DEFAULT_COLORS["rotorCoil"]
    if m == "Magnet":
        return DEFAULT_COLORS["magnetNorth" if _magnet_north(r) != flip else "magnetSouth"]
    return DEFAULT_COLORS.get(_MATERIAL_COLORS.get(m, ""), "#B8BEC6")


def _bodies(regions: list[Region]) -> list[tuple[Region, float, float]]:
    """Regions merged over consecutive slices (one prism per region of the cross-section and material)."""
    spans: dict[tuple, list] = {}
    for r in regions:
        key = (r.part, r.material, r.source, r.active, id(r.polygon))
        if key in spans:
            spans[key][1] = min(spans[key][1], r.z0)
            spans[key][2] = max(spans[key][2], r.z1)
        else:
            spans[key] = [r, r.z0, r.z1]
    return [tuple(v) for v in spans.values()]


def _rotate(poly: Polygon, deg: float) -> Polygon:
    return shapely.affinity.rotate(poly, deg, origin=(0, 0)) if deg else poly


def _walls(poly: Polygon, z0: float, z1: float) -> list[np.ndarray]:
    out = []
    for ring in (poly.exterior, *poly.interiors):
        xy = np.asarray(ring.coords)
        for (xa, ya), (xb, yb) in itertools.pairwise(xy):
            out.append(np.array([[xa, ya, z0], [xb, yb, z0], [xb, yb, z1], [xa, ya, z1]]))
    return out


def _cap(poly: Polygon, z: float) -> list[np.ndarray]:
    return [np.column_stack([np.asarray(t.exterior.coords)[:3], np.full(3, z)])
            for t in shapely.constrained_delaunay_triangles(poly).geoms]


def section_angle(model3d) -> float:
    """Angle [deg] of the axial section: through the first magnet (or field coil / iron pole), else mid-sector."""
    for kind in ("Magnet", "Field"):
        for r in model3d.layout.regions2d:
            if r.material.startswith(kind):
                c = r.polygon.centroid
                return math.degrees(math.atan2(c.y, c.x))
    return model3d.layout.sector_deg / 2


def axial_section(model3d, angle_deg: float) -> list[tuple[Region, float, float, float, float]]:
    """Rectangles (region, r0, r1, z0, z1) of the meridional section at ``angle_deg``."""
    r_max = 2 * max(math.hypot(*p) for p in model3d.model2d.sketch.nodes)
    t = math.radians(angle_deg)
    ray = LineString([(0, 0), (r_max * math.cos(t), r_max * math.sin(t))])
    out = []
    for r, z0, z1 in _bodies(model3d.regions):
        cut = r.polygon.intersection(ray)
        for seg in getattr(cut, "geoms", [cut]):
            if isinstance(seg, LineString) and seg.length > 1e-9:
                rs = [math.hypot(*p) for p in seg.coords]
                out.append((r, min(rs), max(rs), z0, z1))
    return out


def plot_model(model3d, path: str | None = None, *, sectors: int | str = 1, section_deg: float | None = None,
               dpi: int = 150, elev: float = 22.0, azim: float = -55.0):
    """3D view (left) and axial section (right) of a model.

    sectors: how many copies of the modelled sector to draw in the 3D view (``"all"``: the whole machine).
    section_deg: angle of the axial section (default: through a magnet / field pole, else mid-sector).
    Returns the figure; saved to ``path`` if given.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba_array
    from matplotlib.patches import Patch, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    sym = model3d.model2d.symmetry
    n_copies = sym.repeats if sectors == "all" else max(1, min(int(sectors), sym.repeats))
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    # Only what is visible from above is drawn (matplotlib sorts whole polygons, inner walls would show through):
    # the top face of every solid body and the outer walls of each part (union of its solid bodies).
    polys, colors = [], []
    legend: dict[str, str] = {}
    solid = [(r, z0, z1) for r, z0, z1 in _bodies(model3d.regions) if r.active and r.material != AIR]
    wall_color = {"stator": DEFAULT_COLORS["statorIron"], "rotor": DEFAULT_COLORS["rotorIron"]}
    for k in range(n_copies):
        flip = sym.kind == "antiperiodic" and k % 2 == 1
        rot = k * sym.angle_deg
        for r, _z0, z1 in solid:
            c = region_color(r, flip)
            ps = _cap(_rotate(r.polygon, rot), z1)
            polys += ps
            colors += [c] * len(ps)
            name = r.material if r.material != "Magnet" else \
                f"Magnet ({'N' if c == DEFAULT_COLORS['magnetNorth'] else 'S'})"
            legend.setdefault(name, c)
        spans: dict[tuple, list] = {}
        for r, z0, z1 in solid:
            spans.setdefault((r.part, z0, z1), []).append(_rotate(r.polygon, rot))
        for (part, z0, z1), parts in spans.items():
            for poly in getattr(u := unary_union(parts), "geoms", [u]):
                ps = _walls(poly, z0, z1)
                polys += ps
                colors += [wall_color.get(part, "#B8BEC6")] * len(ps)
    rgba = to_rgba_array(colors)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=rgba, edgecolors=rgba, linewidths=0.0, shade=True))
    pts = np.concatenate(polys)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.set_title("3D model" + ("" if n_copies == sym.repeats else f" ({n_copies} of {sym.repeats} sectors)"))
    ax.legend(handles=[Patch(color=c, label=m) for m, c in legend.items()], loc="upper left", fontsize=8,
              bbox_to_anchor=(0.0, 1.0))

    # axial section
    ang = section_deg if section_deg is not None else section_angle(model3d)
    bx = fig.add_subplot(1, 2, 2)
    for r, r0, r1, z0, z1 in axial_section(model3d, ang):
        bx.add_patch(Rectangle((z0, r0), z1 - z0, r1 - r0, facecolor=region_color(r), edgecolor="#555555",
                               linewidth=0.3))
    ax_l = model3d.axial
    s0, s1 = ax_l.part_range("stator")
    q0, q1 = ax_l.part_range("rotor")
    for z, style in ((s0, "--"), (s1, "--"), (q0, ":"), (q1, ":")):
        bx.axvline(z, color="#333333", linestyle=style, linewidth=0.8)
    d0, d1 = ax_l.domain
    r_top = max(r1 for _, _, r1, _, _ in axial_section(model3d, ang))
    bx.set_xlim(d0, d1)
    bx.set_ylim(0, r_top * 1.02)
    bx.set_xlabel("z [mm]")
    bx.set_ylabel("r [mm]")
    lo_o, hi_o = ax_l.overhang
    bx.set_title(f"Axial section at {ang:.1f}° – stator {ax_l.stator_length:g} mm (--), rotor {ax_l.rotor_length:g} mm "
                 f"(··), overhang {lo_o:g} / {hi_o:g} mm", fontsize=10)
    bx.set_aspect("equal")
    fig.suptitle(f"{sym.description}", fontsize=10)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
    return fig
