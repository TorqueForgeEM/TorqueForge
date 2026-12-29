"""Pictures of a TFM model (matplotlib): one pole pair in 3D, r-z sections, the cylinder surfaces of the layers.

``overview(p, path)`` – for comparing a parameter set with a drawing (e.g. Fig. 1 of the reference paper): the pole pair
in 3D (cores grey, coil copper, magnets red / green by direction), the r-z sections through the centre of the U-core
(claw +z) and of the I-core (claw −z), and the unrolled stator surface at the air gap with the magnets.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import COIL, MAGNET, RIRON, SIRON, TfmModel, build_tfm
from .params import claw_dims, claw_like

COLORS = {SIRON: "#9a9a9a", RIRON: "#7d7d7d", COIL: "#b5651d", "mag+": "#c0392b", "mag-": "#27ae60"}


def _color(f) -> str:
    if f.kind == MAGNET:
        return COLORS["mag+" if f.mag > 0 else "mag-"]
    return COLORS.get(f.kind, "#dddddd")


def _xyz(m: TfmModel, u, z, r):
    th = np.asarray(u) / m.r_g
    return np.column_stack([r * np.cos(th), r * np.sin(th), np.asarray(z)])


def solids(m: TfmModel, n_arc: int = 6):
    """Surface quads of every face of every layer as 3D polygons with their colour: [(verts (k, 3), colour), ...]."""
    out = []
    for li, la in enumerate(m.layers):
        for f in la.faces:
            ring = np.asarray(f.poly.exterior.coords)[:-1]
            # refine long u-edges so that the arcs look round
            pts = []
            for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                k = max(1, int(abs(b[0] - a[0]) / (m.tau / n_arc)))
                for t in np.arange(k) / k:
                    pts.append(a + (b - a) * t)
            pts = np.array(pts)
            col = _color(f)

            def at(uz, r, li=li):  # the radial profiles (chamfers, cut-outs, parallel-sided cores)
                uz = np.asarray(uz, float)
                u, z = m.physical(uz[:, 0], uz[:, 1], r, {li})
                return _xyz(m, u, z, r)

            for r in (la.r0, la.r1):
                out.append((at(pts, r), col))
            for a, b in zip(pts, np.roll(pts, -1, axis=0), strict=True):
                out.append((np.vstack([at([a, b], la.r0), at([b, a], la.r1)]), col))
    return out


def section_polys(m: TfmModel, u: float, kinds=None) -> list:
    """The faces on the r–z section at ``u`` (a centre line of a core, where the reference frame and the physical one
    agree in u): [(points (k, 2) in (z, r), face), …] – quadrilaterals with the true flanks of the radial profiles."""
    from shapely.geometry import LineString

    line = LineString([(u, m.z_min - 1), (u, m.z_max + 1)])
    out = []
    for li, la in enumerate(m.layers):
        for f in la.faces:
            if kinds is not None and f.kind not in kinds:
                continue
            sl = f.poly.intersection(line)
            for g in getattr(sl, "geoms", [sl]):
                if g.is_empty or g.geom_type != "LineString":
                    continue
                zs = np.asarray(g.coords)[:, 1]
                za, zb = float(zs.min()), float(zs.max())
                _u, z0 = m.physical(np.array([u, u]), np.array([za, zb]), la.r0, {li})
                _u, z1 = m.physical(np.array([u, u]), np.array([za, zb]), la.r1, {li})
                out.append((np.array([[z0[0], la.r0], [z0[1], la.r0], [z1[1], la.r1], [z1[0], la.r1]]), f))
    return out


def section_ur_polys(m: TfmModel, z: float, kinds=None) -> list:
    """The faces on the θ–r section at ``z`` (unrolled: u = r_δ θ): [(points (k, 2) in (u, r), face), …]."""
    from shapely.geometry import LineString

    line = LineString([(m.u0 - 1, z), (m.u1 + 1, z)])
    out = []
    for li, la in enumerate(m.layers):
        for f in la.faces:
            if kinds is not None and f.kind not in kinds:
                continue
            sl = f.poly.intersection(line)
            for g in getattr(sl, "geoms", [sl]):
                if g.is_empty or g.geom_type != "LineString":
                    continue
                us = np.asarray(g.coords)[:, 0]
                ua, ub = float(us.min()), float(us.max())
                u0, _z = m.physical(np.array([ua, ub]), np.array([z, z]), la.r0, {li})
                u1, _z = m.physical(np.array([ua, ub]), np.array([z, z]), la.r1, {li})
                out.append((np.array([[u0[0], la.r0], [u0[1], la.r0], [u1[1], la.r1], [u1[0], la.r1]]), f))
    return out


def section_rz(m: TfmModel, u: float, ax, title: str = "") -> None:
    """The r-z section at the circumferential position ``u`` [mm at r_g] (true flanks of chamfers and tapers)."""
    from matplotlib.patches import Polygon as MplPolygon

    for pts, f in section_polys(m, u):
        ax.add_patch(MplPolygon(pts, closed=True, color=_color(f), lw=0))
    zmin = m.z_min
    ax.set_xlim(zmin, m.z_max)
    ax.set_ylim(m.r_min, m.r_max)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)


def section_ur(m: TfmModel, z: float, ax, title: str = "") -> None:
    """The θ–r section at the axial position ``z`` [mm], unrolled (u = r_δ θ) – the side-wall cut-outs of a claw pole,
    the sides of the U- and I-cores."""
    from matplotlib.patches import Polygon as MplPolygon

    for pts, f in section_ur_polys(m, z):
        ax.add_patch(MplPolygon(pts, closed=True, color=_color(f), lw=0))
    ax.set_xlim(m.u0, m.u1)
    ax.set_ylim(m.r_min, m.r_max)
    ax.set_xlabel("u = r_δ θ [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)


def wall_z(m: TfmModel) -> float:
    """Axial position of the θ–r section: the middle of the side wall (CP) or disc (TD) at +z or of the U-core leg at
    +z."""
    p = m.params
    if claw_like(p):
        return 0.5 * float(p["L_ph"]) - 0.5 * claw_dims(p)["tw"]
    return 0.5 * float(p["L_ph"]) - 0.5 * float(p["b_leg"])


def surface_uz(m: TfmModel, li: int, ax, title: str = "") -> None:
    """The faces of layer ``li`` on the unrolled cylinder (u, z)."""
    from matplotlib.patches import Polygon as MplPolygon

    for f in m.layers[li].faces:
        ax.add_patch(MplPolygon(np.asarray(f.poly.exterior.coords), closed=True, color=_color(f), lw=0))
    ax.set_xlim(m.u0, m.u1)
    ax.set_ylim(m.z_min, m.z_max)
    ax.set_aspect("equal")
    ax.set_xlabel("u = r_δ θ [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_title(title, fontsize=9)


def overview(p: dict, path: str | None = None, *, theta_el: float = 0.0):
    """Figure with the 3D pole pair, two r-z sections and the surfaces next to the air gap; saved to ``path``."""
    import matplotlib

    matplotlib.use("Agg") if path else None
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    m = build_tfm(p, theta_el=theta_el, half=False)
    fig = plt.figure(figsize=(13, 8.5))
    ax3 = fig.add_subplot(2, 3, (1, 4), projection="3d")
    polys = solids(m)
    pc = Poly3DCollection([v for v, _c in polys], facecolors=[c for _v, c in polys], edgecolors="#555555",
                          linewidths=0.15, alpha=1.0)
    ax3.add_collection3d(pc)
    allp = np.vstack([v for v, _c in polys])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ax3.set_xlim(lo[0], hi[0])
    ax3.set_ylim(lo[1], hi[1])
    ax3.set_zlim(lo[2], hi[2])
    ax3.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3)))
    th_c = math.degrees(0.5 * (m.u0 + m.u1) / m.r_g)
    ax3.view_init(elev=22, azim=th_c - 70)  # looking at the sector side (r-z plane) and from outside
    ax3.set_axis_off()
    core = {"ui": "UI", "u": "U", "cp": "CP", "z": "Z", "e": "E", "td": "TD"}[p["core"]]
    side = "IS" if m.stator_inner else "OS"
    ax3.set_title(f"{side}-{core}-TFM, p = {m.pole_pairs}, one phase, one pole pair, θ = {theta_el:g}° el.",
                  fontsize=10)
    first, second = {"z": ("leg −z (u = 0)", "leg +z (u = τ)"), "cp": ("claw +z (u = 0)", "claw −z (u = τ)"),
                     "td": ("tooth +z (u = 0)", "tooth −z (u = τ)"), "e": ("E-core (u = 0)", "gap between the cores (u = τ)")}.get(
        p["core"], ("U-core (u = 0)", "I-core (u = τ)"))
    section_rz(m, 0.0, fig.add_subplot(2, 3, 2), f"r-z section through the {first}")
    section_rz(m, m.tau, fig.add_subplot(2, 3, 3), f"r-z section through the {second}")
    gi = m.gap_layer()
    st = gi - 1 if m.stator_inner else gi + 1
    mg = gi + 1 if m.stator_inner else gi - 1
    surface_uz(m, st, fig.add_subplot(2, 3, 5), "stator at the air gap (unrolled)")
    surface_uz(m, mg, fig.add_subplot(2, 3, 6), "magnets (red: +r, green: −r)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
