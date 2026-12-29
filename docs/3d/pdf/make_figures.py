"""Figures of the TorqueForge 3D documentation (PNG, 150 dpi) -> docs/3d/pdf/figures/.

    .venv/Scripts/python.exe docs/3d/pdf/make_figures.py                  # all figures
    .venv/Scripts/python.exe docs/3d/pdf/make_figures.py --only model mesh # names containing these strings
    .venv/Scripts/python.exe docs/3d/pdf/make_figures.py --no-gui --no-fem
    .venv/Scripts/python.exe docs/3d/pdf/make_figures.py --list

Every figure is one function; each runs in its own try/except, failures are logged (figures/_log.txt) and the
other figures are still made. ``--no-fem`` skips the figure that runs a coarse 3D solve (≈ 1 min). The GUI screenshots of
gui_shots.py (``gui_3d_*.png``) show the earlier radial-flux 3D GUI with its 3D FEM box, which no longer exists: they
are not made and not used by the chapters (``--no-gui`` is kept for compatibility). Figures of other chapters (e.g.
``afm_*.png`` of the axial-flux chapter) are not touched; the transverse-flux figures ``tfm_*.png`` are made here
(geometry only, no solve).
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIG = HERE / "figures"
DPI = 150
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# one colour per machine type (validation plots), FEMM always dark grey, 3D blue
MACHINE_COLORS = {
    "spmsm": "#2563eb", "ipmsm_v": "#dc2626", "synrm": "#7c3aed", "eesm": "#16a34a", "hesm_v": "#ca8a04",
    "outer_spmsm": "#0891b2", "double_ipmsm_v": "#db2777", "spmsm_halbach": "#ea580c",
}
C_FEMM = "#374151"
C_3D = "#2563eb"
C_2D = "#9ca3af"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.dpi": DPI,
    "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True,
})


def _save(fig, name: str) -> Path:
    path = FIG / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _model3d(type_id: str, **kw):
    from torqueforge.api import Model
    from torqueforge3d import build_model3d

    fm = Model(type_id).femm_model()
    return build_model3d(fm, **kw), fm


# ============================================================================ architecture
def fig_architecture():
    """Data flow from the 2D FEMM model to the 3D results."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 58)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=9.5, weight="bold", color="#111827")
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=7.2, color="#374151", linespacing=1.35)

    def arrow(x0, y0, x1, y1, text="", dy=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.2,
                                     color="#4b5563", shrinkA=2, shrinkB=2))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7, color="#4b5563",
                    style="italic")

    orig_fc, orig_ec = "#f3f4f6", "#6b7280"
    new_fc, new_ec = "#eff6ff", "#2563eb"
    gui_fc, gui_ec = "#f0fdf4", "#16a34a"
    # band labels
    ax.text(1, 56.5, "torqueforge", fontsize=8, color=orig_ec, weight="bold")
    ax.text(27, 56.5, "torqueforge3d", fontsize=8, color=new_ec, weight="bold")

    box(1, 30, 21, 22, "2D model", "torqueforge.api.Model\n.femm_model()\n→ FemmModel: cross-section,\n"
        "materials, B–H curves,\nmagnets, coil sides,\nsymmetry, AGE radii", orig_fc, orig_ec)
    box(1, 3, 21, 22, "FEMM 5 (2D)", "reference solutions\n(tests)\ntests/data/fem3d/*.json\n"
        "8 machine types", orig_fc, orig_ec)
    box(28, 30, 20, 22, "Layout", "layout.py\nregions_2d → Region2D\n+ AGE band (part 'gap')\n"
        "AxialLayout: lengths,\noverhang, offset,\nend space, half model\n→ Layout3D (slices)", new_fc, new_ec)
    box(54, 37, 19, 15, "CAD", "occ.py (netgen.occ)\nconformal solids, named\npart/material/i/slice\n→ STEP", new_fc,
        new_ec)
    box(54, 18, 19, 16, "Prism mesh", "fem/mesh.py\n2D Netgen mesh with\nFEMM sizes, periodic\n"
        "sides, graded z-layers\n→ prisms (metres)", new_fc, new_ec)
    box(79, 18, 20, 34, "3D FEM", "fem/solver.py\nA in H(curl), Newton\nfem/materials.py\nB–H, lamination,\n"
        "magnets H_c, coils J\n(anti-)periodic,\nhalf model\n\n→ torque (Arkkio)\n→ ψ_abc, ψ_f\n(closed loop)\n"
        "→ air-gap field, |B|", new_fc, new_ec)
    box(28, 3, 20, 22, "Viewer", "surface.py, preview.py\nsurface mesh, colours,\nmagnet segments,\nexplode offsets\n"
        "matplotlib preview", new_fc, new_ec)
    box(54, 3, 19, 12.5, "GUI", "gui.py Flux3dExtension\n2D/3D, opacity, explode,\nFEM box, |B|", gui_fc, gui_ec)

    arrow(22, 41, 28, 41)
    arrow(48, 45.5, 54, 45.5)
    arrow(48, 33, 54, 28)
    arrow(73, 26, 79, 26)
    arrow(38, 30, 38, 25)
    arrow(48, 9, 54, 9)
    ax.text(50, -3.0, "rotor_motion.py: rotor turned and wrapped into the sector per position  ·  "
            "viewer_fem.py: FEM in its own process for the GUI", ha="center", fontsize=7, color="#4b5563")
    return _save(fig, "architecture.png")


# ============================================================================ 3D models
def fig_model_ipmsm_overhang():
    m3, _ = _model3d("ipmsm_v", rotor_length=120.0)
    from torqueforge3d.preview import plot_model

    fig = plot_model(m3, None, sectors="all")
    return _save(fig, "model_ipmsm_v_overhang.png")


def fig_model_spmsm():
    m3, _ = _model3d("spmsm")
    from torqueforge3d.preview import plot_model

    fig = plot_model(m3, None, sectors=4)
    return _save(fig, "model_spmsm_sectors.png")


def fig_model_double():
    m3, _ = _model3d("double_ipmsm_v")
    from torqueforge3d.preview import plot_model

    fig = plot_model(m3, None, sectors="all")
    return _save(fig, "model_double_ipmsm_v.png")


def fig_model_outer():
    m3, _ = _model3d("outer_spmsm", rotor_length=110.0)
    from torqueforge3d.preview import plot_model

    fig = plot_model(m3, None, sectors="all")
    return _save(fig, "model_outer_spmsm.png")


def fig_model_eesm():
    m3, _ = _model3d("eesm", rotor_length=110.0)
    from torqueforge3d.preview import plot_model

    fig = plot_model(m3, None, sectors="all")
    return _save(fig, "model_eesm_overhang.png")


def fig_axial_layouts():
    """Axial (r–z) sections of the spmsm: flush, overhang, overhang + offset, half model."""
    from matplotlib.patches import Rectangle

    from torqueforge3d.preview import axial_section, region_color, section_angle

    cases = [
        ("flush (2.5D setting): rotor = stator, no end space", {"end_space": 0.0}),
        ("overhang 10 mm per side, end space 25 mm", {"rotor_length": 120.0, "end_space": 25.0}),
        ("overhang 10 mm, rotor offset +10 mm (asymmetric)", {"rotor_length": 120.0, "rotor_offset": 10.0,
                                                                   "end_space": 25.0}),
        ("axially half model (z ≥ 0, symmetry plane)", {"rotor_length": 120.0, "end_space": 25.0, "half": True}),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6))
    for ax, (title, kw) in zip(axs.flat, cases, strict=True):
        m3, _ = _model3d("spmsm", **kw)
        ang = section_angle(m3)
        rects = axial_section(m3, ang)
        for r, r0, r1, z0, z1 in rects:
            ax.add_patch(Rectangle((z0, r0), z1 - z0, r1 - r0, facecolor=region_color(r), edgecolor="#555555",
                                   linewidth=0.25))
        a = m3.axial
        for z in a.part_range("stator"):
            ax.axvline(z, color="#111827", ls="--", lw=0.8)
        for z in a.part_range("rotor"):
            ax.axvline(z, color="#b91c1c", ls=":", lw=1.0)
        for z0, _z1 in a.slices()[1:]:
            ax.plot([z0, z0], [0, 4], color="#2563eb", lw=1.5)
        d0, d1 = a.domain
        ax.set_xlim(-95, 95)
        ax.set_ylim(0, max(r1 for _, _, r1, _, _ in rects) * 1.03)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(f"{title}\n{len(a.slices())} axial slices, domain z = {d0:g} … {d1:g} mm", fontsize=8.5)
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("r [mm]")
    fig.suptitle("spmsm, meridional section through a magnet – dashed: stator ends, dotted red: rotor ends, "
                 "blue ticks: slice boundaries", fontsize=9)
    fig.tight_layout()
    return _save(fig, "axial_layouts.png")


def _region_shim(r2):
    return SimpleNamespace(active=True, material=r2.material, polygon=r2.polygon, magdir=r2.magdir)


def fig_regions2d():
    """The 2D regions of the cross-section incl. the AGE band (ipmsm_v)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    from torqueforge3d.layout import AIR
    from torqueforge3d.preview import region_color

    m3, _ = _model3d("ipmsm_v")
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for r in m3.layout.regions2d:
        c = "#fde68a" if r.part == "gap" else region_color(_region_shim(r))
        for poly in getattr(r.polygon, "geoms", [r.polygon]):
            # polygon with holes as one compound path (holes stay transparent: the regions inside show)
            path = MplPath.make_compound_path(*[MplPath(np.asarray(ring.coords), closed=True)
                                                for ring in (poly.exterior, *poly.interiors)])
            ax.add_patch(PathPatch(path, fc=c, ec="#374151", lw=0.4))
    pts = np.concatenate([np.asarray(r.polygon.exterior.coords) for r in m3.layout.regions2d
                          if hasattr(r.polygon, "exterior")])
    ax.set_xlim(pts[:, 0].min() - 2, pts[:, 0].max() + 2)
    ax.set_ylim(pts[:, 1].min() - 2, pts[:, 1].max() + 2)
    ax.set_aspect("equal")
    ax.grid(False)
    n_gap = sum(r.part == "gap" for r in m3.layout.regions2d)
    n_air = sum(r.material == AIR for r in m3.layout.regions2d)
    ax.set_title(f"ipmsm_v: {len(m3.layout.regions2d)} regions of the cross-section "
                 f"({n_air} air, {n_gap} AGE band in yellow)\n{m3.model2d.symmetry.description}", fontsize=9)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    return _save(fig, "regions2d_ipmsm_v.png")


# ============================================================================ mesh
def _cross_mesh(type_id: str, mesh_scale: float, **kw):
    from torqueforge3d.fem.mesh import cross_section_mesh

    m3, _ = _model3d(type_id, **kw)
    mesh2d, _periodic = cross_section_mesh(m3.layout, mesh_scale=mesh_scale)
    pts = np.array([[p[0], p[1]] for p in mesh2d.Points()])
    tris, reg = [], []
    for el in mesh2d.Elements2D():
        tris.append([v.nr - 1 for v in el.vertices])
        reg.append(int(mesh2d.GetMaterial(el.index)[1:]))
    return m3, pts, np.array(tris), np.array(reg)


def fig_mesh_cross_section():
    """2D Netgen mesh of the cross-section (the base of the prism mesh), full sector and air-gap zoom."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba

    from torqueforge3d.preview import region_color

    m3, pts, tris, reg = _cross_mesh("spmsm", 1.5)
    by_index = {r.index: r for r in m3.layout.regions2d}
    cols = [to_rgba("#fde68a") if by_index[i].part == "gap" else to_rgba(region_color(_region_shim(by_index[i])))
            for i in reg]
    polys = pts[tris]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0]})
    for ax in axs:
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="#1f2937", linewidths=0.15))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
    axs[0].set_xlim(pts[:, 0].min() - 2, pts[:, 0].max() + 2)
    axs[0].set_ylim(pts[:, 1].min() - 2, pts[:, 1].max() + 2)
    axs[0].set_title(f"spmsm sector, mesh scale 1.5: {len(pts)} nodes, {len(tris)} triangles", fontsize=9)
    age = m3.model2d.ages[0]
    rm = (age["r_in"] + age["r_out"]) / 2
    th = math.radians(m3.layout.sector_deg / 2)
    cx, cy = rm * math.cos(th), rm * math.sin(th)
    w = 9.0
    axs[1].set_xlim(cx - w, cx + w)
    axs[1].set_ylim(cy - w * 0.8, cy + w * 0.8)
    axs[1].set_title(f"zoom on the air gap: AGE band r = {age['r_in']:.2f} … {age['r_out']:.2f} mm (yellow), "
                     "two element layers", fontsize=9)
    fig.tight_layout()
    return _save(fig, "mesh_cross_section.png")


def fig_mesh_layers():
    """Graded z-layers of the prism mesh over the axial section (spmsm, overhang 10 mm, half model)."""
    from matplotlib.patches import Rectangle

    from torqueforge3d.fem.mesh import axial_levels
    from torqueforge3d.preview import axial_section, region_color, section_angle

    m3, _ = _model3d("spmsm", rotor_length=120.0, end_space=25.0, half=True)
    levels = axial_levels(m3.layout, dz_max=10.0, dz_end=1.5)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]})
    ax = axs[0]
    rects = axial_section(m3, section_angle(m3))
    for r, r0, r1, z0, z1 in rects:
        ax.add_patch(Rectangle((z0, r0), z1 - z0, r1 - r0, facecolor=region_color(r), edgecolor="none"))
    for z in levels:
        ax.axvline(z, color="#1f2937", lw=0.35)
    for z in m3.axial.part_range("stator"):
        ax.axvline(z, color="#111827", ls="--", lw=1.0)
    for z in m3.axial.part_range("rotor"):
        ax.axvline(z, color="#b91c1c", ls=":", lw=1.2)
    r_top = max(r1 for _, _, r1, _, _ in rects)
    ax.set_xlim(*m3.axial.domain)
    ax.set_ylim(0, r_top * 1.02)
    ax.grid(False)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_title(f"layer interfaces of the prism mesh: {len(levels) - 1} layers (dz_end = 1.5 mm, growth 1.3, "
                 "dz_max = 10 mm)", fontsize=9)
    bx = axs[1]
    dz = np.diff(levels)
    bx.step((levels[:-1] + levels[1:]) / 2, dz, where="mid", color=C_3D)
    bx.plot((levels[:-1] + levels[1:]) / 2, dz, "o", ms=2.5, color=C_3D)
    for z in m3.axial.part_range("stator"):
        bx.axvline(z, color="#111827", ls="--", lw=1.0)
    for z in m3.axial.part_range("rotor"):
        bx.axvline(z, color="#b91c1c", ls=":", lw=1.2)
    bx.set_xlabel("z [mm]")
    bx.set_ylabel("layer thickness dz [mm]")
    bx.set_title("graded layer thickness", fontsize=9)
    fig.tight_layout()
    return _save(fig, "mesh_layers.png")


def fig_prism_illustration():
    """A few prism columns of the air-gap region, extruded through the layers near the stack end."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from torqueforge3d.fem.mesh import axial_levels

    m3, pts, tris, reg = _cross_mesh("spmsm", 1.5, rotor_length=120.0, end_space=25.0, half=True)
    levels = axial_levels(m3.layout, dz_max=10.0, dz_end=1.5)
    age = m3.model2d.ages[0]
    c = pts[tris].mean(axis=1)
    r = np.hypot(c[:, 0], c[:, 1])
    th = np.degrees(np.arctan2(c[:, 1], c[:, 0]))
    sel = (r > age["r_in"] - 3.0) & (r < age["r_out"] + 3.0) & (th > 1.0) & (th < 4.5)
    zsel = levels[(levels >= 30) & (levels <= 70)]
    by_index = {g.index: g for g in m3.layout.regions2d}
    fig = plt.figure(figsize=(8, 5.4))
    ax = fig.add_subplot(projection="3d")
    faces, colors = [], []
    for t, ri in zip(tris[sel], reg[sel], strict=True):
        p = pts[t]
        part = by_index[ri].part
        col = {"gap": "#fde68a", "rotor": "#93c5fd", "stator": "#d1d5db"}.get(part, "#e5e7eb")
        for z0, z1 in itertools.pairwise(zsel):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                faces.append([[*p[a], z0], [*p[b], z0], [*p[b], z1], [*p[a], z1]])
                colors.append(col)
        faces.append([[*q, zsel[-1]] for q in p])
        colors.append(col)
    ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, edgecolors="#374151", linewidths=0.2,
                                         alpha=0.55))
    sp = np.array([f for face in faces for f in face])
    lo, hi = sp.min(axis=0), sp.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((hi - lo) * np.array([3.0, 3.0, 0.35]))
    ax.view_init(elev=18, azim=-60)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    s1 = m3.axial.part_range("stator")[1]
    ax.set_title(f"prism columns around the air gap (stator side grey, AGE band yellow, rotor blue),\n"
                 f"z = 30 … 70 mm: layers refine towards the stator end (z = {s1:g} mm) and the rotor end "
                 f"(z = {m3.axial.part_range('rotor')[1]:g} mm)", fontsize=8.5)
    return _save(fig, "mesh_prisms_3d.png")


# ============================================================================ viewer render (matplotlib)
def fig_exploded_matplotlib():
    """What the 3D viewer draws, rendered with matplotlib: segmented magnets, translucent stator, exploded rotor."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from torqueforge3d.surface import explode_offsets, surface_mesh

    m3, _ = _model3d("spmsm", rotor_length=120.0)
    sm = surface_mesh(m3, sectors="all", magnet_segments=(2, 3), outlines=False)
    fig = plt.figure(figsize=(11, 5.6))
    for k, (t, title) in enumerate(((0.0, "assembled, stator 25 % opaque"),
                                    (0.8, "exploded rotor (slider at 80 %)"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        off = explode_offsets(sm.units, t)
        tri = sm.triangles + off[sm.unit][:, None, :]
        col = sm.colors.copy()
        cats = np.array([sm.units[u].category for u in sm.unit])
        col[cats == "stator", 3] = 0.12
        col[cats == "coils", 3] = 0.35
        # draw opaque first, translucent last (matplotlib sorts per collection only)
        for mask in (cats != "stator", cats == "stator"):
            ax.add_collection3d(Poly3DCollection(tri[mask], facecolors=col[mask], edgecolors="none",
                                                 linewidths=0.0))
        pts = tri.reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.view_init(elev=20, azim=-60)
        ax.set_axis_off()
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return _save(fig, "viewer_exploded_matplotlib.png")


# ============================================================================ coarse 3D field
def fig_field_overhang():
    """Coarse 3D solve (spmsm, open circuit, 10 mm overhang, half model): |B| in the meridional plane and B_r in
    the gap at several z. Illustration only (mesh scale 3)."""
    from torqueforge.api import Model
    from torqueforge3d import build_model3d
    from torqueforge3d.fem.mesh import MM, build_prism_mesh
    from torqueforge3d.fem.solver import solve
    from torqueforge3d.preview import section_angle

    fm = Model("spmsm").femm_model()  # open circuit: current_scale=0 below (the spmsm has no field winding)
    m3 = build_model3d(fm, rotor_length=fm.depth_mm + 20.0, end_space=25.0, half=True)
    t0 = time.time()
    pm = build_prism_mesh(m3, mesh_scale=3.0, dz_max=10.0, dz_end=1.5)
    sol = solve(m3, pm, nonlinear=True, current_scale=0.0)
    t_solve = time.time() - t0
    ang = math.radians(section_angle(m3))
    r_max = max(math.hypot(*p) for r in m3.layout.regions2d for p in r.polygon.exterior.coords)
    z_hi = m3.axial.domain[1]
    nr, nz = 160, 220
    rr = np.linspace(0.5, r_max - 0.3, nr)
    zz = np.linspace(0.3, z_hi - 0.3, nz)
    R, Z = np.meshgrid(rr, zz, indexing="ij")
    x, y = (R * math.cos(ang)).ravel() * MM, (R * math.sin(ang)).ravel() * MM
    pts = sol.mesh(x, y, Z.ravel() * MM)
    B = np.array(sol.B(pts)).reshape(nr, nz, 3)
    Bm = np.linalg.norm(B, axis=2)
    gap = [(z, sol.gap_field(n=241, z_mm=z)) for z in (0.0, 40.0, 48.0, 52.0, 56.0, 64.0)]  # off the end faces

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axs[0]
    im = ax.pcolormesh(Z, R, Bm, cmap="turbo", shading="auto", vmin=0, vmax=float(np.percentile(Bm, 99.5)))
    for z in m3.axial.part_range("stator"):
        ax.axvline(z, color="white", ls="--", lw=0.9)
    for z in m3.axial.part_range("rotor"):
        ax.axvline(z, color="white", ls=":", lw=1.1)
    # field direction (B_r, B_z) on a coarse grid
    sk = (slice(4, None, 10), slice(4, None, 12))
    Br = B[..., 0] * math.cos(ang) + B[..., 1] * math.sin(ang)
    ax.quiver(Z[sk], R[sk], B[..., 2][sk], Br[sk], color="white", alpha=0.75, scale=40, width=0.0025)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_title(f"|B| [T] in the meridional plane through a magnet ({math.degrees(ang):.1f}°), arrows: (B_z, B_r)",
                 fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.85, label="|B| [T]")
    bx = axs[1]
    cmap = plt.get_cmap("viridis")
    for i, (z, g) in enumerate(gap):
        bx.plot(g["angle_deg"], g["br"], color=cmap(i / (len(gap) - 1)), lw=1.2, label=f"z = {z:g} mm")
    bx.set_xlabel("angle [°]")
    bx.set_ylabel("B_r [T] (AGE band centre)")
    bx.set_title("air-gap B_r over the sector at several z\n(stator end at z = 50 mm, rotor end at z = 60 mm)", fontsize=9)
    bx.legend(loc="best")
    fig.suptitle(f"spmsm, open circuit, rotor overhang 10 mm/side, axial half model, coarse mesh (scale 3, "
                 f"{sol.ndof} unknowns, {t_solve:.0f} s) – illustration only", fontsize=9)
    fig.tight_layout()
    return _save(fig, "field_overhang_spmsm.png")


def fig_gui_screenshots():
    """Runs gui_shots.py in its own process (it needs a real display; timeouts keep the build going)."""
    cmd = [sys.executable, str(HERE / "gui_shots.py"), str(FIG)]
    if ARGS.no_fem:
        cmd.append("--no-fem")
    res = subprocess.run(cmd, check=False, cwd=ROOT, capture_output=True, text=True, timeout=900)
    print(res.stdout.strip())
    if res.returncode != 0:
        raise RuntimeError(f"gui_shots.py exit {res.returncode}:\n{res.stderr[-2000:]}")
    return FIG / "gui_3d_*.png"


def fig_tfm_overviews():
    """Transverse-flux chapter: the 3D pole pair, r-z sections and the surfaces at the gap of two reference machines
    of Kaiser et al. (2023) – geometry only (``torqueforge3d.tfm.views.overview``)."""
    from torqueforge3d.tfm.params import template
    from torqueforge3d.tfm.views import overview

    out = []
    for key in ("is_ui", "os_cp"):
        path = FIG / f"tfm_{key}.png"
        overview(template(key), str(path))
        out.append(path.name)
    return ", ".join(out)


FIGURES = [
    ("architecture", fig_architecture),
    ("model_ipmsm_overhang", fig_model_ipmsm_overhang),
    ("model_spmsm", fig_model_spmsm),
    ("model_double", fig_model_double),
    ("model_outer", fig_model_outer),
    ("model_eesm", fig_model_eesm),
    ("axial_layouts", fig_axial_layouts),
    ("regions2d", fig_regions2d),
    ("mesh_cross_section", fig_mesh_cross_section),
    ("mesh_layers", fig_mesh_layers),
    ("mesh_prisms", fig_prism_illustration),
    ("viewer_exploded", fig_exploded_matplotlib),
    ("field_fem", fig_field_overhang),  # coarse 3D solve (~1 min)
    ("tfm_overviews", fig_tfm_overviews),
]
ARGS = argparse.Namespace(no_fem=False, no_gui=False)


def main(argv: list[str] | None = None) -> int:
    global ARGS
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Figures of the TorqueForge 3D documentation")
    ap.add_argument("--only", nargs="*", help="only figures whose name contains one of these strings")
    ap.add_argument("--no-fem", action="store_true", help="skip the coarse 3D FEM field figure (and FEM in the GUI)")
    ap.add_argument("--no-gui", action="store_true", help="skip the GUI screenshots")
    ap.add_argument("--list", action="store_true", help="list the figure names")
    ARGS = ap.parse_args(argv)
    if ARGS.list:
        print("\n".join(n for n, _ in FIGURES))
        return 0
    FIG.mkdir(parents=True, exist_ok=True)
    log_lines = [f"make_figures {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    failed = []
    for name, func in FIGURES:
        if ARGS.only and not any(s in name for s in ARGS.only):
            continue
        if (name == "field_fem" and ARGS.no_fem) or (name == "gui" and ARGS.no_gui):
            log_lines.append(f"skip  {name}")
            continue
        t0 = time.time()
        try:
            out = func()
            msg = f"ok    {name:<24s} {time.time() - t0:6.1f} s  {out}"
        except Exception:  # noqa: BLE001 – one failing figure must not stop the others
            failed.append(name)
            msg = f"FAIL  {name:<24s} {time.time() - t0:6.1f} s\n{traceback.format_exc()}"
        print(msg, flush=True)
        log_lines.append(msg)
    (FIG / "_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if failed:
        print(f"{len(failed)} figure(s) failed: {', '.join(failed)} (see figures/_log.txt)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
