"""Figures of the axial-flux chapter (figures/afm_*.png). Run from the repo root:
``.venv/Scripts/python.exe docs/3d/pdf/make_afm_figures.py [--fem]`` (``--fem``: also the 2.5D rotation plots, needs
FEMM, ~2 min)."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
FIG = Path(__file__).resolve().parent / "figures"

from torqueforge3d.afm import build_afm, default_params
from torqueforge3d.afm.views import plot_layer, plot_section

VARIANTS = [("sssr", {}, "Single stator, single rotor"),
            ("double_rotor", {"stator_yoke": "yokeless"}, "Double rotor, yokeless stator"),
            ("double_rotor", {"stator_yoke": "yoked"}, "Double rotor, stator with yoke"),
            ("double_stator", {"rotor_core": "coreless"}, "Double stator, coreless rotor"),
            ("double_stator", {"rotor_core": "iron"}, "Double stator, rotor with iron core"),
            ("multistack", {"n_stators": 2}, "Multi-stack, 2 yokeless stators")]


def _p(top, over):
    p = default_params(top)
    p.update(over)
    return p


def fig_topologies():
    fig, axes = plt.subplots(3, 2, figsize=(12, 13), layout="constrained")
    for ax, (top, over, title) in zip(axes.ravel(), VARIANTS, strict=True):
        m = build_afm(_p(top, over))
        plot_section(m, ax, labels=False)
        ax.set_title(f"{title}\n{m.symmetry.description}", fontsize=9)
    fig.savefig(FIG / "afm_topologies.png", dpi=130)
    plt.close(fig)


def fig_layers():
    m = build_afm(_p("double_rotor", {}))
    picks = [i for kind in ("magnet", "shoe", "coil") for i, la in enumerate(m.layers) if la.kind == kind][:3]
    picks = sorted({next(i for i, la in enumerate(m.layers) if la.kind == k) for k in ("magnet", "shoe", "coil")})
    fig, axes = plt.subplots(1, len(picks), figsize=(13, 4.6), layout="constrained")
    for ax, i in zip(axes, picks, strict=True):
        plot_layer(m, ax, i, sectors=4)
    fig.savefig(FIG / "afm_layers.png", dpi=130)
    plt.close(fig)


def _draw_surface(ax, sm, t):
    from torqueforge3d.surface import explode_offsets

    off = explode_offsets(sm.units, t)
    tri = sm.triangles + off[sm.unit][:, None, :]
    ax.add_collection3d(Poly3DCollection(tri, facecolors=sm.colors, edgecolors="none"))
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(22, -62)
    ax.set_axis_off()


def fig_exploded():
    from torqueforge3d.afm.surface import afm_surface_mesh

    fig = plt.figure(figsize=(14, 5.2), layout="constrained")
    cases = [("double_rotor", {}, 0.0, "assembled"), ("double_rotor", {}, 0.75, "exploded"),
             ("multistack", {"n_stators": 2}, 0.6, "multi-stack, exploded")]
    for k, (top, over, t, title) in enumerate(cases):
        m = build_afm(_p(top, over))
        sm = afm_surface_mesh(m, sectors=2, magnet_segments=(2, 2))
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        _draw_surface(ax, sm, t)
        ax.set_title(f"{top}: {title}", fontsize=9)
    fig.savefig(FIG / "afm_exploded.png", dpi=120)
    plt.close(fig)


def fig_mesh():
    from torqueforge3d.afm.fem3d import layer_levels, overlay_mesh

    m = build_afm(_p("sssr", {}))
    ov = overlay_mesh(m, h=3.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ax.triplot(ov.pts[:, 0], ov.pts[:, 1], ov.tris, lw=0.15, color="#444444")
    li = m.coil_layers()[0]
    ent = ov.entity[li]
    kinds = np.array([m.layers[li].faces[e].kind if e >= 0 else "air" for e in ent])
    col = {"coil": "#e67e22", "tooth": "#95a5a6", "air": "#ffffff"}
    ax.tripcolor(ov.pts[:, 0], ov.pts[:, 1], ov.tris, facecolors=np.array([0 if k == "air" else 1 if k == "tooth"
                                                                           else 2 for k in kinds]),
                 cmap=matplotlib.colors.ListedColormap([col["air"], col["tooth"], col["coil"]]), alpha=0.6)
    ax.set_aspect("equal")
    ax.set_title(f"2D overlay mesh of all layers ({len(ov.tris)} triangles), coloured: coil layer", fontsize=9)
    zs, _owner = layer_levels(m)
    ax = axes[1]
    for z in zs:
        ax.axhline(z, color="#444444", lw=0.5)
    for la in m.layers:
        ax.axhspan(la.z0, la.z1, alpha=0.25, color={"magnet": "#d64541", "gap": "#3498db", "rotor_yoke": "#7f8c8d",
                                                     "stator_yoke": "#95a5a6", "coil": "#e67e22", "shoe": "#bdc3c7"}
                   .get(la.kind, "#ffffff"))
        ax.text(0.5, (la.z0 + la.z1) / 2, la.kind, ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_ylim(zs[0], zs[-1])
    ax.set_ylabel("z [mm]")
    ax.set_title(f"Prism layers in z ({len(zs) - 1})", fontsize=9)
    fig.savefig(FIG / "afm_mesh.png", dpi=130)
    plt.close(fig)


def fig_rotation():
    from torqueforge3d.afm.study import run_study

    p = _p("double_rotor", {})
    nl = run_study(p, "slices", "no_load", positions=36, gap_points=400)
    ld = run_study(p, "slices", "rotation", positions=36)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    th = p["Zp"] * (ld.angles - ld.angles[0])
    axes[0].plot(th, ld.torque, "o-", ms=3, label=f"load (Î = {p['current']:g} A)")
    axes[0].plot(th, nl.torque, "s-", ms=3, label="no load (cogging)")
    axes[0].set_xlabel("rotor position [° el.]")
    axes[0].set_ylabel("torque [Nm]")
    axes[0].legend(fontsize=8)
    the, e = nl.back_emf()
    for k, ph in enumerate("ABC"):
        axes[1].plot(the, e[:, k], label=f"e_{ph}")
    axes[1].set_xlabel("[° el.]")
    axes[1].set_ylabel(f"back EMF at {p['speed']:g} rpm [V]")
    axes[1].legend(fontsize=8)
    g = nl.gap
    if g:
        for k, bz in enumerate(g["b_z"]):
            axes[2].plot(g["x_mm"], bz, label=f"gap {k + 1}")
        axes[2].set_xlabel(f"r·θ at r = {g['radius']:.1f} mm [mm]")
        axes[2].set_ylabel("B_z [T]")
        axes[2].legend(fontsize=8)
    fig.suptitle("double_rotor (yokeless), 2.5D FEMM, 5 slices", fontsize=10)
    fig.savefig(FIG / "afm_rotation.png", dpi=130)
    plt.close(fig)


def main() -> int:
    FIG.mkdir(exist_ok=True)
    todo = [fig_topologies, fig_layers, fig_exploded, fig_mesh]
    if "--fem" in sys.argv:
        todo.append(fig_rotation)
    for f in todo:
        try:
            f()
            print("ok", f.__name__)
        except Exception:  # noqa: BLE001
            print("FAILED", f.__name__)
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
