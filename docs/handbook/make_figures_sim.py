"""Figures of the handbook chapter "Simulationsmodell (Simulink)" (chapters/165_sim.html).

Run from the project root:  .venv/Scripts/python.exe docs/handbook/make_figures_sim.py [--lang de|en]

Two block diagrams drawn from the code that builds the model, no FEMM run:
* sim_subsystem.png – the blocks and lines of one model subsystem as ``torqueforge.simmodel._subsystem`` and
  ``_ports_and_mask`` add them (inports, theta_m integrator, MATLAB Function dq_model, state integrator x, outports,
  info demux / bus creator, clock and the triggered subsystem map_warning);
* sim_dqmodel.png – the computation inside the MATLAB Function block dq_model for the differential-inductance model
  (``dl_function_code``) and the inverse-flux model (``if_function_code``).

``--lang en`` writes the English variants (``sim_*_en.png``); the default ``de`` writes the German images.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import itertools
import sys

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
DPI = 150
FS = 10

C_PORT = "#E8EEF7"  # in- / outports
C_FUN = "#FFF4D6"  # MATLAB Function blocks
C_INT = "#E3F2E1"  # integrators
C_AUX = "#F2F2F2"  # demux, bus, clock, workspace
C_FIELD = "#9A3412"  # field-wound machines only

EN = False  # English texts (set by --lang en)


def tr(de, en):
    """The text in the chosen language."""
    return en if EN else de


def out_name(name):
    return name.replace(".png", "_en.png") if EN else name


def box(ax, x, y, w, h, text, color, dashed=False, fs=FS, weight="normal", align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color,
                                ec=C_FIELD if dashed else "#333333", lw=1.1, ls="--" if dashed else "-"))
    tx = x + w / 2 if align == "center" else x + 0.12
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, weight=weight,
            color=C_FIELD if dashed else "black", linespacing=1.35)


def arrow(ax, pts, dashed=False, label=None, lpos=None, lfs=FS - 1, color=None):
    col = color or (C_FIELD if dashed else "#333333")
    for (x0, y0), (x1, y1) in itertools.pairwise(pts):
        ax.plot([x0, x1], [y0, y1], color=col, lw=1.1, ls="--" if dashed else "-")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=11, color=col, lw=1.1,
                                 ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        lx, ly = lpos if lpos else ((pts[-2][0] + pts[-1][0]) / 2, (pts[-2][1] + pts[-1][1]) / 2 + 0.12)
        ax.text(lx, ly, label, ha="center", va="bottom", fontsize=lfs, color=col)


def subsystem_figure():
    fig = Figure(figsize=(11.5, 6.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 23)
    ax.set_ylim(0, 12.8)
    ax.set_axis_off()
    # subsystem frame
    ax.add_patch(FancyBboxPatch((2.1, 0.3), 17.4, 11.0, boxstyle="round,pad=0.02,rounding_size=0.15", fc="none",
                                ec="#777777", lw=1.0, ls=":"))
    ax.text(2.3, 11.0, tr("Maskiertes Subsystem je Modell", "Masked subsystem per model"), fontsize=FS,
            va="center", color="#555555")
    # model workspace
    box(ax, 7.6, 11.55, 6.8, 1.0, tr("Modell-Workspace: struct tf_lut  (aus <name>_tables.mat)",
                                    "Model workspace: struct tf_lut  (from <name>_tables.mat)"), C_AUX)
    # inports
    box(ax, 0.2, 8.3, 1.6, 0.8, "u_abc\n[V]", C_PORT)
    box(ax, 0.2, 5.6, 1.6, 0.8, "ω_m\n[rad/s]", C_PORT)
    box(ax, 0.2, 3.0, 1.6, 0.8, "u_f\n[V]", C_PORT, dashed=True)
    ax.text(1.0, 2.6, tr("nur fremderregt", "field-wound only"), ha="center", va="top", fontsize=FS - 1, color=C_FIELD)
    # theta_m integrator
    box(ax, 3.0, 6.6, 2.8, 1.1, "∫ dt\nθ_m(0) = θ_m0 = 0", C_INT, fs=FS - 1)
    # dq_model
    box(ax, 7.6, 4.2, 5.6, 5.6, "", C_FUN)
    ax.text(10.4, 9.35, "MATLAB Function  dq_model", ha="center", fontsize=FS, weight="bold")
    ins = [("1  u_abc", 8.7), ("2  θ_m", 7.6), ("3  ω_m", 6.5), ("4  x", 5.4), ("5  u_f", 4.6)]
    for t, y in ins:
        ax.text(7.75, y, t, fontsize=FS - 1, va="center", color=C_FIELD if "u_f" in t else "black")
    outs = [("dx  1", 8.7), ("i_abc  2", 7.6), ("T  3", 6.5), ("i_f  4", 5.4), ("info  4 | 5", 4.6)]
    for t, y in outs:
        ax.text(13.05, y, t, fontsize=FS - 1, va="center", ha="right", color=C_FIELD if "i_f" in t else "black")
    ax.text(10.4, 6.9, tr("Park, Tabellen-\nlookup (interpn),\nSpannungs-\ngleichungen\n(nächste Abbildung)",
                                "Park, table\nlookup (interpn),\nvoltage\nequations\n(next figure)"), ha="center",
            va="center", fontsize=FS - 1, color="#555555")
    arrow(ax, [(11.0, 11.55), (11.0, 9.8)], label="Parameter tf_lut", lpos=(12.55, 10.5))
    # wires in
    arrow(ax, [(1.8, 8.7), (7.6, 8.7)])
    arrow(ax, [(1.8, 6.0), (2.6, 6.0), (2.6, 7.15), (3.0, 7.15)])
    arrow(ax, [(5.8, 7.15), (6.8, 7.15), (6.8, 7.6), (7.6, 7.6)])
    arrow(ax, [(2.6, 6.0), (2.6, 6.5), (7.6, 6.5)])
    arrow(ax, [(1.8, 3.4), (6.8, 3.4), (6.8, 4.6), (7.6, 4.6)], dashed=True)
    # state integrator x (feedback below)
    box(ax, 8.9, 1.1, 2.9, 1.5, tr("∫ dt   Zustand x", "∫ dt   state x") + "\nx(0): 0 (diff L)\nψ0 / ψ0_θ (inverse flux)", C_INT,
        fs=FS - 1)
    arrow(ax, [(13.2, 8.7), (14.0, 8.7), (14.0, 1.85), (11.8, 1.85)], label="dx/dt", lpos=(14.6, 7.9))
    arrow(ax, [(8.9, 1.85), (6.2, 1.85), (6.2, 5.4), (7.6, 5.4)], label="x", lpos=(5.9, 3.6))
    # outports
    box(ax, 20.6, 7.2, 2.1, 0.8, "i_abc  [A]", C_PORT)
    box(ax, 20.6, 6.1, 2.1, 0.8, "T_e  [Nm]", C_PORT)
    box(ax, 20.6, 5.0, 2.1, 0.8, "i_f  [A]", C_PORT, dashed=True)
    box(ax, 20.6, 3.3, 2.1, 0.8, "info  (Bus)", C_PORT)
    arrow(ax, [(13.2, 7.6), (20.6, 7.6)])
    arrow(ax, [(13.2, 6.5), (20.6, 6.5)])
    arrow(ax, [(13.2, 5.4), (20.6, 5.4)], dashed=True)
    # info: demux -> bus creator -> info
    box(ax, 14.8, 2.9, 1.3, 1.6, "Demux", C_AUX, fs=FS - 1)
    box(ax, 17.0, 2.9, 1.6, 1.6, "Bus\nCreator", C_AUX, fs=FS - 1)
    arrow(ax, [(13.2, 4.6), (14.4, 4.6), (14.4, 3.9), (14.8, 3.9)])
    arrow(ax, [(16.1, 3.7), (17.0, 3.7)])
    ax.text(16.55, 4.6, tr("benannte\nSignale", "named\nsignals"), fontsize=FS - 2, ha="center", va="bottom", color="#555555")
    arrow(ax, [(18.6, 3.7), (20.6, 3.7)])
    # map warning
    box(ax, 16.4, 0.55, 2.9, 1.5, tr("map_warning\n(getriggert, steigende\nFlanke outside_maps)",
                                       "map_warning\n(triggered, rising\nedge of outside_maps)"), C_FUN, fs=FS - 1)
    box(ax, 13.0, 0.55, 1.2, 0.8, "Clock\nt", C_AUX, fs=FS - 1)
    arrow(ax, [(14.2, 0.95), (16.4, 0.95)])
    arrow(ax, [(14.4, 3.9), (14.4, 2.4), (16.4, 2.4), (16.4, 1.7)], label="info", lpos=(15.4, 2.45))
    arrow(ax, [(15.45, 2.9), (15.45, 2.75), (17.85, 2.75), (17.85, 2.05)], color="#555555")
    ax.text(17.95, 2.55, "outside_maps (Trigger)", fontsize=FS - 2, color="#555555", va="center")
    fig.savefig(os.path.join(OUT, out_name("sim_subsystem.png")), dpi=DPI, facecolor="white", bbox_inches="tight")
    print("wrote", out_name("sim_subsystem.png"))


def dqmodel_figure():
    fig = Figure(figsize=(11.5, 7.2))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 23)
    ax.set_ylim(0, 14.4)
    ax.set_axis_off()
    w = 9.8
    # common head
    box(ax, 6.6, 12.2, w, 1.9,
        tr("θ_el = p·θ_m + θ_offset   (d-Achse ab Phase-A-Achse),   ω = p·ω_m\n"
           "u_d, u_q = Park(u_abc, θ_el)   (amplitudeninvariant)",
           "θ_el = p·θ_m + θ_offset   (d-axis from phase A axis),  ω = p·ω_m\n"
           "u_d, u_q = Park(u_abc, θ_el)   (amplitude-invariant)"), C_FUN)
    ax.text(11.5, 14.35, tr("gemeinsam", "common"), ha="center", fontsize=FS, weight="bold", va="center")
    cols = ((0.4, tr("Differentialinduktivitäten (diff L), Zustand x = i",
                         "Differential inductances (diff L), state x = i"),
             [tr("Ströme auf den Tabellenbereich begrenzt", "currents limited to the table range")
              + "\n(i_d, i_q [, i_f]  →  clamp)",
              "interpn " + tr("linear über", "linear over") + " (i_d, i_q [, θ] [, i_f]):\nψ,  L = ∂ψ/∂i,  ∂ψ/∂θ,  T_FEMM ("
              + tr("Oberwellen", "harmonics") + ")",
              "L · dx/dt = u − R·i − ω·(∂ψ/∂θ + J·ψ)\n(2×2, " + tr("fremderregt 3×3 mit", "field-wound 3×3 with")
              + " u_f − R_f·i_f − ω·∂ψ_f/∂θ)",
              "i_abc = Park⁻¹(i_d, i_q, θ_el)\nT = 3/2·p·(ψ_d i_q − ψ_q i_d)  " + tr("bzw.", "or") + "  T_FEMM(i, θ)"]),
            (12.8, tr("Inverser Fluss (inverse flux), Zustand x = ψ", "Inverse flux (inverse flux), state x = ψ"),
             [tr("z = x  bzw.  z = Vᵀ·(x − c)  (PCA-Gitter)\nauf das Flussgitter begrenzt (clamp)",
                 "z = x  or  z = Vᵀ·(x − c)  (PCA grid)\nlimited to the flux grid (clamp)"),
              "interpn " + tr("linear über", "linear over") + " (z [, θ]):\ni = i(ψ [, θ]),  T_FEMM(ψ, θ) ("
              + tr("Oberwellen", "harmonics") + ")",
              "dx/dt = u − R·i(ψ) − ω·J·ψ\n(" + tr("fremderregt", "field-wound") + ": dψ_f/dt = u_f − R_f·i_f)",
              "i_abc = Park⁻¹(i_d, i_q, θ_el)\nT = 3/2·p·(ψ_d i_q − ψ_q i_d)  " + tr("bzw.", "or") + "  T_FEMM(ψ, θ)"]))
    for x0, title, steps in cols:
        ax.text(x0 + w / 2, 11.2, title, va="center", ha="center", fontsize=FS, weight="bold")
        ys = [9.3, 6.9, 4.5, 2.1]
        for k, (y, s) in enumerate(zip(ys, steps)):
            box(ax, x0, y, w, 1.6, s, C_FUN if k != 2 else C_INT, fs=FS - 0.5)
            if k:
                arrow(ax, [(x0 + w / 2, ys[k - 1]), (x0 + w / 2, y + 1.6)])
        arrow(ax, [(11.5, 12.2), (11.5, 12.0), (x0 + w / 2, 12.0), (x0 + w / 2, 11.5)])
        box(ax, x0 + 0.3, 0.2, w - 0.6, 1.1, tr("info: Spannungen, Ströme, Flüsse, Winkel, T, P_el, P_mech",
                                             "info: voltages, currents, fluxes, angles, T, P_el, P_mech")
            + (", L" if x0 < 5 else "") + ",\noutside_maps", C_AUX, fs=FS - 1)
        arrow(ax, [(x0 + w / 2, 2.1), (x0 + w / 2, 1.3)])
    ax.text(11.5, 5.3, tr("dx/dt  →\nIntegrator x", "dx/dt  →\nintegrator x"), ha="center", va="center", fontsize=FS - 1, color="#555555")
    fig.savefig(os.path.join(OUT, out_name("sim_dqmodel.png")), dpi=DPI, facecolor="white", bbox_inches="tight")
    print("wrote", out_name("sim_dqmodel.png"))


if __name__ == "__main__":
    argv = sys.argv[1:]
    lang = argv[argv.index("--lang") + 1] if "--lang" in argv else "de"
    if lang not in ("de", "en"):
        raise SystemExit(f"unknown language {lang!r} (de or en)")
    EN = lang == "en"
    os.makedirs(OUT, exist_ok=True)
    subsystem_figure()
    dqmodel_figure()
