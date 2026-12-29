"""Overview figures of the handbook (no FEMM run): the data flow from the inputs to the results.

    .venv/Scripts/python.exe docs/handbook/make_figures_overview.py [de] [en]

"de" (default) writes the German figures, "en" the English variants (<name>_en.png).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
INK = "#1f2937"
KIND = {  # face, edge
    "in": ("#f3f4f6", "#6b7280"),     # inputs
    "fe": ("#dbeafe", "#1d4ed8"),     # finite-element solutions (FEMM, own FE)
    "an": ("#e0f2fe", "#0369a1"),     # model building / analytical steps
    "raw": ("#fef3c7", "#b45309"),    # stored raw results
    "der": ("#ffedd5", "#c2410c"),    # derived live
    "out": ("#ecfccb", "#4d7c0f"),    # outputs
}


def box(ax, x, y, w, h, text, kind, size=8.6):
    face, edge = KIND[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", fc=face, ec=edge,
                                lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, a, b, side_a="r", side_b="l", rad=0.0):
    def pt(bx, side):
        x, y, w, h = bx
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[side]

    ax.add_patch(FancyArrowPatch(pt(a, side_a), pt(b, side_b), arrowstyle="-|>", mutation_scale=10, lw=1.0,
                                 color="#374151", connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def dataflow(lang: str = "de") -> None:
    """Draw the data-flow figure; lang "de" writes overview_dataflow.png, "en" overview_dataflow_en.png."""

    def L(de, en):
        return de if lang == "de" else en

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(-0.005, 1.012)
    ax.set_ylim(-0.06, 1.0)
    ax.axis("off")
    w, h = 0.17, 0.105
    cx = [0.005 + i * 0.2045 for i in range(5)]
    titles = L(("Eingaben\n(Tabs)", "Modell\n", "Feldlösungen\n", "Rohdaten\n(gespeichert)", "Abgeleitet (live),\nAusgaben"),
               ("Inputs\n(tabs)", "Model\n", "Field solutions\n", "Raw data\n(stored)", "Derived (live),\noutputs"))
    for x, title in zip(cx, titles):
        ax.text(x + w / 2, 0.99, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=INK)

    geo = box(ax, cx[0], 0.80, w, h, "Topology, Geometry", "in")
    wdg = box(ax, cx[0], 0.64, w, h, L("Windings\n(Wicklung, Schaltung)", "Windings\n(winding, connection)"), "in")
    exc = box(ax, cx[0], 0.48, w, h, "Operating Point,\nMaterials, Calibration", "in")
    ana = box(ax, cx[0], 0.32, w, h, L("Analyses, FEMM\n(Auswahl, Netz, Presets)", "Analyses, FEMM\n(selection, mesh, presets)"), "in")
    box(ax, cx[0], 0.16, w, h, L("Load Profile\n(Zyklus, Fahrzeug)", "Load Profile\n(cycle, vehicle)"), "in")

    mdl = box(ax, cx[1], 0.48, w, 0.425, L("generate_machine\nQuerschnitt\n\ngenerate_winding\nWickelschema, k_w\n\n"
                                              "build_model\nFemmModel\n(Materialien, Ströme)",
                                              "generate_machine\ncross-section\n\ngenerate_winding\nwinding layout, k_w\n\n"
                                              "build_model\nFemmModel\n(materials, currents)"), "an")
    plan = box(ax, cx[1], 0.32, w, h, L("analysis_plan\nLösungen, Reihenfolge", "analysis_plan\nsolutions, order"), "an")

    femm = box(ax, cx[2], 0.64, w, 0.265, L("FEMM 2D\nmagnetostatisch,\nmultistatisch:\nje Rotorlage eine\nLösung, "
                                            "parallele\nFEMM-Prozesse",
                                            "FEMM 2D\nmagnetostatic,\nmultistatic:\none solution per\nrotor position, "
                                            "parallel\nFEMM processes"), "fe")
    acfe = box(ax, cx[2], 0.48, w, h, L("Nut-Submodell (FE)\nAC-Wicklungsverluste", "Slot submodel (FE)\nAC winding losses"), "fe")
    mech = box(ax, cx[2], 0.32, w, h, L("Mechanik-FE (CST)\nFliehkraft", "Mechanics FE (CST)\ncentrifugal force"), "fe")

    raw1 = box(ax, cx[3], 0.80, w, h, L("Rotation, Leerlauf,\nEntmagnetisierung", "Rotation, open circuit,\ndemagnetisation"), "raw")
    raw2 = box(ax, cx[3], 0.64, w, h, L("Flusskennfelder\nψ_d, ψ_q (i_d, i_q, i_f)", "Flux maps\nψ_d, ψ_q (i_d, i_q, i_f)"), "raw")
    raw3 = box(ax, cx[3], 0.48, w, h, L("Verlustkennfeld\nT, ψ, Verlustintegrale", "Loss map\nT, ψ, loss integrals"), "raw")
    raw4 = box(ax, cx[3], 0.32, w, h, L("AC-Verlusttabellen,\nSpannungen", "AC loss tables,\nstresses"), "raw")

    der1 = box(ax, cx[4], 0.80, w, h, L("Eisen-, Magnet-,\nKupfer-, AC-Verluste", "Iron, magnet,\ncopper, AC losses"), "der")
    der2 = box(ax, cx[4], 0.64, w, h, L("T(n), Grenzkennlinien,\nKurzschluss", "T(n), limit curves,\nshort circuit"), "der")
    der3 = box(ax, cx[4], 0.48, w, h, L("Wirkungsgrad-\nkennfelder", "Efficiency\nmaps"), "der")
    der4 = box(ax, cx[4], 0.32, w, h, L("Lastprofil:\nVerluste, Energie", "Load profile:\nlosses, energy"), "der")
    out1 = box(ax, cx[4], 0.03, w, 0.14, L("Results: Tabelle,\nGrafiken, Export;\nSimulink-Modell;\nProjektdatei (.tqf)", "Results: table,\nplots, export;\nSimulink model;\nproject file (.tqf)"),
               "out")

    for a in (geo, wdg, exc):
        arrow(ax, a, mdl, "r", "l")
    arrow(ax, ana, plan)
    arrow(ax, mdl, femm, "r", "l")
    arrow(ax, plan, femm, "r", "l", rad=0.2)
    arrow(ax, plan, mech, "r", "l")
    arrow(ax, femm, acfe, "b", "t")
    for r in (raw1, raw2, raw3):
        arrow(ax, femm, r, "r", "l")
    arrow(ax, acfe, raw4, "r", "l")
    arrow(ax, mech, raw4, "r", "l")
    arrow(ax, raw1, der1)
    arrow(ax, raw2, der2)
    arrow(ax, raw3, der3)
    arrow(ax, raw4, der3, "r", "l")
    arrow(ax, der3, der4, "b", "t")
    ax.add_patch(FancyArrowPatch((cx[0] + w, 0.16 + h / 2), (cx[4] + w * 0.25, 0.32), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.0, color="#374151", shrinkA=2, shrinkB=2,
                                 connectionstyle="angle,angleA=0,angleB=90,rad=8"))
    arrow(ax, der4, out1, "b", "t")
    ax.text(0.5, -0.005, L("Abgeleitete Größen folgen live aus den Rohdaten: Drehzahl, Verlustdaten, Temperaturen, U_dc, "
                          "Kalibrierung und Betriebsstrategie ändern sie ohne neuen FEMM-Lauf.",
                          "Derived quantities follow live from the raw data: speed, loss data, temperatures, U_dc, "
                          "calibration and operating strategy change them without a new FEMM run."),
            fontsize=8.4, color="#9a3412", ha="center", va="center")
    handles = [FancyBboxPatch((0, 0), 1, 1, fc=KIND[k][0], ec=KIND[k][1]) for k in ("in", "an", "fe", "raw", "der",
                                                                                     "out")]
    ax.legend(handles, L(["Eingabe", "Modellaufbau", "Feldlösung (FE)", "Rohdaten", "abgeleitet", "Ausgabe"],
                        ["Input", "Model building", "Field solution (FE)", "Raw data", "Derived", "Output"]),
              loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=6, fontsize=8.4, frameon=False,
              handlelength=1.4)
    fig.savefig(os.path.join(OUT, "overview_dataflow.png" if lang == "de" else "overview_dataflow_en.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    langs = sys.argv[1:] or ["de"]  # "de" (default), "en" or both
    os.makedirs(OUT, exist_ok=True)
    for lang in langs:
        if lang not in ("de", "en"):
            raise SystemExit(f"unknown language {lang!r} (de, en)")
        dataflow(lang)
