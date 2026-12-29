"""Figures of the updated handbook chapters (efficiency map, drive-cycle losses): method diagrams, no data.

Run from the project root:  .venv/Scripts/python.exe docs/handbook/make_figures_upd.py [--lang de|en]
(--lang en writes the English variant upd_effmap_flow_en.png for the English handbook; default German.)

upd_effmap_flow.png – the order of the efficiency-map computation as in the code:
  femm/runner.py (StudyRunner.loss_map_jobs) -> femm/efficiency.py (LossMapResult.fine_grids, _envelope,
  _iso_torque_candidates, _efficiency_maps: evaluate / objectives / blend of the field levels) -> EfficiencyMap
  -> loadprofile.evaluate (drive-cycle losses).
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
DPI = 150
FEMM = "#DCE8F5"  # FEMM solutions
LIVE = "#FBE9D2"  # evaluated without FEMM (live)
EDGE = "#4A4A4A"


LINE = 0.19  # [inch] one line of 10-pt text (line spacing 1.3)


STEPS_DE = [  # (title, text lines, code, colour, note on the preset Ultra fast)
    ("1  Verlustkennfeld (FEMM 2D, multistatisch)",
     ["je Punkt (Î, γ [, i_f]) des Gitters N_pos Rotorlagen, Stromvektor",
      "im Rotor fest → Mittel von T, ψ_d, ψ_q und Verlustintegrale S",
      "(Statorzähne, -joch, Rotor; Magnete, Bandage, Keile)"],
     "femm/runner.py: loss_map_jobs → LossMapResult", FEMM,
     "Ultra fast: nur T, ψ_d, ψ_q (S = 0)"),
    ("2  Feine Interpolation",
     ["Splines über (Î, γ) und entlang i_f (81 Stufen je I_f,max);",
      "polar 161 Ströme × 0,2° (mit Erregung 1°), kartesisch i_d × i_q"],
     "LossMapResult.fine_grids", LIVE, ""),
    ("3  Grenzkennlinie und Raster",
     ["ω_max je Punkt aus der Spannungsgrenze, T_env(ω);",
      "80 Drehzahlen × 80 Drehmomente 0 … max T_env"],
     "efficiency.py: _envelope", LIVE, ""),
    ("4  Iso-Drehmoment-Kandidaten",
     ["Kreuzungen T = T_j entlang I (polar) und i_q (kartesisch),",
      "alle Größen linear auf den Kreuzungspunkt interpoliert"],
     "efficiency.py: _iso_torque_candidates", LIVE, ""),
    ("5  Betriebsstrategie je (n, T)",
     ["Verluste bei f_1 = n p/60, zulässig nur innerhalb der Spannungsgrenze;",
      "Minimum der Zielfunktion J (MTPA, gewichtet, ME, CF);",
      "i_f: Parabel durch die Stufenminima, Überblendung"],
     "efficiency.py: _efficiency_maps (evaluate)", LIVE, "Ultra fast: nur MTPA"),
    ("6  Wirkungsgradkennfeld je Strategie",
     ["η = 100 P_mech/(P_mech + P_loss) mit allen Verlusten;",
      "Generatorteil aus gelösten Punkten, fürs Lastprofil sonst gespiegelt"],
     "EfficiencyMap – mit dem Projekt gespeichert", LIVE, ""),
    ("7  Verluste entlang des Lastprofils",
     ["Interpolation je Stützstelle, Energien mit Trapezgewichten"],
     "loadprofile.evaluate – bei Run Analyses", LIVE, ""),
]
STEPS_EN = [
    ("1  Loss map (FEMM 2D, multistatic)",
     ["per grid point (Î, γ [, i_f]) N_pos rotor positions, current vector",
      "fixed in the rotor → mean of T, ψ_d, ψ_q and loss integrals S",
      "(stator teeth, yoke, rotor; magnets, sleeve, wedges)"],
     "femm/runner.py: loss_map_jobs → LossMapResult", FEMM,
     "Ultra fast: only T, ψ_d, ψ_q (S = 0)"),
    ("2  Fine interpolation",
     ["splines over (Î, γ) and along i_f (81 levels per I_f,max);",
      "polar 161 currents × 0.2° (with excitation 1°), Cartesian i_d × i_q"],
     "LossMapResult.fine_grids", LIVE, ""),
    ("3  Limit curve and grid",
     ["ω_max per point from the voltage limit, T_env(ω);",
      "80 speeds × 80 torques 0 … max T_env"],
     "efficiency.py: _envelope", LIVE, ""),
    ("4  Iso-torque candidates",
     ["crossings T = T_j along I (polar) and i_q (Cartesian),",
      "all quantities interpolated linearly to the crossing point"],
     "efficiency.py: _iso_torque_candidates", LIVE, ""),
    ("5  Operating strategy per (n, T)",
     ["losses at f_1 = n p/60, admissible only within the voltage limit;",
      "minimum of the objective J (MTPA, weighted, ME, CF);",
      "i_f: parabola through the level minima, blending"],
     "efficiency.py: _efficiency_maps (evaluate)", LIVE, "Ultra fast: MTPA only"),
    ("6  Efficiency map per strategy",
     ["η = 100 P_mech/(P_mech + P_loss) with all losses;",
      "generator part from solved points, otherwise mirrored for the load profile"],
     "EfficiencyMap – saved with the project", LIVE, ""),
    ("7  Losses along the load profile",
     ["interpolation per sample point, energies with trapezoidal weights"],
     "loadprofile.evaluate – on Run Analyses", LIVE, ""),
]
STEPS = {"de": STEPS_DE, "en": STEPS_EN}
LEGEND = {"de": ("FEMM-Lösungen", "ohne FEMM (Sekunden)"), "en": ("FEMM solutions", "without FEMM (seconds)")}


def effmap_flow(lang: str = "de"):
    """Flow of the efficiency-map computation: one box per step (title, text lines, the code), arrows between.

    lang "en" writes the English variant upd_effmap_flow_en.png."""
    steps = STEPS[lang]
    gap, pad = 0.28, 0.12
    heights = [pad + 0.26 + LINE * (len(lines) + 1) + pad for _t, lines, *_ in steps]
    width = 7.0
    total = sum(heights) + gap * (len(steps) - 1) + 0.45
    fig = Figure(figsize=(width, total))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, total)
    ax.axis("off")
    x0, w = 0.08, width - 0.16
    top = total - 0.05
    for (title, lines, code, color, note), h in zip(steps, heights, strict=True):
        ax.add_patch(FancyBboxPatch((x0, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=color, ec=EDGE, lw=1.0))
        y = top - pad
        ax.text(x0 + 0.15, y, title, ha="left", va="top", fontsize=11, weight="bold")
        if note:
            ax.text(x0 + w - 0.15, y, note, ha="right", va="top", fontsize=10, style="italic", color="#7A4A10")
        y -= 0.26
        for line in lines:
            ax.text(x0 + 0.15, y, line, ha="left", va="top", fontsize=10)
            y -= LINE
        ax.text(x0 + 0.15, y, code, ha="left", va="top", fontsize=9.5, family="monospace", color="#444444")
        if title[0] != "7":
            ax.add_patch(FancyArrowPatch((width / 2, top - h - 0.01), (width / 2, top - h - gap + 0.01),
                                         arrowstyle="-|>", mutation_scale=14, lw=1.2, color=EDGE))
        top -= h + gap
    for k, (c, t) in enumerate(zip((FEMM, LIVE), LEGEND[lang], strict=True)):
        x = 0.1 + 3.0 * k
        ax.add_patch(FancyBboxPatch((x, 0.1), 0.25, 0.16, boxstyle="round,pad=0,rounding_size=0.03", fc=c, ec=EDGE,
                                    lw=0.8))
        ax.text(x + 0.35, 0.18, t, va="center", fontsize=10)
    os.makedirs(OUT, exist_ok=True)
    name = "upd_effmap_flow.png" if lang == "de" else f"upd_effmap_flow_{lang}.png"
    fig.savefig(os.path.join(OUT, name), dpi=DPI, facecolor="white")
    print("wrote", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", choices=sorted(STEPS), default="de", help="language of the figure texts (default de)")
    effmap_flow(ap.parse_args().lang)
