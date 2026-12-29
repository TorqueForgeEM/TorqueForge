"""Figures of the handbook chapter on the AC winding losses (docs/handbook/chapters/135_ac.html).

Run from the project root:  .venv/Scripts/python.exe docs/handbook/make_figures_ac.py [--lang de|en]
(--lang en writes the English variant <name>_en.png for the English handbook; default German.)
No new computation: the data are stored results in ac_methods_speed.json – a hairpin SPMSM (48 slots, 8 poles, ten
hairpins per slot, 50 A on the q axis and open circuit).
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
DPI = 150
FS = 10

COL = {"A": "#C8414B", "B": "#0F7C8C", "B+": "#D9A03F", "C": "#28456E"}


def load(name: str) -> dict:
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig: Figure, name: str) -> None:
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", facecolor="white")
    print("wrote", name)


def style(ax) -> None:
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=FS)


base = load("ac_methods_speed.json")  # A, B from FEMM solutions (program path Model.run); B+, C own runs

TEXT = {
    "de": {
        "one_field": "{m}: eine Feldlösung (FEMM, 48 Lagen)",
        "own_run": "{m}: eigener Lauf je Drehzahl",
        "speed": "Drehzahl [1000 rpm]",
        "excess": r"$P_{AC}-P_{DC}$ des Aktivteils [W]",
        "load": "Last, 50 A",
        "femm48": "{m} (FEMM, 48 Lagen)",
        "line_n2": r", Linie $\propto n^2$",
        "at30k": "{m} (30 000 rpm)",
        "p_ac": r"$P_{AC}$ des Aktivteils [W]",
        "oc": "Leerlauf",
    },
    "en": {
        "one_field": "{m}: one field solution (FEMM, 48 positions)",
        "own_run": "{m}: own run per speed",
        "speed": "Speed [1000 rpm]",
        "excess": r"$P_{AC}-P_{DC}$ of the active part [W]",
        "load": "Load, 50 A",
        "femm48": "{m} (FEMM, 48 positions)",
        "line_n2": r", line $\propto n^2$",
        "at30k": "{m} (30 000 rpm)",
        "p_ac": r"$P_{AC}$ of the active part [W]",
        "oc": "Open circuit",
    },
}


def make(lang: str = "de") -> None:
    """Write the figure; lang "en" writes the English variant <name>_en.png."""
    t = TEXT[lang]
    suffix = "" if lang == "de" else f"_{lang}"
    # ------------------------------------------------------------------ 1) AC excess over the speed, A / B / B+ / C
    fig = Figure(figsize=(10.5, 4.2))
    ax, bx = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    prog = base["program"]
    for m, key in (("A", "hybrid"), ("B", "submodel")):
        sp, ex = np.asarray(prog[key]["curve_speed"]), np.asarray(prog[key]["curve_excess"])
        ax.plot(sp / 1000, ex, color=COL[m], lw=1.8, label=t["one_field"].format(m=m))
    for m, key in (("B+", "iterated"), ("C", "transient")):
        pts = base["load"][key]
        n = np.array([float(k) for k in pts])
        ex = np.array([v["p"] - v["p_dc"] for v in pts.values()])
        ax.plot(n / 1000, ex, "o" if m == "C" else "s", color=COL[m], ms=6 if m == "C" else 8, mfc="none", mew=1.5,
                label=t["own_run"].format(m=m))
    ax.set_xlabel(t["speed"], fontsize=FS)
    ax.set_ylabel(t["excess"], fontsize=FS)
    ax.set_xlim(0, 31)
    ax.set_ylim(bottom=0)
    style(ax)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.text(0.97, 0.04, t["load"], transform=ax.transAxes, ha="right", fontsize=FS)

    oc = prog
    nn = np.linspace(2000, 30000, 80)
    a30 = oc["hybrid"]["open_circuit"]["30000.0"]
    bx.plot(nn / 1000, a30 * (nn / 30000) ** 2, ":", color=COL["A"], lw=1.2)  # A is exactly ∝ n² (one field solution)
    for m, key in (("A", "hybrid"), ("B", "submodel")):
        d = oc[key]["open_circuit"]
        n = np.array([float(k) for k in d])
        bx.plot(n / 1000, list(d.values()), "o", color=COL[m], ms=6,
                label=t["femm48"].format(m=m) + (t["line_n2"] if m == "A" else ""))
    for m, key in (("B+", "iterated"), ("C", "transient")):
        v = base["open_circuit"][key]["30000.0"]["p"]
        bx.plot([30], [v], "o" if m == "C" else "s", color=COL[m], ms=6 if m == "C" else 8, mfc="none", mew=1.5,
                label=t["at30k"].format(m=m))
    bx.set_yscale("log")
    bx.set_xlabel(t["speed"], fontsize=FS)
    bx.set_ylabel(t["p_ac"], fontsize=FS)
    bx.set_xlim(0, 31)
    style(bx)
    bx.legend(fontsize=8.5, loc="lower right")
    bx.text(0.03, 0.93, t["oc"], transform=bx.transAxes, ha="left", fontsize=FS)
    fig.tight_layout()
    save(fig, f"ac_methods_speed{suffix}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", choices=sorted(TEXT), default="de", help="language of the figure texts (default de)")
    make(ap.parse_args().lang)
