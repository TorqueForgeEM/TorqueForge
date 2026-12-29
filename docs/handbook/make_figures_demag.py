"""Figures of the handbook chapter "Entmagnetisierung, Kurzschluss und Magnetverluste" (chapters/155_demag.html).

Run from the project root:  .venv/Scripts/python.exe docs/handbook/make_figures_demag.py [cache.pkl] [--lang de|en]

One FEMM run through the scripting API (torqueforge.api, as in the GUI) of the default IPMSM with a single V
(``Model("ipmsm_v")``, default inputs): the demagnetisation check with the critical current (overcurrent and
short-circuit case, 3 rotor positions over a slot pitch), flux maps up to 1.5·Î_max (short-circuit transient) and a
rotation over a full electrical period (magnet losses). The plots use the program's own evaluation functions (femm.demag, femm.magnet_losses). An optional pickle
path caches the FEMM results between runs. ``--lang en`` writes the English variants (``demag_*_en.png``) with English
texts; the default ``de`` writes the German images.
"""

from __future__ import annotations

import math
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure

from torqueforge.api import Model
from torqueforge.femm.demag import share_along
from torqueforge.femm.magnet_losses import MagnetLossData, magnet_losses
from torqueforge.femm.model import MU0

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
DPI = 150
C1, C2, C3, GREY = "#257de0", "#f47230", "#00b894", "#6b7280"  # categorical slots 1-3, recessive grey
matplotlib.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                            "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6})


args = [a for a in sys.argv[1:]]
LANG = "de"
if "--lang" in args:
    k = args.index("--lang")
    LANG = args[k + 1]
    del args[k:k + 2]
if LANG not in ("de", "en"):
    raise SystemExit(f"unknown language {LANG!r} (de or en)")
EN = LANG == "en"


def tr(de, en):
    """The text in the chosen language."""
    return en if EN else de


def save(fig, name):
    if EN:
        name = name.replace(".png", "_en.png")
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight", facecolor="white")
    print("wrote", name)


def compute():
    model = Model("ipmsm_v")
    # flux maps up to 1.5·Î_max: "Automatic" takes them when they cover the whole short circuit
    model.set_analyses(run_demagnetization=True, run_critical_current=True, demagnetization_positions=3,
                       run_rotation=True, rotation_span="full", run_flux_map=True, flux_map_range=1.5)
    res = model.run(progress=print)
    return {"demag": res.critical_current_result, "ev": res.demagnetization, "rotation": res.rotation,
            "magloss": res.magnet_losses, "summary": res.summary_text()}


cache = args[0] if args else None
if cache and os.path.exists(cache):
    with open(cache, "rb") as fh:
        data = pickle.load(fh)
else:
    data = compute()
    if cache:
        with open(cache, "wb") as fh:
            pickle.dump(data, fh)
print(data["summary"])
res, ev, sw = data["demag"], data["ev"], data["rotation"]
d = ev.data
u = res.current_unit

# ---------------------------------------------------------------- 1. working points on the demagnetisation line
hk = ev.hk
hc = res.hc
mu_r = res.mu_r
h = np.linspace(-1.6 * max(hk, hc), 0.05 * hc, 600)
fig = Figure(figsize=(6.6, 4.0))
ax = fig.add_subplot()
b_line = MU0 * mu_r * (h + hc)
j_line = b_line - MU0 * h  # intrinsic polarisation of the linear model
ok = h >= -hk
ax.plot(h[ok] / 1e3, b_line[ok], color="black", lw=1.6, label=tr("B(H) – lineare Gerade (FEMM)", "B(H) – linear line (FEMM)"))
ax.plot(h[ok] / 1e3, j_line[ok], color="black", lw=1.2, ls="--", label="J(H) = B − μ0·H")
ax.plot(h[~ok] / 1e3, b_line[~ok], color=GREY, lw=1.0, ls=":")
ax.axvline(-hk / 1e3, color="#b91c1c", lw=1.0)
ax.text(-hk / 1e3 + 25, -0.35, f"−H_k = −{d.knee:g}·H_cJ({res.temp:g} °C)\n= {-hk / 1e3:.0f} kA/m", color="#b91c1c",
        fontsize=9, va="top")
for name, col, lab in (("noload", C1, tr("Leerlauf", "no load")),
                      ("overcurrent", C2, tr("Überstrom", "overcurrent") + f" −i_d = {res.k_oc:g}·Î_max")):
    hp = np.nanmin(res.cases[name].hpar, axis=0)
    ax.scatter(hp / 1e3, MU0 * mu_r * (hp + hc), s=9, color=col, alpha=0.6, lw=0, label=tr("Elemente: ", "elements: ") + lab)
ax.set_xlabel(tr("H∥ längs der Magnetisierung [kA/m] (ungünstigste Rotorlage)",
                 "H∥ along the magnetisation [kA/m] (worst rotor position)"))
ax.set_ylabel("B∥ [T]")
hmin = min(float(np.nanmin(res.cases[n].hpar)) for n in ("noload", "overcurrent"))
ax.set_xlim(min(hmin, -hk) / 1e3 - 60, 0.08 * hc / 1e3)
ax.set_ylim(bottom=min(0.0, float(MU0 * mu_r * (hmin + hc))) - 0.05)
ax.legend(fontsize=8.5, loc="upper left", frameon=False)
save(fig, "demag_bh.png")

# ---------------------------------------------------------------- 2. share along the cases, critical current
fig = Figure(figsize=(7.2, 3.4))
axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.28})
for j, ax in enumerate(axes):
    for c, col in zip(ev.cases, (C2, C3, C1), strict=False):
        cur, share, solved, at = share_along(res, c.name, hk)
        ax.plot(cur, 100 * share, color=col, lw=2, label=f"{c.label}")
        ax.plot(solved, 100 * at, "o", ms=5, color=col, mec="white", mew=1.0)
        if math.isfinite(c.crit_current):
            ax.axvline(c.crit_current, color=col, lw=0.9, ls="--")
    ax.axhline(100 * ev.tolerance, color="#b91c1c", lw=0.9)
    ax.axvline(res.i_rated, color=GREY, lw=0.9, ls=":")
    ax.set_xlabel(tr("Strombetrag |i| längs des Lastfalls", "current |i| along the load case") + f" [{u}]")
axes[0].text(res.i_rated, 50, " Î_max", color=GREY, fontsize=8.5)
axes[0].set_ylabel(tr("entmagnetisierter Volumenanteil [%]", "demagnetised volume share [%]"))
axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
crit = [c.crit_current for c in ev.cases if math.isfinite(c.crit_current)]
if crit:
    axes[1].text(min(crit) - 2, 9.6, "I_c = " + " / ".join(f"{i:.0f}" for i in crit) + f" {u}", fontsize=8.5,
                 rotation=90, va="top", ha="right")
axes[1].set_xlim(0.5 * res.i_rated, 1.25 * res.i_rated)
axes[1].set_ylim(0, 10)
axes[1].text(0.52 * res.i_rated, 100 * ev.tolerance + 0.2, tr("Toleranz", "tolerance") + f" {100 * ev.tolerance:g} %", color="#b91c1c",
             fontsize=8.5)
save(fig, "demag_share.png")

# ---------------------------------------------------------------- 3. short-circuit transient
sc = res.short_circuit
if sc is not None and sc.t is not None:
    fig = Figure(figsize=(6.6, 3.2))
    ax = fig.add_subplot()
    t = 1e3 * np.asarray(sc.t)
    ax.plot(t, sc.i_d, color=C1, lw=2, label="i_d")
    ax.plot(t, sc.i_q, color=C2, lw=2, label="i_q")
    k = int(np.argmin(sc.i_d))
    ax.plot([t[k]], [sc.i_d[k]], "o", ms=7, color=C1, mec="white", mew=1.2)
    ax.annotate(tr("gelöste Spitze", "solved peak") + f" i_d = {sc.peak_id:.0f} {u}", (t[k], sc.i_d[k]), xytext=(12, -4),
                textcoords="offset points", fontsize=8.5)
    ax.axhline(-res.k_oc * res.i_rated, color=GREY, lw=0.9, ls=":")
    ax.text(t[-1], -res.k_oc * res.i_rated, f"−{res.k_oc:g}·Î_max ", ha="right", va="bottom", fontsize=8.5,
            color=GREY)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel(tr("Strom", "current") + f" [{u}]")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "demag_shortcircuit.png")
    print(f"short circuit: method {sc.method}, n = {sc.speed_rpm:.0f} rpm, R = {sc.r_phase * 1e3:.4g} mOhm, "
          f"pre ({sc.i_d0:.1f}, {sc.i_q0:.1f}), peak ({sc.peak_id:.1f}, {sc.peak_iq:.1f}), solutions {sc.solutions}")

# ---------------------------------------------------------------- 4. magnet losses vs segmentation
if sw is not None:
    base = data["magloss"].data  # conductivity of the grade (Materials), as the program uses it
    segs = np.arange(1, 9)
    rows = {}
    for n_ax in (1, 4, 10):
        rows[n_ax] = [magnet_losses(sw, MagnetLossData(conductivity_ms_m=base.conductivity_ms_m, segments_width=n,
                                                       segments_axial=n_ax)) for n in segs]
    fig = Figure(figsize=(6.6, 3.4))
    ax = fig.add_subplot()
    for (n_ax, rr), col in zip(rows.items(), (C1, C2, C3), strict=True):
        ax.plot(segs, [r.total for r in rr], "o-", color=col, lw=2, ms=5, label=f"N_ax = {n_ax}")
    ax.plot(segs, [r.total_2d for r in rows[1]], "s--", color=GREY, lw=1.2, ms=4, label=tr("2D ohne Endkorrektur", "2D without end correction"))
    ax.set_xlabel(tr("Segmente über die Magnetbreite N_c", "segments across the magnet width N_c"))
    ax.set_ylabel(tr("Magnetverluste [W]", "magnet losses [W]"))
    ax.set_yscale("log")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "demag_magloss_seg.png")
    r0 = rows[1][0]
    print(f"magnet losses at {r0.speed_rpm:.0f} rpm ({r0.frequency_hz:.0f} Hz), sigma {base.conductivity_ms_m} MS/m: "
          f"total {r0.total:.2f} W, 2D {r0.total_2d:.2f} W, dominant order {r0.dominant_order}, delta "
          f"{r0.skin_depth_mm:.1f} mm, loops {r0.current_scale_mm:.1f} mm, warnings {r0.warnings}")
    for n_ax, rr in rows.items():
        print(n_ax, [round(r.total, 3) for r in rr])

for c in ev.cases:
    print(f"{c.label}: i_d {c.i_d:.1f} i_q {c.i_q:.1f} share {100 * c.demag_share:.3f} % margin "
          f"{c.min_margin / 1e3:.1f} kA/m crit {c.crit_current:.1f} confirmed {c.crit_confirmed} solved {c.solved}")
print(f"T {res.temp} hk {hk / 1e3:.1f} kA/m hc {hc / 1e3:.1f} kA/m mu_r {mu_r} grade {d.label} Imax {res.i_rated}")
