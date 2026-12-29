"""Uniform data sheet (PDF, A4) of a soft magnetic material of the database: properties, basis of the data, B–H curve, measured
losses with the loss model the tool uses (coefficients over B) and the coefficients of every loss model."""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from torqueforge.materials import MU0, femm_curve
from torqueforge.materials.lossfit import MODEL_LABELS, MODELS, evaluate

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
ACCENT = "#2a78d6"
FREQ_RAMP = LinearSegmentedColormap.from_list("freq", ["#9cc3f0", "#2a78d6", "#0b2f5e"])  # sequential: frequency
A4 = (8.27, 11.69)


def _style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.grid(True, which="minor", color=GRID, lw=0.3, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _fmt(v, unit="", digits=4):
    if v is None or v == "" or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}g}{unit}"
    return f"{v}{unit}"


def _table(fig, x, y, rows, w_key=0.19, size=7.5, dy=0.0175, width=0.42):
    for k, v in rows:
        fig.text(x, y, k, fontsize=size, color=INK2, va="top")
        lines = textwrap.wrap(str(v), int(width * 120)) or [""]
        for i, line in enumerate(lines):
            fig.text(x + w_key, y - i * dy * 0.85, line, fontsize=size, color=INK, va="top")
        y -= dy * (0.85 * (len(lines) - 1) + 1)
    return y


def _header(fig, rec, page, pages, fitted: bool = True):
    fig.patches.append(plt.Rectangle((0, 0.945), 1, 0.055, transform=fig.transFigure, color="#0b2f5e", zorder=0))
    fig.text(0.05, 0.972, rec["name"], fontsize=16, color="white", weight="bold", va="center")
    fig.text(0.95, 0.979, rec["manufacturer"], fontsize=9, color="white", ha="right", va="center")
    fig.text(0.95, 0.962, rec.get("family", ""), fontsize=7.5, color="#cfe0f7", ha="right", va="center")
    fig.text(0.05, 0.018, f"TorqueForge material database · {rec['id']} · typical values, not guaranteed"
             "" + ("; loss models fitted by TorqueForge." if fitted else "."), fontsize=6.2,
             color=MUTED)
    fig.text(0.95, 0.018, f"{page}/{pages}", fontsize=6.5, color=MUTED, ha="right")


def _props(rec) -> list[tuple[str, str]]:
    d = rec.get("thickness_mm", 0.0)
    rows = [("Category", "lamination" if rec.get("category") == "lamination" else "solid material"),
            ("Designation", rec.get("trade_name", rec["name"])),
            ("Thickness", f"{d:g} mm" if d else "solid"),
            ("Density", _fmt(rec.get("density"), " kg/m³")),
            ("Resistivity", _fmt(rec.get("resistivity_uohm_m"), " μΩm", 3)),
            ("Conductivity", _fmt(rec.get("conductivity_ms_m") or None, " MS/m", 3)),
            ("Stacking factor", _fmt(rec.get("stacking"), "", 3) + (" (typical)" if d else "")),
            ("Yield strength Rp0.2", _fmt(rec.get("yield_strength_mpa"), " MPa")),
            ("Young's modulus", _fmt(rec.get("youngs_modulus_gpa"), " GPa")
             + (" (typical)" if rec.get("youngs_modulus_typical") else "")),
            ("Thermal conductivity", _fmt(rec.get("thermal_conductivity"), " W/(m·K)", 3)),
            ("Temperature of the data", _fmt(rec.get("temperature_c"), " °C"))]
    if rec.get("annealing"):
        rows.append(("Annealing", rec["annealing"]))
    return rows


def _key_losses(rec) -> list[tuple[str, str]]:
    from torqueforge.materials import from_dict

    m = from_dict(rec)
    out = []
    for b, f in ((1.0, 50), (1.5, 50), (1.0, 400), (1.0, 1000)):
        p = m.p_at(b, f)
        if p is not None:
            out.append((f"P {b:g} T / {f} Hz", f"{p:.3g} W/kg"))
    return out


def _source(rec) -> list[tuple[str, str]]:
    s = rec.get("source", {})
    rows = [("Material", rec["manufacturer"]), ("Kind", s.get("kind", "–"))]
    if s.get("document"):
        rows.append(("Reference", s["document"]))
    if s.get("url"):
        rows.append(("URL", s["url"]))
    return rows


def _points(rec) -> str:
    """What the points of the figures are: measured data, or the typical values of a generic (averaged) grade."""
    return "measured" if "measured" in rec.get("source", {}).get("kind", "") else "typical values"


def _bh_axes(fig, rec):
    h, b = np.asarray(rec["bh"]["H"], float), np.asarray(rec["bh"]["B"], float)
    hf, bf = femm_curve(h, b)
    keep = h > 0
    ext = hf > h.max() * 1.0001
    for k, (box, log) in enumerate((([0.09, 0.3, 0.39, 0.205], True), ([0.57, 0.3, 0.37, 0.205], False))):
        ax = fig.add_axes(box)
        sel = hf > 0 if log else hf <= h.max() * 1.0001
        ax.plot(hf[sel], bf[sel], color=ACCENT, lw=1.6, label="B–H curve for FEMM")
        if log and ext.any():
            ax.plot(hf[ext], bf[ext], color="white", lw=2.2)
            ax.plot(hf[ext], bf[ext], color=ACCENT, lw=1.2, ls=(0, (3, 2)), label="extrapolated (saturation)")
        ax.plot(h[keep], b[keep], "o", ms=3.0, mfc="white", mec=INK, mew=0.8, label=_points(rec))
        if log:
            ax.set_xscale("log")
        else:
            h95 = float(np.interp(0.95 * b.max(), bf, hf))  # the knee readable: 3 × H at 95 % of the top B
            ax.set_xlim(0, min(h.max(), 3 * h95) * 1.02)
            ax.set_ylim(0, None)
        ax.set_xlabel("H [A/m]", fontsize=8)
        ax.set_ylabel("B [T]", fontsize=8)
        ax.set_title("Initial magnetisation curve" + (" (log H)" if log else " (range of the data)"), fontsize=9,
                     color=INK, loc="left")
        _style(ax)
        if k == 0:
            ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax2 = fig.add_axes([0.09, 0.06, 0.85, 0.18])
    mu = bf[1:] / (MU0 * hf[1:])
    ax2.plot(bf[1:], mu, color=ACCENT, lw=1.6)
    ax2.set_xlabel("B [T]", fontsize=8)
    ax2.set_ylabel("μr = B/(μ0·H)", fontsize=8)
    ax2.set_title("Relative permeability", fontsize=9, color=INK, loc="left")
    ax2.set_xlim(0, max(b.max(), 0.1) + 0.2)
    _style(ax2)
    fig.text(0.09, 0.535, f"B–H curve: {rec['bh'].get('note', '')}", fontsize=7, color=INK2)


def _loss_page(pdf, rec, pages):
    fig = plt.figure(figsize=A4)
    _header(fig, rec, 2, pages)
    data = rec["loss_data"]
    models = rec.get("loss_models", {})
    ax = fig.add_axes([0.1, 0.5, 0.84, 0.4])
    fs = sorted(c["f"] for c in data)
    norm = (lambda f: 0.5) if len(fs) == 1 else (lambda f: np.log(f / fs[0]) / np.log(fs[-1] / fs[0]))
    name = "bertotti_b" if "bertotti_b" in models else "bertotti"  # the tool's loss model
    bert = models.get(name)
    for c in sorted(data, key=lambda c: c["f"]):
        col = FREQ_RAMP(0.15 + 0.85 * norm(c["f"]))
        ax.semilogy(c["B"], c["P"], "o", ms=3.4, color=col, mec="white", mew=0.5, zorder=3)
        if bert:
            bb = np.linspace(max(0.05, min(c["B"])), min(max(c["B"]), bert["b_max"]), 60)
            ax.semilogy(bb, evaluate(name, bert, bb, c["f"]), color=col, lw=1.3, zorder=2)
        b_end = min(max(c["B"]), bert["b_max"]) if bert else max(c["B"])
        p_end = float(evaluate(name, bert, b_end, c["f"])) if bert else c["P"][int(np.argmax(c["B"]))]
        ax.annotate(f"{c['f']:g} Hz", (b_end, p_end), xytext=(4, 0), textcoords="offset points", fontsize=6,
                    color=INK2, va="center")
    const = models.get("bertotti")
    if const:
        ax.axvline(const["b_max"], color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.text(const["b_max"], ax.get_ylim()[0], "fit range of the constant models ", fontsize=6.5, color=MUTED,
                va="bottom", ha="right")
    ax.set_xlabel("B (peak) [T]", fontsize=8)
    ax.set_ylabel("Specific loss P [W/kg]", fontsize=8)
    ax.set_title(f"Specific loss: {_points(rec)} (points) and the tool's loss model" + (", coefficients over B" if name ==
                 "bertotti_b" else "") + " (lines)", fontsize=9, color=INK, loc="left")
    _style(ax)
    y = 0.42
    fig.text(0.1, y, "Loss models (sinusoidal flux density, B peak value [T], f [Hz], P [W/kg])", fontsize=9,
             color=INK, weight="bold")
    y -= 0.025
    for name in MODELS:
        m = models.get(name)
        if not m:
            continue
        if name in ("bertotti", "bertotti_classic"):
            coef = (f"k_h = {m['k_h']:.4g}   α = {m['alpha']:.3g}   k_c = {m['k_c']:.4g}   k_e = {m['k_e']:.4g}"
                    + ("   (k_c = π²σd²/6ρ)" if name == "bertotti_classic" else ""))
            eq = "P = k_h·f·B^α + k_c·(f·B)² + k_e·(f·B)^1.5"
        elif name == "steinmetz":
            coef = f"k = {m['k']:.4g}   a = {m['a']:.4g}   b = {m['b']:.4g}"
            eq = "P = k·f^a·B^b"
        else:
            coef = (f"α = {m.get('alpha', 2.0):.3g}   table k_h(B), k_c(B), k_e(B) from {m['B'][0]:g} to "
                    f"{m['B'][-1]:g} T (below), constant outside")
            eq = "P = k_h(B)·f·B^α + k_c(B)·(f·B)² + k_e(B)·(f·B)^1.5"
        fig.text(0.1, y, MODEL_LABELS[name], fontsize=8, color=INK, weight="bold")
        out = (f"; above: {100 * m['rms_out']:.0f} % / {100 * m['max_out']:.0f} % ({m['n_out']} points, "
               "extrapolated)") if m.get("n_out") else ""
        fig.text(0.94, y, f"rms / max {100 * m['rms_rel']:.1f} % / {100 * m['max_rel']:.0f} % "
                 f"({m['n']} points, B ≤ {m['b_max']:.2f} T){out}", fontsize=6.6, color=INK2, ha="right")
        fig.text(0.12, y - 0.016, eq, fontsize=7.5, color=INK2, family="DejaVu Sans Mono")
        fig.text(0.12, y - 0.031, coef, fontsize=7.5, color=INK, family="DejaVu Sans Mono")
        y -= 0.052
    if "bertotti_b" in models:
        m = models["bertotti_b"]
        fig.text(0.1, y, "Coefficients over B (bertotti_b)", fontsize=8, color=INK, weight="bold")
        n = len(m["B"])
        per_col = int(np.ceil(n / 2)) if n > 10 else n
        for col in range(int(np.ceil(n / per_col))):
            x, yy = 0.1 + col * 0.43, y - 0.018
            fig.text(x, yy, f"{'B [T]':>6}{'k_h':>11}{'k_c':>11}{'k_e':>11}", fontsize=6.6, color=INK2,
                     family="DejaVu Sans Mono")
            for i in range(col * per_col, min(n, (col + 1) * per_col)):
                yy -= 0.012
                fig.text(x, yy, f"{m['B'][i]:6.2f}{m['k_h'][i]:11.4g}{m['k_c'][i]:11.4g}{m['k_e'][i]:11.4g}",
                         fontsize=6.6, color=INK, family="DejaVu Sans Mono")
    pdf.savefig(fig)
    plt.close(fig)


def render(rec: dict, path: str) -> None:
    pages = 2 if rec.get("loss_data") else 1
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=A4)
        _header(fig, rec, 1, pages)
        fig.text(0.05, 0.915, "Properties", fontsize=10, color=INK, weight="bold")
        y = _table(fig, 0.05, 0.89, _props(rec), width=0.25)
        losses = _key_losses(rec) if rec.get("loss_data") else []
        if losses:
            fig.text(0.05, y - 0.012, "Specific loss (" + ("measured, typical" if "measured" in _points(rec) else "typical") + ")", fontsize=10, color=INK, weight="bold")
            _table(fig, 0.05, y - 0.037, losses, width=0.25)
        fig.text(0.53, 0.915, "Basis of the data", fontsize=10, color=INK, weight="bold")
        y = _table(fig, 0.53, 0.89, _source(rec), w_key=0.13, width=0.27)
        notes = rec.get("source", {}).get("notes", [])
        if notes:
            fig.text(0.53, y - 0.012, "Notes", fontsize=10, color=INK, weight="bold")
            y -= 0.037
            for n in notes:
                for i, line in enumerate(textwrap.wrap(n, 62)):
                    fig.text(0.53 + (0.012 if i else 0), y, ("• " if i == 0 else "") + line, fontsize=7,
                             color=INK, va="top")
                    y -= 0.015
        _bh_axes(fig, rec)
        pdf.savefig(fig)
        plt.close(fig)
        if pages == 2:
            _loss_page(pdf, rec, pages)


# ---------------------------------------------------------------------------------------------- magnets
MAGNET_TEMPS = (20, 60, 80, 100, 120, 150, 180, 200, 220)  # [°C] of the curves and the table (up to T_w max)
FERRITE_TEMPS = (-40, -20, 0, 20, 60, 100, 150)  # ferrite: H_cJ falls with the temperature – the cold end matters


def _magnet_at(rec: dict, t: float) -> tuple[float, float]:
    """(B_r [T], H_cJ [A/m]) at temperature t with the reversible coefficients."""
    br = rec["br_t"] * (1 + rec["alpha_br"] / 100 * (t - 20))
    hcj = rec["hcj_ka_m"] * 1e3 * (1 + rec["alpha_hcj"] / 100 * (t - 20))
    return br, hcj


def magnet_temperature_table(rec: dict, temps) -> tuple[str, list[str], str]:
    """(header, rows, note) of the table over temperature. Its H_cB is the value of the linear model,
    min(B_r/(μ0·μr), H_cJ) – neither the catalogue minimum H_cB of the properties (usually lower) nor the B = 0 point of
    the drawn curves (their schematic knee bends B to 0 from 0.95·H_cJ)."""
    header = f"{'T [°C]':>8}{'B_r [T]':>12}{'H_cJ [kA/m]':>14}{'H_cB,lin [kA/m]':>18}"
    rows = []
    for t in temps:
        br, hcj = _magnet_at(rec, t)
        hcb = min(br / (MU0 * rec["mu_r"]), hcj)
        rows.append(f"{t:>8}{br:>12.3f}{hcj / 1e3:>14.0f}{hcb / 1e3:>18.0f}")
    note = ("H_cB,lin = min(B_r / (μ0·μr), H_cJ): the linear model without the schematic knee of the curves – not the "
            "catalogue minimum H_cB of the properties.")
    return header, rows, note


def render_magnet(rec: dict, path: str) -> None:
    """One page: properties, basis of the data, demagnetisation curves (linear model from the values above) and a
    table over temperature."""
    ferrite = rec.get("material") == "Ferrite"
    temps = list(FERRITE_TEMPS) if ferrite else [t for t in MAGNET_TEMPS if t <= rec["tw_max_c"] + 1e-9]
    mu_r = rec["mu_r"]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=A4)
        sub = ("raised coercivity" if rec["temperature_class"] == "H" else "standard") if ferrite \
            else f"temperature class {rec['temperature_class']}"
        _header(fig, rec | {"family": f"{rec['family']} · {sub}"}, 1, 1, fitted=False)
        fig.text(0.05, 0.915, "Properties (20 °C)", fontsize=10, color=INK, weight="bold")
        tol = (f" ({rec['br_min_t']:.3f} … {rec['br_max_t']:.3f} T)" if rec.get("br_min_t") else "")
        rows = [("Remanence B_r (typ.)", f"{rec['br_t']:.3f} T{tol}"),
                ("Coercivity H_cB (min.)", f"{rec['hcb_ka_m']:g} kA/m"),
                ("Intrinsic coercivity H_cJ (min.)", f"{rec['hcj_ka_m']:g} kA/m"),
                ("(BH)max (typ.)", f"{rec['bhmax_kj_m3']:g} kJ/m³"),
                ("Recoil permeability μr", f"{mu_r:.3f}"),
                ("α(B_r)", f"{rec['alpha_br']:g} %/K"), ("α(H_cJ)", f"{rec['alpha_hcj']:g} %/K"),
                ("Max. working temperature", f"{rec['tw_max_c']:g} °C"),
                ("Density", _fmt(rec.get("density"), " kg/m³")),
                ("Resistivity ⊥ / ∥", "≈ 10⁸ µΩm (insulator)" if ferrite else
                 f"{rec['resistivity_perp_uohm_m']:g} / {rec['resistivity_par_uohm_m']:g} µΩm"),
                ("Conductivity (⊥, eddy currents)", "0 (no eddy currents)" if ferrite else
                 _fmt(rec.get("conductivity_ms_m"), " MS/m", 3)),
                ("Curie temperature", _fmt(rec.get("curie_c"), " °C")),
                ("Flexural strength", _fmt(rec.get("flexural_strength_mpa"), " MPa")),
                *([("Tensile / compressive strength", (f"{rec['tensile_strength_mpa']:g} / "
                    f"{rec['compressive_strength_mpa']:g} MPa"))] if rec.get("tensile_strength_mpa") else []),
                *([("Hardness", _fmt(rec["hardness_hv"], " HV"))] if rec.get("hardness_hv") else [])]
        _table(fig, 0.05, 0.89, rows, w_key=0.22, width=0.24)
        fig.text(0.55, 0.915, "Basis of the data", fontsize=10, color=INK, weight="bold")
        y = _table(fig, 0.55, 0.89, _source(rec), w_key=0.12, width=0.27)
        fig.text(0.55, y - 0.012, "Notes", fontsize=10, color=INK, weight="bold")
        y -= 0.037
        for n in rec["source"].get("notes", []):
            for i, line in enumerate(textwrap.wrap(n, 60)):
                fig.text(0.55 + (0.012 if i else 0), y, ("• " if i == 0 else "") + line, fontsize=7, color=INK,
                         va="top")
                y -= 0.015
        top = min(0.52, y - 0.06)  # below the notes
        ax = fig.add_axes([0.1, 0.27, 0.84, top - 0.27])
        h_end = max(_magnet_at(rec, t)[1] for t in temps) * 1.08
        for i, t in enumerate(temps):
            br, hcj = _magnet_at(rec, t)
            col = FREQ_RAMP(0.15 + 0.85 * i / max(len(temps) - 1, 1))
            hk = 0.95 * hcj  # schematic knee: J linear down to 0.95·H_cJ, then to 0 at H_cJ
            h = np.linspace(0, hk, 50)
            j = br + MU0 * (mu_r - 1) * (-h)
            hj = np.concatenate([h, [hcj]])
            jj = np.concatenate([j, [0.0]])
            bb = jj - MU0 * hj
            ax.plot(-hj / 1e3, jj, color=col, lw=1.0, ls=(0, (3, 2)))
            ax.plot(-hj / 1e3, bb, color=col, lw=1.6, label=f"{t} °C")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlim(-h_end / 1e3, 0)
        ax.set_ylim(0.0, rec["br_t"] * 1.12)  # second quadrant
        ax.set_xlabel("H [kA/m]", fontsize=8)
        ax.set_ylabel("B (solid), J (dashed) [T]", fontsize=8)
        ax.set_title("Demagnetisation curves – linear model from the values above (knee schematic)",
                     fontsize=9, color=INK, loc="left", pad=16)
        _style(ax)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.99), ncol=len(temps),
                  borderaxespad=0.0)
        fig.text(0.1, 0.235, "Over temperature (reversible coefficients)", fontsize=9, color=INK, weight="bold")
        y = 0.21
        header, lines, note = magnet_temperature_table(rec, temps)
        fig.text(0.1, y, header, fontsize=7, color=INK2, family="DejaVu Sans Mono")
        for line in lines:
            y -= 0.014
            fig.text(0.1, y, line, fontsize=7, color=INK, family="DejaVu Sans Mono")
        fig.text(0.1, y - 0.02, note, fontsize=6.5, color=INK2, va="top")
        pdf.savefig(fig)
        plt.close(fig)


WEDGE_STRENGTH = {"yield": "Yield strength R_p0.2", "tensile": "Tensile strength", "flexural": "Flexural strength"}


def render_wedge(rec: dict, path: str, others: list[dict] = ()) -> None:
    """One page: properties (mechanics, electromagnetics, thermal), source and notes, and the material among the
    other wedge materials (strength over density, conductivity marked)."""
    from torqueforge.materials import WEDGE_CATEGORIES

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=A4)
        _header(fig, rec | {"manufacturer": WEDGE_CATEGORIES.get(rec["category"], rec["category"])}, 1, 1,
                fitted=False)
        fig.text(0.05, 0.915, "Properties (20 °C)", fontsize=10, color=INK, weight="bold")
        sigma = rec.get("conductivity_ms_m") or 0.0
        rows = [("Material", rec.get("trade_name", rec["name"])),
                ("Category", WEDGE_CATEGORIES.get(rec["category"], rec["category"])),
                ("Density", _fmt(rec.get("density"), " kg/m³")),
                ("Young's modulus E", _fmt(rec.get("youngs_modulus_gpa"), " GPa")),
                ("Poisson's ratio ν", _fmt(rec.get("poisson"), "", 3)),
                (WEDGE_STRENGTH.get(rec["strength_kind"], "Strength"), _fmt(rec.get("strength_mpa"), " MPa")),
                ("Relative permeability μr", _fmt(rec.get("mu_r"), "", 3)),
                ("Resistivity", _fmt(rec.get("resistivity_uohm_m"), " μΩm", 3) if sigma else "insulator"),
                ("Conductivity", _fmt(sigma, " MS/m", 3) if sigma else "0 (no eddy currents)"),
                ("Thermal conductivity", _fmt(rec.get("thermal_conductivity"), " W/(m·K)", 3)),
                ("Max. temperature", _fmt(rec.get("max_temperature_c"), " °C"))]
        y = _table(fig, 0.05, 0.89, rows, w_key=0.19, width=0.24)
        fig.text(0.05, y - 0.012, "In TorqueForge", fontsize=10, color=INK, weight="bold")
        use = ["FEMM model: constant μr" + (" (magnetic wedge)" if rec.get("mu_r", 1.0) != 1.0 else " = 1") + ".",
               "Losses: " + ("eddy currents of every wedge (net current zero per wedge, end correction over the "
                             "stack length)." if sigma else "none (insulator)."),
               ("Mechanics: isotropic, linear elastic; the peak von Mises stress of the wedges is checked against "
               f"the {WEDGE_STRENGTH.get(rec['strength_kind'], 'strength').lower()}.")]
        y -= 0.037
        for n in use:
            for i, line in enumerate(textwrap.wrap(n, 62)):
                fig.text(0.05 + (0.012 if i else 0), y, ("• " if i == 0 else "") + line, fontsize=7, color=INK,
                         va="top")
                y -= 0.015
        fig.text(0.55, 0.915, "Basis of the data", fontsize=10, color=INK, weight="bold")
        y = _table(fig, 0.55, 0.89, _source(rec), w_key=0.12, width=0.27)
        fig.text(0.55, y - 0.012, "Notes", fontsize=10, color=INK, weight="bold")
        y -= 0.037
        for n in rec["source"].get("notes", []):
            for i, line in enumerate(textwrap.wrap(n, 60)):
                fig.text(0.55 + (0.012 if i else 0), y, ("• " if i == 0 else "") + line, fontsize=7, color=INK,
                         va="top")
                y -= 0.015
        ax = fig.add_axes([0.1, 0.1, 0.84, 0.33])
        for o in others:
            if o["id"] == rec["id"]:
                continue
            ax.plot(o["density"], o["strength_mpa"], "o", ms=6, color=GRID, mec=MUTED, mew=0.6)
            ax.annotate(o["name"], (o["density"], o["strength_mpa"]), textcoords="offset points", xytext=(5, 3),
                        fontsize=6, color=MUTED)
        ax.plot(rec["density"], rec["strength_mpa"], "o", ms=9, color=ACCENT, mec="white", mew=1.0)
        ax.annotate(rec["name"], (rec["density"], rec["strength_mpa"]), textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color=INK, weight="bold")
        ax.set_xlabel("Density [kg/m³]", fontsize=8)
        ax.set_ylabel("Strength of the check [MPa]", fontsize=8)
        ax.set_title("Among the wedge materials of the database", fontsize=9, color=INK, loc="left")
        _style(ax)
        pdf.savefig(fig)
        plt.close(fig)
