"""Matplotlib views of FEMM solutions and rotor-position sweeps."""

from __future__ import annotations

import math

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from ..text import title_case
from ..winding import voltage_limit_label
from .model import AGE
from .runner import FemmResult, SweepResult

PHASE_COLORS = ("#F97316", "#D946EF", "#06B6D4")  # same as the winding view
LEGEND_HIDDEN_ALPHA = 0.25  # legend entry of a hidden curve (a click on it shows the curve: gui.plot_toolbar)
_SLICE_STYLES = ((0, (1, 1.5)), (0, (4, 2)), (0, (6, 2, 1, 2)), (0, (2, 3)), (0, (8, 3)), (0, (4, 1, 1, 1, 1, 1)))
CMAP = "turbo"


def field_norm(b: np.ndarray) -> Normalize:
    return Normalize(0.0, float(min(2.4, np.percentile(b, 99.8))))


def model_outlines(model) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Region boundaries of the FEMM model as polylines ``(rotor, stator)``, rotor at 0°.

    Taken from the model sketch (every line and arc sent to FEMM, i.e. exactly the region borders of
    the mesh). Rotor and stator are separated at the middle of the air-gap element; the AGE arcs
    themselves are left out.
    """
    sk = model.sketch
    ages = getattr(model, "ages", [{"name": AGE, "rotor_inside": True}])
    names = {g["name"] for g in ages}
    # a rotor inside the stator lies below the middle of its AGE, a rotor outside above it
    lim_in, lim_out = -math.inf, math.inf
    for g in ages:
        radii = [a.radius for a in sk.arcs if a.boundary == g["name"]]
        if radii:
            if g["rotor_inside"]:
                lim_in = float(np.mean(radii))
            else:
                lim_out = float(np.mean(radii))
    is_rotor = lambda r: r < lim_in or r > lim_out
    rotor, stator = [], []
    for s in sk.segments:
        line = np.array([s.a, s.b])
        (rotor if is_rotor(np.hypot(*line.mean(axis=0))) else stator).append(line)
    for a in sk.arcs:
        if a.boundary in names:
            continue
        a0 = math.atan2(a.a[1] - a.center[1], a.a[0] - a.center[0])
        th = a0 + np.radians(np.linspace(0.0, a.angle_deg, max(2, math.ceil(a.angle_deg / 2.0) + 1)))
        line = np.column_stack([a.center[0] + a.radius * np.cos(th), a.center[1] + a.radius * np.sin(th)])
        (rotor if is_rotor(np.hypot(*a.midpoint)) else stator).append(line)
    return rotor, stator


def draw_outlines(ax: Axes, outlines, rotor_angle_deg: float, color: str = "black") -> None:
    """Geometry borders on top of a field plot; the rotor part is turned to ``rotor_angle_deg``."""
    rotor, stator = outlines
    c, s = math.cos(math.radians(rotor_angle_deg)), math.sin(math.radians(rotor_angle_deg))
    turned = [ln @ np.array([[c, s], [-s, c]]) for ln in rotor]
    for lines in (stator, turned):
        if lines:
            ax.add_collection(LineCollection(lines, colors=color, linewidths=0.55, alpha=0.75, zorder=3))


def draw_field(ax: Axes, nodes: np.ndarray, elements: np.ndarray, b: np.ndarray, norm: Normalize, title: str,
               cmap: str = CMAP, outlines=None, rotor_angle_deg: float = 0.0, outline_color: str = "black") -> None:
    """A scalar per mesh element (|B| by default), optionally with the geometry outlines on top."""
    ax.clear()
    tri = Triangulation(nodes[:, 0], nodes[:, 1], elements)
    ax.tripcolor(tri, facecolors=b, cmap=cmap, norm=norm, shading="flat")
    if outlines is not None:
        draw_outlines(ax, outlines, rotor_angle_deg, outline_color)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(title, fontsize=10)


def add_field_colorbar(fig: Figure, ax: Axes, norm: Normalize) -> None:
    fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=ax, label="|B| [T]", shrink=0.85)


def plot_field(fig: Figure, ax: Axes, res: FemmResult, outlines=None) -> None:
    norm = field_norm(res.b_elements)
    draw_field(ax, res.nodes, res.elements, res.b_elements, norm, f"Flux density |B| ({res.n_elements} elements)",
               outlines=outlines, rotor_angle_deg=res.model.rotor_angle_deg)
    add_field_colorbar(fig, ax, norm)


def plot_gap(ax: Axes, res: FemmResult) -> None:
    ax.clear()
    ax.plot(res.gap_angle_deg, res.gap_br, label="B_r (radial)", color="C0")
    ax.plot(res.gap_angle_deg, res.gap_bt, label="B_t (tangential)", color="C5", alpha=0.8)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set_xlabel("Stator angle [° mech.]")
    ax.set_ylabel("B [T]")
    two = len(getattr(getattr(res, "model", None), "ages", ()) or ()) > 1  # double rotor: sampled in the inner gap
    ax.set_title("Air-gap flux density" + (" – inner air gap" if two else "") + " (air-gap element centre line)",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def skew_note(sw) -> str:
    """" – mean of N skew slices" for a rotation of a step-skewed rotor, else ""."""
    n = len(getattr(sw, "skew_slices", None) or ())
    return f" – mean of {n} skew slices" if n > 1 else ""


def _skew_parts(sw) -> list:
    """The slices of a rotation of a step-skewed rotor ([] unskewed) – those solved at the positions of the mean."""
    shape = np.shape(getattr(sw, "flux_linkage", ()))
    slices = [r for r in (getattr(sw, "skew_slices", None) or ()) if np.shape(getattr(r, "flux_linkage", ())) == shape]
    return slices if len(slices) > 1 else []


def _slice_label(sw, k: int, n: int) -> str:
    offs = tuple(getattr(getattr(getattr(sw, "base", None), "model", None), "skew_offsets", ()) or ())
    return f"slice {k + 1}" + (f" ({offs[k]:+.3g}° mech.)" if len(offs) == n else "")


def _slice_curves(ax: Axes, sw, curves: list) -> list[tuple[str, object]]:
    """The curves of the skew slices (``curves``: per slice (x, y (N, 3))), the phases in their colours, a line style
    per slice – hidden; their legend entries (one per slice, all its phases) as :func:`_slice_legend` takes them."""
    from matplotlib.lines import Line2D

    fg = matplotlib.rcParams["text.color"]
    entries = []
    for k, (x, y) in enumerate(curves):
        label, style = _slice_label(sw, k, len(curves)), _SLICE_STYLES[k % len(_SLICE_STYLES)]
        for j in range(y.shape[1]):
            ax.plot(x, y[:, j], color=PHASE_COLORS[j], lw=0.9, ls=style, alpha=0.8, label=label, visible=False)
        entries.append((label, Line2D([], [], color=fg, lw=0.9, ls=style, label=label)))
    return entries


def _slice_legend(ax: Axes, slices: list[tuple[str, object]], **kw) -> None:
    """The legend of the axes with one entry per skew slice (greyed out: its curves are hidden until clicked)."""
    handles, labels = ax.get_legend_handles_labels()
    names = {name for name, _ in slices}
    keep = [(h, lab) for h, lab in zip(handles, labels, strict=True) if lab not in names]
    keep += [(h, name) for name, h in slices]
    leg = ax.legend([h for h, _ in keep], [lab for _, lab in keep], **kw)
    handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
    for h, t in zip(handles, leg.get_texts(), strict=False):
        if t.get_text() in names:
            h.set_alpha(LEGEND_HIDDEN_ALPHA)
            t.set_alpha(LEGEND_HIDDEN_ALPHA)


def plot_torque(ax: Axes, sw: SweepResult, marker: int | None = None, virtual: float | None = None,
                loss_torque: float | None = None) -> None:
    """Torque over the rotation (Maxwell stress in the air gap). ``virtual``: mean torque from the virtual work
    (dotted line); ``loss_torque``: drag of the iron and eddy-current losses – the shaft torque T − P/Ω is drawn."""
    ax.clear()
    x = np.append(sw.angle_el, sw.span_el)
    t = np.append(sw.torque, sw.torque[0])  # periodic: close the curve
    slices = [r for r in (getattr(sw, "skew_slices", None) or ()) if len(getattr(r, "torque", ())) == len(sw.torque)]
    entries = []
    if len(slices) > 1:  # step skew: the torque of every slice (thin, hidden until its legend entry is clicked)
        cmap = matplotlib.colormaps["viridis"]
        for k, r in enumerate(slices):
            label = _slice_label(sw, k, len(slices))
            (line,) = ax.plot(x, np.append(r.torque, r.torque[0]), "-", lw=0.9, alpha=0.75,
                              color=cmap(0.1 + 0.75 * k / (len(slices) - 1)), label=label, visible=False)
            entries.append((label, line))
    ax.plot(x, t, "-o", ms=3, color="C0",
            label="T (air gap, Maxwell stress)" + (" – mean of the slices" if len(slices) > 1 else ""))
    ax.axhline(sw.torque.mean(), color="C0", ls="--", lw=0.9, label=f"mean {sw.torque.mean():.2f} Nm")
    if virtual is not None:
        ax.axhline(virtual, color="C1", ls=":", lw=1.4, label=f"virtual work (mean) {virtual:.2f} Nm")
    if loss_torque is not None:
        ax.plot(x, t - loss_torque, "-", lw=1.2, color="C1", label=f"shaft torque T − P/Ω (P/Ω = {loss_torque:.2f} Nm)")
        ax.axhline(sw.torque.mean() - loss_torque, color="C1", ls="--", lw=0.9,
                   label=f"shaft mean {sw.torque.mean() - loss_torque:.2f} Nm")
    if marker is not None:
        ax.plot(sw.angle_el[marker], sw.torque[marker], "o", ms=8, mfc="none", mec="C3", mew=2)
    lo, hi = ax.get_ylim()  # the torque axis from 0 (the ripple in proportion to the torque)
    ax.set_ylim(min(lo, 0.0), max(hi, 0.0))
    ax.set_xlabel("Rotation [° el.]")
    ax.set_ylabel("Torque [Nm]")
    ax.set_title("Torque" + skew_note(sw), fontsize=10)
    ax.grid(alpha=0.3)
    _slice_legend(ax, entries, fontsize=9, loc="best", framealpha=0.85)  # (not over the curve)


def plot_flux_linkage(ax: Axes, sw: SweepResult) -> None:
    ax.clear()
    ang, psi = sw.flux_linkage_full_period()
    computed = len(sw.angle_el)
    for k, name in enumerate("ABC"):
        ax.plot(ang[:computed], psi[:computed, k], color=PHASE_COLORS[k], label=f"ψ_{name}")
        if computed < len(ang):  # reconstructed from the phase symmetry
            ax.plot(ang[computed - 1:], psi[computed - 1:, k], "--", color=PHASE_COLORS[k], lw=0.9)
    slices = _slice_curves(ax, sw, [r.flux_linkage_full_period() for r in _skew_parts(sw)])
    ax.set_xlabel("Rotor position [° el.]")
    ax.set_ylabel("Flux linkage [Wb]" + (" per turn" if sw.base.flux_linkage_per_turn else ""))
    ax.set_title("Flux linkage" + (" (dashed: from phase symmetry)" if computed < len(ang) else "") + skew_note(sw),
                 fontsize=10)
    ax.grid(alpha=0.3)
    _slice_legend(ax, slices, fontsize=9, ncol=3, loc="upper right")


MAP_QUANTITIES = {
    "psi_d": ("ψ_d", "Wb"),
    "psi_q": ("ψ_q", "Wb"),
    "torque": ("Torque T = 1.5·p·(ψ_d·i_q − ψ_q·i_d)", "Nm"),
}


def _fine_map(fm, n: int = 41):
    """Interpolated fluxes and torque on a fine grid of the map's kind (for smooth surfaces)."""
    dd, qq = fm.fine_grid(n)
    fd, fq = fm.interpolators()
    psd, psq = fd(dd, qq), fq(dd, qq)
    t = 1.5 * fm.model.pole_pairs * (psd * qq - psq * dd)
    return dd, qq, {"psi_d": psd, "psi_q": psq, "torque": t}


def plot_map_3d(fig: Figure, fm, quantity: str) -> None:
    """3D surface of ψ_d, ψ_q or torque over (i_d, i_q); dots = FEMM solutions. Rotate with the mouse."""
    name, unit = MAP_QUANTITIES[quantity]
    if quantity != "torque" and fm.flux_linkage_per_turn:
        unit += " per turn"
    dd, qq, z = _fine_map(fm)
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(dd, qq, z[quantity], cmap="viridis", linewidth=0, antialiased=True, alpha=0.9)
    gd, gq = fm.grid
    pts = {"psi_d": fm.psi_d, "psi_q": fm.psi_q, "torque": fm.torque_dq}[quantity]
    ax.scatter(gd, gq, pts, color="black", edgecolors="white", linewidths=0.4, s=10, depthshade=False,
               label="FEMM solutions")  # (black with a white edge: visible in both themes)
    ax.set_xlabel(f"i_d [{fm.current_unit}]")
    ax.set_ylabel(f"i_q [{fm.current_unit}]")
    ax.set_zlabel(f"{name.split(' ')[0]} [{unit}]")
    ax.set_title(f"{name} [{unit}]", fontsize=11)
    ax.view_init(elev=25, azim=-130)
    ax.set_box_aspect(None, zoom=0.85)  # (room for the z label)
    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.12, label=f"{name.split(' ')[0]} [{unit}]")
    ax.legend(fontsize=9, loc="upper left")


def plot_inductance_3d(fig: Figure, fm) -> None:
    """Apparent inductances L_d = (ψ_d − ψ_d0)/i_d and L_q = (ψ_q − ψ_q0)/i_q as surfaces,
    interpolated from their values at the FEMM grid points (see ``inductance_surfaces``)."""
    unit = "mH" + (" per turn²" if fm.flux_linkage_per_turn else "")
    for k, (name, dd, qq, ll, px, py, pl) in enumerate(fm.inductance_surfaces()):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        if dd is not None:
            ax.plot_surface(dd, qq, ll * 1e3, cmap="plasma", linewidth=0, antialiased=True, alpha=0.9)
        ax.scatter(px, py, pl * 1e3, color="black", edgecolors="white", linewidths=0.4, s=10, depthshade=False)
        ax.set_xlabel(f"i_d [{fm.current_unit}]")
        ax.set_ylabel(f"i_q [{fm.current_unit}]")
        ax.set_zlabel(f"{name} [{unit}]")
        ax.set_title(f"Apparent {name}", fontsize=11)
        ax.view_init(elev=25, azim=-130)
        ax.set_box_aspect(None, zoom=0.85)  # (room for the z label)


def plot_operating_plane(fig: Figure, fm) -> None:
    """Torque contours in the i_d-i_q plane with the current circle Î_max and the MTPA trajectory."""
    dd, qq, z = _fine_map(fm, 81)
    ax = fig.add_subplot()
    cf = ax.contourf(dd, qq, z["torque"], levels=20, cmap="viridis")
    cs = ax.contour(dd, qq, z["torque"], levels=10, colors="white", linewidths=0.6)
    ax.clabel(cs, fmt="%.0f", fontsize=7)
    # a plane wider than high (motor and generator angles, e.g. EESM) in a narrow figure: the colour bar below it,
    # so the equal-aspect plane keeps the width (not squeezed beside a full-height bar)
    span = lambda a: float(np.nanmax(a) - np.nanmin(a)) or 1.0
    w_in, h_in = fig.get_size_inches()
    below = span(dd) > 1.3 * span(qq) and w_in < 1.6 * h_in
    fig.colorbar(cf, ax=ax, label="Torque [Nm]", **({"location": "bottom", "shrink": 0.8} if below else {}))
    th = np.radians(np.linspace(*getattr(fm, "gamma_span", (0.0, 90.0)), 100))
    ax.plot(-fm.i_rated * np.sin(th), fm.i_rated * np.cos(th), "--", color="C1", lw=1.5,
            label=f"current limit Î_max = {fm.i_rated:g} {fm.current_unit}")
    m = fm.mtpa()
    ax.plot(m["i_d"], m["i_q"], "-", color="C3", lw=2, label="MTPA trajectory")
    gd, gq = fm.grid
    ax.plot(gd.ravel(), gq.ravel(), "o", ms=2.5, mfc="black", mec="white", mew=0.4, ls="none", label="FEMM solutions")
    ax.set_aspect("equal")
    ax.set_xlabel(f"i_d [{fm.current_unit}]")
    ax.set_ylabel(f"i_q [{fm.current_unit}]")
    ax.set_title("Operating plane: torque contours, current limit, MTPA", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")


def plot_mtpa(fig: Figure, fm) -> None:
    m = fm.mtpa()
    ax = fig.add_subplot()
    ax.plot(m["current"], m["torque"], "-", color="C0", lw=2, label="MTPA torque")
    ax2 = ax.twinx()
    ax2.plot(m["current"][1:], m["gamma"][1:], "--", color="C3", label="MTPA angle γ")
    ax.set_xlabel(f"Current amplitude Î [{fm.current_unit}]")
    ax.set_ylabel("Torque [Nm]", color="C0")
    ax2.set_ylabel("γ [° el.]", color="C3")
    ax.set_title("Maximum torque per ampere", fontsize=11)
    ax.grid(alpha=0.3)


def plot_angle_sweep(fig: Figure, sw) -> None:
    """Fast torque-speed basis: torque and ψ_d, ψ_q over the current angle γ at Î_max."""
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    maps = getattr(sw, "source", "") == "flux maps"  # interpolated from the flux maps: lines without points
    mk = "-" if maps else "o-"
    ax1.plot(sw.gammas, sw.torque, mk, color="C0", ms=4,
             label="FEMM (air gap)" + (", interpolated" if maps else ""))
    ax1.plot(sw.gammas, sw.torque_dq, "--", color="C1", label="1.5·p·(ψ_d·i_q − ψ_q·i_d)")
    r = sw.mtpa_at()
    ax1.axvline(r["gamma"], color="C3", ls=":", lw=1)
    ax1.text(r["gamma"], ax1.get_ylim()[0], f" MTPA γ = {r['gamma']:.1f}°", fontsize=8, va="bottom", color="C3")
    ax1.set_ylabel("Torque [Nm]")
    levels = getattr(sw, "field_levels", None)  # HESM: the sweep at the strongest excitation (I_f,max)
    ax1.set_title(f"Current angle sweep at Î_max = {sw.i_rated:g} {sw.current_unit}"
                  + (" (interpolated from the flux maps)" if maps else "")
                  + (f", i_f = {sw.field_current:g} {sw.field_unit} (of {len(levels.i_f)} field levels)"
                     if levels is not None and sw.field_current is not None else ""), fontsize=11, wrap=True)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    unit = "Wb/turn" if sw.flux_linkage_per_turn else "Wb"
    ax2.plot(sw.gammas, sw.psi_d, mk, color="C0", ms=4, label="ψ_d")
    ax2.plot(sw.gammas, sw.psi_q, mk, color="C1", ms=4, label="ψ_q")
    ax2.axhline(sw.psi_d0, color="#6B7280", ls=":", lw=1, label="ψ_d0 (no load)")
    ax2.set_xlabel("γ [° el.] (from q-axis)")
    ax2.set_ylabel(f"Flux linkage [{unit}]")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)


def plot_short_circuit(fig: Figure, sc, unit: str = "A") -> None:
    """Three-phase short circuit: i_d, i_q and |i| over time with the most demagnetising instant."""
    ax = fig.add_subplot()
    if sc.t is None:  # manual factor: no transient
        ax.text(0.5, 0.5, f"Short-circuit peak set by hand: i_d = {sc.peak_id:.0f} {unit} – no transient.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    t = sc.t * 1e3
    ax.plot(t, sc.i_d, color="C0", label="i_d")
    ax.plot(t, sc.i_q, color="C1", label="i_q")
    ax.plot(t, np.hypot(sc.i_d, sc.i_q), color="#6B7280", ls="--", lw=1, label="|i|")
    k = int(np.argmin(sc.i_d))
    ax.plot(t[k], sc.i_d[k], "o", color="C3")
    ax.annotate(f"peak i_d = {sc.peak_id:.0f} {unit} (i_q = {sc.peak_iq:.0f})", (t[k], sc.i_d[k]),
                textcoords="offset points", xytext=(8, -12), fontsize=8, color="C3")
    ax.axhline(0, color=matplotlib.rcParams["axes.edgecolor"], lw=0.6)
    ax.set_xlabel("Time after the short circuit [ms]")
    ax.set_ylabel(f"Current [{unit}]")
    ax.set_title(f"Three-phase short circuit at {sc.speed_rpm:.0f} rpm – {sc.label}\nR = {sc.r_phase * 1e3:.1f} mΩ, "
                 f"from i_d = {sc.i_d0:.0f}, i_q = {sc.i_q0:.0f} {unit}", fontsize=10, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


DEMAG_OVER = "#3B0A0A"  # colour of the demagnetised share above the upper colour limit


def _color_levels(auto: tuple[float, float], limits, cmap: str, over: str):
    """``(levels, colormap, extend)`` of a filled contour plot with the colour range ``limits`` (default ``auto``):
    values below the range take the first colour, above it ``over``."""
    from matplotlib import colormaps

    lo, hi = limits if limits is not None else auto
    hi = hi if hi > lo else lo + 1e-3
    cm = colormaps[cmap].with_extremes(under=colormaps[cmap](0.0), over=over)
    return np.linspace(lo, hi, 21), cm, "both"


def _range_info(auto, z, cmap: str, over: str, unit: str) -> dict:
    """What the colour range bar of the graph needs: automatic limits, extent of the values, colours, unit."""
    lo, hi = auto
    return {"auto": (lo, hi), "data": (min(lo, float(np.nanmin(z))), max(hi, float(np.nanmax(z)))), "cmap": cmap,
            "over": over, "unit": unit}


def plot_demag_dq_map(fig: Figure, dmap, ev, res=None, limits=None) -> dict:
    """Demagnetised share of the magnet volume over the d-q plane, with the current limit, the tolerance and the
    load cases of the check. ``limits``: colour range [%] (default 0 … twice the tolerance or the maximum). Returns the
    colour range data of the graph (:func:`_range_info`)."""
    ax = fig.add_subplot()
    share = 100 * ev.map_share
    auto = (0.0, max(float(share.max()), 100 * ev.tolerance * 2, 1e-3))
    levels, cmap, extend = _color_levels(auto, limits, "Reds", DEMAG_OVER)
    cf = ax.contourf(dmap.i_d, dmap.i_q, share, levels=levels, cmap=cmap, extend=extend)
    fig.colorbar(cf, ax=ax, label="Demagnetised magnet volume [%]")
    if share.max() > 100 * ev.tolerance:
        cs = ax.contour(dmap.i_d, dmap.i_q, share, levels=[100 * ev.tolerance], colors="black", linewidths=1.5)
        ax.clabel(cs, fmt={100 * ev.tolerance: f"{100 * ev.tolerance:g} %"}, fontsize=8)
    g = np.radians(np.linspace(float(dmap.gammas.min()), float(dmap.gammas.max()), 181))
    ax.plot(-dmap.i_rated * np.sin(g), dmap.i_rated * np.cos(g), "--", color="C0", lw=1.2,
            label=f"Î_max = {dmap.i_rated:g} {dmap.current_unit}")
    if res is not None:
        for c in ev.cases:
            ax.plot(c.i_d, c.i_q, "o", ms=7, mec="black", label=f"{c.label} ({100 * c.demag_share:.2f} %)")
    ax.set_aspect("equal")
    ax.set_xlabel(f"i_d [{dmap.current_unit}]")
    ax.set_ylabel(f"i_q [{dmap.current_unit}]")
    ax.set_title(f"Demagnetised share of the magnets over the d-q plane at {dmap.temp:g} °C – {ev.data.label}, "
                 f"knee {ev.data.knee:g}·H_cJ\n(black line: the tolerated {100 * ev.tolerance:g} %; worst rotor position "
                 "of each current vector)", fontsize=9, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    return _range_info(auto, share, "Reds", DEMAG_OVER, "%")


def sc_map_grid(scm, z: np.ndarray, n_speed: int = 241, n_frac: int = 121):
    """``(speed, torque, values)`` 2-D arrays of a short-circuit map for contour plots that fill the area under the torque
    envelope exactly: the points are interpolated linearly over (speed, T/T_max(n)) – a regular domain – and mapped back
    to T = (T/T_max)·T_max(n). Below the lowest computed speed the values of the nearest points continue."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    env = lambda n: np.interp(n, scm.env_speed, scm.envelope)
    n_ref = max(float(np.max(scm.speed)), 1e-9)
    frac = np.clip(np.asarray(scm.torque) / np.maximum(env(scm.speed), 1e-12), 0.0, 1.0)
    pts = np.column_stack([np.asarray(scm.speed) / n_ref, frac])
    nn, ff = np.meshgrid(np.linspace(0.0, n_ref, n_speed), np.linspace(0.0, 1.0, n_frac), indexing="ij")
    q = np.column_stack([nn.ravel() / n_ref, ff.ravel()])
    vals = LinearNDInterpolator(pts, z)(q) if len(pts) >= 3 else np.full(len(q), np.nan)
    gap = ~np.isfinite(vals)
    vals[gap] = NearestNDInterpolator(pts, z)(q[gap])
    return nn, ff * env(nn), vals.reshape(nn.shape)


SC_MAP_QUANTITIES = {"share": "demagnetised share", "current": "short-circuit peak current"}


def plot_demag_sc_map(fig: Figure, scm, ev, quantity: str = "share", limits=None) -> dict:
    """Short circuit from the operating points of the efficiency map, as contours over speed and torque:
    ``quantity`` "share" – the demagnetised share of the magnets, "current" – the peak current of the transient.
    ``limits``: colour range (default: 0 … twice the tolerance or the maximum / the range of the currents). Returns the
    colour range data of the graph (:func:`_range_info`)."""
    ax = fig.add_subplot()
    if quantity == "current":
        z = scm.peak_current
        cmap, label, over, unit = "viridis", "Short-circuit peak current |i| [A]", "#FDE725", "A"
        auto = (float(z.min()), float(z.max()))
    else:
        z = 100 * ev.sc_share
        cmap, label, over, unit = "Reds", "Demagnetised magnet volume [%]", DEMAG_OVER, "%"
        auto = (0.0, max(float(z.max()), 100 * ev.tolerance * 2, 1e-3))
    levels, cm, extend = _color_levels(auto, limits, cmap, over)
    xx, yy, zz = sc_map_grid(scm, z)
    cf = ax.contourf(xx, yy, zz, levels=levels, cmap=cm, extend=extend)
    if quantity == "share" and z.max() > 100 * ev.tolerance:
        cs = ax.contour(xx, yy, zz, levels=[100 * ev.tolerance], colors="black", linewidths=1.5)
        ax.clabel(cs, fmt={100 * ev.tolerance: f"{100 * ev.tolerance:g} %"}, fontsize=8)
    elif quantity == "current":
        cs = ax.contour(xx, yy, zz, levels=levels[::4], colors="white", linewidths=0.6, alpha=0.8)
        ax.clabel(cs, fmt="%.0f", fontsize=7)
    fig.colorbar(cf, ax=ax, label=label)
    ax.plot(scm.speed, scm.torque, "o", ms=2.5, color="black", alpha=0.6, label="computed short circuits")
    ax.plot(scm.env_speed, scm.envelope, color="#334155", lw=1.5, label="torque envelope")
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel("Torque [Nm]")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    if quantity == "current":
        k = int(np.argmax(z))
        ax.set_title(f"Three-phase short circuit from the operating points ({scm.strategy}) – peak current of the "
                     f"transient\nlargest {z[k]:.0f} A at {scm.speed[k]:.0f} rpm / {scm.torque[k]:.1f} Nm; "
                     f"short-circuit model: {scm.method}", fontsize=9, wrap=True)
    else:
        n_over = int((ev.sc_share > ev.tolerance).sum())
        ax.set_title(f"Three-phase short circuit from the operating points ({scm.strategy}) – demagnetised share at "
                     f"{scm.temp:g} °C\n{n_over} of {len(z)} points above the tolerated {100 * ev.tolerance:g} % "
                     f"(black line); short-circuit model: {scm.method}", fontsize=9, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    return _range_info(auto, z, cmap, over, unit)


def plot_demag_share(fig: Figure, ev, res) -> None:
    """Demagnetised share of the magnet volume over the current along every load case at the magnet temperature: the
    FEMM solutions (dots) and – with the critical current – the share between them (H_∥ piecewise linear in the
    current, as the critical current), the tolerance and the critical current; the check alone shows its solutions
    (no load and the case) only."""
    from .demag import share_along

    ax = fig.add_subplot()
    if not ev.cases:
        ax.text(0.5, 0.5, "No load case ticked (overcurrent / short circuit / custom operating point).", ha="center",
                va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    colors = ("C0", "C3", "C2")
    u = res.current_unit
    top = 0.0
    for c, col in zip(ev.cases, colors, strict=False):
        if c.current <= 0:
            continue
        if ev.critical:
            cur, share, solved, at = share_along(res, c.name, ev.hk)
            ax.plot(cur, 100 * share, color=col, lw=2, label=f"{c.label}")
        else:
            solved = np.array([0.0, c.current])
            at = np.array([_share_of(res, "noload", ev.hk) if "noload" in res.cases else np.nan, c.demag_share])
        ax.plot(solved, 100 * np.asarray(at), "o", color=col, ms=5, mec="black", mew=0.5,
                label=None if ev.critical else f"{c.label} (solutions)")
        top = max(top, float(np.max(solved)))
        if ev.critical and np.isfinite(c.crit_current) and c.crit_current > 0:
            ax.axvline(c.crit_current, color=col, ls=":", lw=1.2,
                       label=f"{c.label}: critical current {c.crit_current:.4g} {u}")
    ax.axhline(100 * ev.tolerance, color="gray", ls="--", lw=1, label=f"tolerated {100 * ev.tolerance:g} %")
    i_max = float(getattr(ev, "i_max", float("nan")))
    if np.isfinite(i_max):
        ax.axvline(i_max, color=matplotlib.rcParams["text.color"], ls="-.", lw=1.0,
                   label=f"Î_max (drive limit) = {i_max:.0f} {u}")
    ax.set_xlim(0, max(top, i_max if np.isfinite(i_max) else 0.0) * 1.05 or 1.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(f"Current amplitude along the case [{u}]")
    ax.set_ylabel("Demagnetised magnet volume [%]")
    how = ("lines: H_∥ linear in the current between the FEMM solutions (dots)" if ev.critical else
           "dots: the FEMM solutions of the check – the critical-current analysis re-solves along the cases")
    ax.set_title(f"Demagnetised share over the current at {ev.temp:g} °C – {ev.data.label}, knee {ev.data.knee:g}·H_cJ\n"
                 f"({how})", fontsize=9, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")


def _share_of(res, name: str, hk: float) -> float:
    """Demagnetised share of the magnet volume of the case ``name`` (worst position per element)."""
    from .demag import demagnetised_share

    with np.errstate(invalid="ignore"):
        h = np.nanmin(np.asarray(res.cases[name].hpar, dtype=float), axis=0)
    return float(demagnetised_share(h, np.asarray(res.areas, dtype=float), hk))


def plot_demag_temperature(fig: Figure, ev, res) -> None:
    """Critical current of every load case over the magnet temperature with the case currents and the drive current
    limit Î_max; dashed where the curve is not bracketed by FEMM solutions (extrapolated), dots: the solutions along
    the case at the solved temperature."""
    ax = fig.add_subplot()
    if not getattr(ev, "critical", True):
        ax.text(0.5, 0.5, "The critical current was not determined – tick 'Critical current' in the Analyses tab.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    if not ev.cases:
        ax.text(0.5, 0.5, "No load case ticked (overcurrent / short circuit) – no critical current.", ha="center",
                va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    colors = ("C0", "C3", "C2")
    top = 0.0
    dashed = False
    for c, col in zip(ev.cases, colors, strict=False):
        curve = np.where(np.isfinite(c.crit_curve), c.crit_curve, np.nan)
        ok = np.asarray(c.curve_confirmed, dtype=bool)
        if ok.all() or not ok.any():
            ax.plot(c.temps, curve, color=col, lw=2, ls="-" if ok.all() else "--",
                    label=f"{c.label}: critical current")
            dashed |= not ok.all()
        else:  # solid where bracketed by solutions, dashed where extrapolated (segments overlap by one point)
            grow = lambda m: m | np.r_[m[1:], False] | np.r_[False, m[:-1]]
            ax.plot(c.temps, np.where(grow(ok), curve, np.nan), color=col, lw=2, label=f"{c.label}: critical current")
            ax.plot(c.temps, np.where(grow(~ok), curve, np.nan), color=col, lw=2, ls="--")
            dashed = True
        pts = [i for i in c.solved if i > 0]
        if pts:
            ax.plot(np.full(len(pts), res.temp), pts, "o", color=col, ms=3, alpha=0.6)
        ax.axhline(c.current, color=col, ls=":", lw=1, label=f"{c.label}: |i| = {c.current:.0f} {res.current_unit}")
        top = max(top, c.current, float(np.nanmax(curve)) if np.isfinite(curve).any() else 0.0)
    i_max = float(getattr(ev, "i_max", float("nan")))
    if np.isfinite(i_max):
        ax.axhline(i_max, color=matplotlib.rcParams["text.color"], ls="-.", lw=1.2, label=f"Î_max (drive limit) = {i_max:.0f} {res.current_unit}")
    if dashed:
        ax.plot([], [], color="gray", lw=2, ls="--", label="dashed: not bracketed by solutions (extrapolated)")
    ax.axvline(res.temp, color="gray", ls=":", lw=1)
    ref = max(c.current for c in ev.cases)
    ax.set_ylim(0, min(top * 1.5, 4 * max(ref, i_max if np.isfinite(i_max) else 0.0)) or 1.0)
    ax.text(res.temp, ax.get_ylim()[1] * 0.97, f" {res.temp:g} °C (solved)", fontsize=8, va="top")
    if np.isfinite(ev.data.tw_max):
        ax.axvline(ev.data.tw_max, color="C1", ls=":", lw=1)
        ax.text(ev.data.tw_max, ax.get_ylim()[1] * 0.88, f" T_w,max {ev.data.tw_max:g} °C", fontsize=8, va="top",
                color="C1")
    ax.set_xlabel("Magnet temperature [°C]")
    ax.set_ylabel(f"Current amplitude [{res.current_unit}]")
    tol = ev.cases[0].tolerance
    ax.set_title(f"Critical current (> {100 * tol:g} % of the magnet volume demagnetised) – below the solid lines the "
                 f"magnets are safe\n{ev.data.label}: H_cJ,20 = {ev.data.hcj20 / 1e3:.0f} kA/m, α(H_cJ) = "
                 f"{ev.data.alpha_hcj:g} %/K, knee {ev.data.knee:g}·H_cJ (FEMM solutions along the case, dots; no-load "
                 "field ∝ B_r(T))", fontsize=9, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def electrical_limit(ts) -> tuple[np.ndarray, np.ndarray]:
    """Electrical limit of a torque–speed curve from voltage and current alone: the apparent power of the phase
    windings S = 3/2·Û·Î_max (Û: voltage limit of a phase winding, Î_max: current limit, peak values) as mechanical
    power (cos φ = 1, no losses), the torque capped at the torque at Î_max (zero speed, MTPA). Returns torque [Nm] and power
    [W] over ``ts.speed_rpm``."""
    s_max = 1.5 * float(ts.v_max) * float(ts.i_max)
    t_cur = float(ts.base_torque) if np.isfinite(ts.base_torque) else float(np.nanmax(ts.torque))
    omega = np.asarray(ts.speed_rpm, dtype=float) / 60 * 2 * np.pi
    with np.errstate(divide="ignore"):
        torque = np.minimum(t_cur, np.where(omega > 0, s_max / np.maximum(omega, 1e-300), np.inf))
    return torque, torque * omega


def plot_torque_speed(fig: Figure, ts, electrical_limit_line: bool = False, profile=None) -> None:
    """Torque and power over speed; ``electrical_limit_line``: also the electrical limit (:func:`electrical_limit`)
    as dashed lines; ``profile``: the operating points of a load profile (braking torque below the axis, with the
    motor curve mirrored as the generator limit)."""
    ax = fig.add_subplot()
    ax.plot(ts.speed_rpm, ts.torque, color="C0", lw=2, label="torque")
    ax2 = ax.twinx()
    ax2.plot(ts.speed_rpm, ts.power / 1e3, color="C1", lw=2, label="power")
    if electrical_limit_line:
        t_lim, p_lim = electrical_limit(ts)
        ax.plot(ts.speed_rpm, t_lim, color="C0", ls="--", lw=1.2,
                label="electrical limit: torque at Î_max, then 3/2·Û·Î_max / ω")
        ax2.plot(ts.speed_rpm, p_lim / 1e3, color="C1", ls="--", lw=1.2,
                 label=f"electrical limit: 3/2·Û·Î_max = {1.5 * ts.v_max * ts.i_max / 1e3:.3g} kVA (cos φ = 1)")
        lines = [ln for ln in ax.get_lines() + ax2.get_lines() if not ln.get_label().startswith("_")]
        ax.legend(lines, [ln.get_label() for ln in lines], fontsize=9, loc="best", framealpha=0.85)
    n_end = float(np.nanmax(ts.speed_rpm)) if len(ts.speed_rpm) else math.nan
    if not np.isnan(ts.base_speed) and ts.base_speed <= n_end * (1 + 1e-9):
        ax.axvline(ts.base_speed, color="#6B7280", ls=":", lw=1)
        right = ts.base_speed > 0.8 * n_end  # (near the right axis: the text to the left of the line)
        ax.text(ts.base_speed, ax.get_ylim()[1] * 0.97, f" base speed {ts.base_speed:.0f} rpm ", fontsize=8,
                va="top", ha="right" if right else "left", color=matplotlib.rcParams["text.color"])
    elif not np.isnan(ts.base_speed):  # the base speed lies beyond n_max: full torque over the whole range
        ax.text(n_end, ax.get_ylim()[1] * 0.97, f"base speed {ts.base_speed:.0f} rpm > n_max (not reached) ",
                fontsize=8, va="top", ha="right", color=matplotlib.rcParams["text.color"])
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel("Torque [Nm]", color="C0")
    ax2.set_ylabel("Power [kW]", color="C1")
    ax.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    ax.set_title(f"Torque–speed estimate (Î_max = {ts.i_max:g} A, {voltage_limit_label(ts.connection)} = "
                 f"{ts.v_max:.0f} V, {ts.connection})", fontsize=11)
    ax.grid(alpha=0.3)
    if profile is not None:
        from ..loadprofile.plots import overlay_profile

        if np.any(profile.torque < 0):  # braking: the motor curve mirrored (generator limit, R neglected)
            ax.plot(ts.speed_rpm, -ts.torque, color="C0", lw=1, ls=":", label="motor curve mirrored")
        # beyond the curve: above the torque at that speed (braking: the mirrored curve) or faster than it reaches
        n = np.abs(profile.speed_rpm)
        cap = np.interp(n, ts.speed_rpm, np.nan_to_num(np.asarray(ts.torque, dtype=float), nan=0.0), right=0.0)
        outside = (np.abs(profile.torque) > cap * (1 + 1e-9)) | (n > float(ts.speed_rpm[-1]) * (1 + 1e-9))
        overlay_profile(ax, profile, outside=outside, beyond="beyond the torque–speed curve",
                        n_max=float(ts.speed_rpm[-1]))  # the curve ends at n_max
        if np.any(profile.torque < 0):  # the whole mirrored curve in view
            ax.set_ylim(min(ax.get_ylim()[0], -float(np.nanmax(ts.torque)) * 1.05), ax.get_ylim()[1])
        ax.set_xlim(0, max(ax.get_xlim()[1], float(ts.speed_rpm[-1])))
        lo, hi = ax.get_ylim()
        if lo < 0:  # torque and power axes share the zero line
            ax2.set_ylim(lo / hi * ax2.get_ylim()[1], ax2.get_ylim()[1])
            ax.axhline(0.0, color="#6B7280", lw=0.6)
        lines = [ln for ln in ax.get_lines() + ax.collections + ax2.get_lines()
                 if not ln.get_label().startswith("_")]
        ax.legend(lines, [ln.get_label() for ln in lines], fontsize=9, loc="upper right")


def plot_torque_speed_operating_point(fig: Figure, ts) -> None:
    axes = fig.subplots(2 if ts.field_current is None else 3, 1, sharex=True)
    ax1, ax2 = axes[:2]
    ax1.plot(ts.speed_rpm, ts.voltage, color="C4", label="|V| (phase winding, peak)")
    ax1.axhline(ts.v_max, color="C4", ls="--", lw=0.9, label="voltage limit")
    ax1b = ax1.twinx()
    ax1b.plot(ts.speed_rpm, ts.power_factor, color="C5", label="cos φ")
    ax1b.set_ylim(0, 1.05)
    ax1.set_ylabel("Voltage [V]", color="C4")
    ax1b.set_ylabel("cos φ", color="C5")
    ax1.grid(alpha=0.3)
    ax1.set_title("Operating point along the torque–speed curve", fontsize=11)
    ax2.plot(ts.speed_rpm, ts.current, color="C0", label="Î")
    ax2b = ax2.twinx()
    ax2b.plot(ts.speed_rpm, ts.gamma, color="C3", label="γ")
    ax2.set_ylabel("Current amplitude [A]", color="C0")
    ax2b.set_ylabel("Current angle γ [° el.]", color="C3")
    ax2.set_xlabel("Speed [rpm]")
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3)
    if ts.field_current is not None:  # EESM: field current in a third panel
        ax2.set_xlabel("")
        ax3 = axes[2]
        ax3.plot(ts.speed_rpm, ts.field_current, color="C1")
        ax3.set_ylabel(f"Field current i_f [{ts.field_unit}]", color="C1")
        if np.nanmin(ts.field_current, initial=0.0) < 0:  # HESM: negative field current (field weakening)
            ax3.axhline(0.0, color="#9CA3AF", lw=0.8)
        else:
            ax3.set_ylim(bottom=0)
        ax3.set_xlabel("Speed [rpm]")
        ax3.grid(alpha=0.3)


def plot_field_curves(fig: Figure, fmf) -> None:
    """EESM: no-load flux, MTPA torque and angle at Î_max over the field current levels."""
    c = fmf.field_curves()
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    unit = "Wb/turn" if fmf.flux_linkage_per_turn else "Wb"
    ax1.plot(c["i_f"], c["psi_d0"], "o-", color="C0", label="ψ_d0 (no load)")
    ax1.set_ylabel(f"No-load flux ψ_d0 [{unit}]", color="C0")
    ax1.set_title(f"Field current levels (MTPA at Î_max = {fmf.i_rated:g} {fmf.current_unit})", fontsize=11)
    ax1.grid(alpha=0.3)
    ax2.plot(c["i_f"], c["torque"], "o-", color="C1")
    ax2.set_ylabel("MTPA torque [Nm]", color="C1")
    ax2b = ax2.twinx()
    ax2b.plot(c["i_f"], c["gamma"], "s--", color="C3")
    ax2b.set_ylabel("MTPA angle γ [° el.]", color="C3")
    ax2.set_xlabel(f"Field current i_f [{fmf.field_unit}]")
    ax2.grid(alpha=0.3)
    if float(np.min(c["i_f"])) < 0:  # HESM with I_f,min < 0: i_f = 0 and ψ_d0 = 0 marked
        for ax in (ax1, ax2):
            ax.axvline(0.0, color="#9CA3AF", lw=0.8)
        ax1.axhline(0.0, color="#9CA3AF", lw=0.8)


def plot_loss_breakdown(fig: Figure, lo) -> None:
    """Iron losses by region (plus the magnets) and by mechanism."""
    pm, sl, wd = getattr(lo, "magnets", None), getattr(lo, "sleeve", None), getattr(lo, "wedges", None)
    ax1, ax2 = fig.subplots(1, 2)
    regions = dict(lo.regions) | ({"Magnets": pm.total} if pm is not None else {}) | (
        {"Sleeve": sl.total} if sl is not None else {}) | ({"Wedges": wd.total} if wd is not None else {})
    # muted colours as in the total breakdown: iron regions in greys, magnets / sleeve / wedges their group colour;
    # the mechanisms in grey shades
    region_color = lambda k: _TOTAL_COLORS.get(k) or _TOTAL_COLORS.get(f"Iron: {title_case(k)}", "#64748B")
    mech_colors = ("#334155", "#64748B", "#94A3B8", "#CBD5E1")
    mechanisms = {k: v for k, v in lo.components.items() if v > 0}
    for ax, data, colors, title in (
        (ax1, regions, [region_color(k) for k in regions],
         "Losses by region" if pm is not None or sl is not None or wd is not None else "Iron losses by region"),
        (ax2, mechanisms, [mech_colors[i % len(mech_colors)] for i in range(len(mechanisms))],
         "Iron losses by mechanism"),
    ):
        # (the category names in Title Case like those of the total breakdown; two words on two lines)
        bars = ax.bar([title_case(k).replace(" ", "\n") for k in data], list(data.values()), color=colors)
        ax.bar_label(bars, fmt="%.1f W", fontsize=8)
        ax.set_ylabel("Loss [W]")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    total = f"Iron {lo.total:.1f} W" + (f" + magnets {pm.total:.1f} W" if pm is not None else "") + (
        f" + sleeve {sl.total:.1f} W" if sl is not None else "") + (f" + wedges {wd.total:.1f} W" if wd is not None
                                                                     else "")
    if pm is not None or sl is not None or wd is not None:
        total += f" = {lo.total + lo.magnet_total + lo.sleeve_total + lo.wedge_total:.1f} W"
    fig.suptitle(f"{total} at {lo.speed_rpm:g} rpm ({lo.frequency_hz:.0f} Hz)", fontsize=11, wrap=True)


def total_loss_parts(lo, iron: str = "region") -> dict[str, float]:
    """All losses of the full-rotation result by source [W]: copper (stator, field winding), iron by region
    (``iron="region"``) or by mechanism (``iron="mechanism"``: hysteresis, eddy current, excess), magnets, sleeve,
    wedges (only the parts that were calculated)."""
    parts: dict[str, float] = {}
    if getattr(lo, "copper_stator", None) is not None:
        parts |= stator_copper_parts(lo.copper_stator, getattr(lo, "copper_ac", None),
                                     getattr(lo, "copper_ac_circulating", None))
    if getattr(lo, "copper_rotor", None) is not None:
        parts["Field Winding Copper"] = lo.copper_rotor
    if iron == "mechanism":
        parts |= {f"Iron: {title_case(k)}": v for k, v in lo.components.items() if v > 0}
    else:
        parts |= {f"Iron: {k.title()}": v for k, v in lo.regions.items()}
    for key, name in (("magnets", "Magnets"), ("sleeve", "Sleeve"), ("wedges", "Wedges")):
        part = getattr(lo, key, None)
        if part is not None:
            parts[name] = part.total
    for name, v in (getattr(lo, "mechanical_parts", None) or {}).items():  # friction, windage
        parts[f"Mechanical: {title_case(name)}"] = v
    return parts


def stator_copper_parts(total: float, ac: float | None, circulating: float | None) -> dict[str, float]:
    """The stator copper loss ``total`` [W] in its parts: without AC losses one part; with them DC (the resistance
    estimate, end windings included) and the AC excess of the active part – split into the eddy currents inside the
    conductors (skin, proximity) and the circulating currents (strands of a bundle, parallel paths) where those
    flow (``circulating`` > 0.1 % of the excess; None: not split)."""
    if ac is None:
        return {"Stator Copper": total}
    out = {"Stator Copper DC": total - ac}
    if circulating is not None and ac > 0 and circulating > 1e-3 * ac:
        out["Stator Copper AC: Eddy"] = ac - circulating
        out["Stator Copper AC: Circulating"] = circulating
    else:
        out["Stator Copper AC"] = ac
    return out


# loss colours: copper brown / orange, iron grey, magnets green, sleeve violet, wedges teal (also the load profile)
_TOTAL_COLORS = {"Stator Copper": "#B45309", "Field Winding Copper": "#D97706", "Iron: Stator Teeth": "#64748B",
                 # the stator copper split by the AC winding losses: DC as the whole, the AC parts lighter
                 "Stator Copper DC": "#B45309", "Stator Copper AC": "#EA580C", "Stator Copper AC: Eddy": "#EA580C",
                 "Stator Copper AC: Circulating": "#FDBA74",
                 "Iron: Stator Yoke": "#334155", "Iron: Rotor": "#94A3B8", "Magnets": "#16A34A",
                 "Sleeve": "#7C3AED", "Wedges": "#0891B2",
                 # the mechanical losses in pink shades
                 "Mechanical: Bearings": "#BE185D", "Mechanical: Windage (Air Gap)": "#DB2777",
                 "Mechanical: Windage (End Faces)": "#F472B6", "Mechanical: Friction and Windage": "#DB2777",
                 # the iron loss mechanisms in grey shades
                 "Iron: Hysteresis": "#334155", "Iron: Eddy Current": "#64748B", "Iron: Excess": "#94A3B8"}


GROUP_COLORS = {"Copper": "#B45309", "Iron": "#64748B", "Magnets": "#16A34A", "Sleeve": "#7C3AED",
                "Wedges": "#0891B2", "Mechanical": "#DB2777"}


def loss_groups(parts: dict) -> dict:
    """The parts of a loss breakdown in groups: copper, iron, magnets, sleeve, wedges (the non-zero ones)."""
    groups = {"Copper": sum(v for k, v in parts.items() if "Copper" in k),
              "Iron": sum(v for k, v in parts.items() if k.startswith("Iron")),
              "Magnets": parts.get("Magnets", 0.0), "Sleeve": parts.get("Sleeve", 0.0),
              "Wedges": parts.get("Wedges", 0.0),
              "Mechanical": sum(v for k, v in parts.items() if k.startswith("Mechanical"))}
    return {k: v for k, v in groups.items() if v > 0}


def plot_breakdown(fig: Figure, parts: dict, colors: dict, unit: str, title: str, bar_title: str = "By source",
                   groups: dict | None = None, notes: dict | None = None) -> None:
    """A breakdown: the parts as horizontal bars with value and share (``notes``: a further text per part, e.g. the
    split by operation) and a donut of the shares by group (``groups``, else the parts) with the total in its middle
    and its legend below – the bars get the wider half, the donut room for its legend. A narrow (portrait) figure
    stacks them: the bars on top, the donut below with its legend beside it (not a tiny donut)."""
    total = sum(parts.values())
    w_in, h_in = fig.get_size_inches()
    stacked = w_in < 1.3 * h_in
    gs = (fig.add_gridspec(2, 1, height_ratios=(1.35, 1), hspace=0.08) if stacked
          else fig.add_gridspec(1, 2, width_ratios=(1.55, 1), wspace=0.08))
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    names = list(parts)[::-1]  # the first one on top
    y = np.arange(len(names))
    vals = [parts[n] for n in names]
    bars = ax1.barh(y, vals, color=[colors.get(n, "#9CA3AF") for n in names], height=0.62)
    share = lambda v: f" ({100 * v / total:.0f} %)" if total > 0 else ""
    ax1.bar_label(bars, labels=[f"{parts[n]:.1f} {unit}{share(parts[n])}" + (f"\n{notes[n]}" if notes and notes.get(n)
                                                                              else "") for n in names],
                  fontsize=8.5, padding=4, linespacing=1.1)
    ax1.set_yticks(y, names, fontsize=9)
    pad = max(0, 3 - len(names)) / 2  # few parts: slim bars in the middle, not stretched
    ax1.set_ylim(-0.6 - pad, len(names) - 0.4 + pad)
    ax1.set_xlim(0, max(max(vals, default=0.0), 1e-12) * (1.75 if notes else 1.5))
    ax1.set_xlabel(f"[{unit}]")
    ax1.set_title(bar_title, fontsize=10)
    ax1.grid(axis="x", alpha=0.3)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    groups = groups if groups else {k: v for k, v in parts.items() if v > 0}
    gcolors = {**GROUP_COLORS, **colors}  # (the colours passed first)
    if total > 0 and groups:
        wedges, _, pcts = ax2.pie(list(groups.values()), colors=[gcolors.get(k, "#9CA3AF") for k in groups],
                                  autopct=lambda p: f"{p:.0f} %" if p >= 5 else "", pctdistance=0.8, startangle=90,
                                  counterclock=False, radius=1.0,
                                  wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 1.5},
                                  textprops={"fontsize": 8.5})
        for t in pcts:
            t.set_color("white")
            t.set_fontweight("bold")
        ax2.text(0, 0, f"{total:.0f} {unit}" if total >= 100 else f"{total:.1f} {unit}", ha="center", va="center",
                 fontsize=12, fontweight="bold")
        if stacked:  # (beside the donut: the height is what a stacked donut lacks)
            ax2.legend(wedges, list(groups), loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9,
                       handlelength=1.0)
        else:
            ax2.legend(wedges, list(groups), loc="upper center", bbox_to_anchor=(0.5, 0.02),
                       ncol=min(3, len(groups)), frameon=False, fontsize=9, handlelength=1.0, columnspacing=1.2)
        ax2.set_title("Share of the total", fontsize=10)
        ax2.set_aspect("equal")
    else:
        ax2.set_axis_off()
    fig.suptitle(title, fontsize=11, wrap=True)


def plot_total_loss_breakdown(fig: Figure, lo, iron: str = "region") -> None:
    """Total losses (copper + iron + magnets + sleeve + wedges): every source in W and as a share of the total; the
    iron losses by region (``iron="region"``: stator teeth, stator yoke, rotor) or by mechanism
    (``iron="mechanism"``: hysteresis, eddy current, excess)."""
    parts = total_loss_parts(lo, iron)
    total = sum(parts.values())
    cu = "" if any(k.startswith("Stator Copper") for k in parts) else " (stator copper unknown: no winding resistance)"
    plot_breakdown(fig, parts, _TOTAL_COLORS, "W",
                   f"Total losses {total:.1f} W at {lo.speed_rpm:g} rpm ({lo.frequency_hz:.0f} Hz){cu}",
                   "Losses by source – iron " + ("by mechanism" if iron == "mechanism" else "by region"),
                   loss_groups(parts))


def plot_magnet_losses(fig: Figure, pm, noun: str = "Magnet") -> None:
    """Magnet (or, ``noun`` "Wedge", rotor wedge) eddy-current losses: spectrum over the harmonic orders (rotor frame)
    and the loss of every piece."""
    lo = noun.lower()
    ax1, ax2 = fig.subplots(1, 2, width_ratios=(3, 2))
    h = np.asarray(pm.harmonic_losses)
    orders = np.flatnonzero(h > 0.005 * max(h.sum(), 1e-30))
    # a rotor field that repeats only every P > 1 periods (fractional Q/p): the bars are window bins of one computed
    # period, not orders – its lines lie between them, bin 0 holds the content below ½·f₁ and the leakage
    period = int(getattr(pm, "rotor_period", 1) or 1)
    if len(orders):
        order_of = np.asarray(getattr(pm, "harmonic_orders", None) if getattr(pm, "harmonic_orders", None) is not None
                              else np.arange(len(h)), dtype=float)  # the bins' orders (not always whole numbers)
        name = lambda k: "< 1" if period > 1 and order_of[k] == 0 else f"{order_of[k]:g}"
        bars = ax1.bar([name(k) for k in orders], h[orders], color="C3")
        ax1.bar_label(bars, labels=[f"{100 * h[k] / h.sum():.0f} %" for k in orders], fontsize=7)
    if period > 1:
        dom = float(getattr(pm, "dominant_order", 0) or 0)
        ax1.set_xlabel(f"Bin of one computed period (× f₁) – the rotor field repeats every {period} periods: its lines "
                       "lie between the bins; < 1: content below ½·f₁ and leakage", wrap=True)
        ax1.set_title(f"{noun} losses by frequency bin" + (f" (dominant line {dom:g}·f₁ = {dom * pm.frequency_hz:.0f} Hz)"
                                                          if dom > 0 else ""), fontsize=11, wrap=True)
    else:
        ax1.set_xlabel("Harmonic order in the rotor frame (× f₁)")
        ax1.set_title(f"{noun} losses by harmonic", fontsize=11)
    ax1.set_ylabel("Loss [W] (whole machine)")
    ax1.grid(axis="y", alpha=0.3)
    names = [f"#{k + 1}" for k in range(len(pm.per_magnet))]
    bars = ax2.bar(names, pm.per_magnet, color="C1")
    ax2.bar_label(bars, labels=[f"{v:.2f} W\nk_ax {k:.2f}" for v, k in zip(pm.per_magnet, pm.k_axial, strict=True)],
                  fontsize=7)
    ax2.set_xlabel(f"{noun} of the modelled section")
    ax2.set_ylabel(f"Loss per {lo} [W] (stack length)")
    ax2.set_title(f"Loss per {lo}", fontsize=11)
    ax2.grid(axis="y", alpha=0.3)
    d = pm.data
    seg = (f"{d.label}, one piece per wedge" if noun != "Magnet" else
           f"{d.nc} × {d.segments_axial} segments (b ≈ {float(np.max(pm.segment_width_mm)):.1f} mm, "
           f"l = {pm.segment_length_mm:.1f} mm)")
    ax1.margins(y=0.12)
    ax2.margins(y=0.15)
    fig.suptitle(f"{noun} eddy-current losses {pm.total:.1f} W at {pm.speed_rpm:g} rpm (2D without end correction "
                 f"{pm.total_2d:.1f} W)\nσ = {d.conductivity_ms_m:g} MS/m, {seg}", fontsize=10, wrap=True)


def plot_emf_harmonics(ax: Axes, sw: SweepResult, max_order: int = 25) -> None:
    """Harmonic spectrum of the phase and line-to-line voltage (% of the phase fundamental)."""
    from .analysis import emf_harmonics

    ax.clear()
    _, e = sw.back_emf()
    _, line, _ = sw.line_emf()
    hp, hl = emf_harmonics(e[:, 0], max_order), emf_harmonics(line[:, 0], max_order)
    ref = hp[1] if hp[1] > 0 else 1.0
    k = np.arange(1, max_order + 1)
    ax.bar(k - 0.2, 100 * hp[1:] / ref, width=0.4, color="C0", label="phase winding v_A")
    ax.bar(k + 0.2, 100 * hl[1:] / ref, width=0.4, color="#9CA3AF", label="line-to-line v_AB")
    ax.set_xticks(k[::2] if max_order > 15 else k)
    ax.set_xlabel("Harmonic order")
    ax.set_ylabel("Amplitude [% of the phase fundamental]")
    thd = math.sqrt(float(np.sum(hp[2:] ** 2))) / ref
    ax.set_title(f"Voltage harmonics at {sw.speed_rpm:g} rpm – THD (phase) {100 * thd:.1f} %", fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 200)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)


def _slice_emf(sw) -> list:
    """Per skew slice: (angle, phase voltages e = dψ/dt) at the speed of the rotation shown."""
    from .analysis import back_emf

    out = []
    for r in _skew_parts(sw):
        ang, psi = r.flux_linkage_full_period()
        out.append((ang, back_emf(psi, sw.model.pole_pairs, sw.speed_rpm)))
    return out


def _line_of(e: np.ndarray, connection: str) -> np.ndarray:
    """Line-to-line voltages AB/BC/CA of the phase voltages ``e`` (as :meth:`SweepResult.line_emf`)."""
    return e - e.mean(axis=1)[:, None] if connection == "delta" else e - np.roll(e, -1, axis=1)


def plot_back_emf(ax: Axes, sw: SweepResult) -> None:
    """Phase voltages e = dψ/dt of the three windings and the line voltage v_AB (dotted); a step-skewed rotor: the
    phase voltages of every slice too (hidden until their legend entry is clicked)."""
    ax.clear()
    ang, e = sw.back_emf()
    _, line, e0 = sw.line_emf()
    for k, name in enumerate("ABC"):
        ax.plot(ang, e[:, k], color=PHASE_COLORS[k], lw=1.2, label=f"v_{name}")
    fg = matplotlib.rcParams["text.color"]
    delta = sw.connection == "delta"
    ax.plot(ang, line[:, 0], color=fg, lw=1.0, ls=":", label="v_AB (line, Δ: v_A − v_0)" if delta else "v_AB (line)")
    if delta and np.ptp(e0) > 1e-3 * max(float(np.ptp(e)), 1e-12):  # triplen harmonics: circulating current
        ax.plot(ang, 3 * e0, color="#D97706", lw=1.0, ls="--", label="3·v_0 (drives the Δ circulating current)")
    slices = _slice_curves(ax, sw, _slice_emf(sw))
    ax.set_xlabel("Rotor position [° el.]")
    unit = "V per turn" if sw.base.flux_linkage_per_turn else "V"
    ax.set_ylabel(f"Phase voltage [{unit}]")
    ax.set_title(f"Phase voltage dψ/dt at {sw.speed_rpm:g} rpm – phase windings in "
                 f"{sw.connection}", fontsize=10, wrap=True)
    ax.grid(alpha=0.3)
    _slice_legend(ax, slices, fontsize=9, ncol=3 if delta else 4, loc="upper right")


def plot_line_voltage(ax: Axes, sw: SweepResult) -> None:
    """The three line-to-line voltages v_AB, v_BC, v_CA at the terminals (star: v_A − v_B …; delta: the winding
    voltage without its zero-sequence part); a step-skewed rotor: those of every slice too (hidden)."""
    ax.clear()
    ang, line, _e0 = sw.line_emf()
    for k, name in enumerate(("AB", "BC", "CA")):
        ax.plot(ang, line[:, k], color=PHASE_COLORS[k], lw=1.2, label=f"v_{name}")
    slices = _slice_curves(ax, sw, [(a, _line_of(e, sw.connection)) for a, e in _slice_emf(sw)])
    ax.set_xlabel("Rotor position [° el.]")
    unit = "V per turn" if sw.base.flux_linkage_per_turn else "V"
    ax.set_ylabel(f"Line voltage [{unit}]")
    peak = float(np.max(np.abs(line))) if line.size else 0.0
    ax.set_title(f"Line voltage at {sw.speed_rpm:g} rpm – {sw.connection} connection (peak {peak:.4g} {unit})",
                 fontsize=10, wrap=True)
    ax.grid(alpha=0.3)
    _slice_legend(ax, slices, fontsize=9, ncol=3, loc="upper right")


def plot_field_voltage(ax: Axes, sw: SweepResult, r_f: float | None) -> None:
    """EESM field winding (all poles in series): resistive voltage R_f·I_f (DC), the voltage induced by the
    stator field as the rotor turns (dψ_f/dt, slot and MMF harmonics) and their sum at the terminals."""
    ax.clear()
    fv = sw.field_voltage(r_f)
    fg = matplotlib.rcParams["text.color"]
    if fv is None:
        ax.text(0.5, 0.5, "No field flux linkage in this result (re-run the rotation)", ha="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return
    ang, u_r, u_ind = fv
    per_turn = sw.model.field_excitation.get("unit") != "A"
    unit = "V per turn" if per_turn else "V"
    ax.plot(ang, u_ind, color="#2A86D8", lw=1.3, label="induced dψ_f/dt")
    if np.isfinite(u_r):
        ax.axhline(u_r, color=fg, lw=1.0, ls="--", label=f"R_f·I_f = {u_r:.3g} V")
        ax.plot(ang, u_r + u_ind, color="#F7931E", lw=1.6, label="terminal voltage u_f")
    ax.set_xlabel("Rotor position [° el.]")
    ax.set_ylabel(f"Field winding voltage [{unit}]")
    ripple = float(np.ptp(u_ind))
    ax.set_title(f"Field winding voltage at {sw.speed_rpm:g} rpm (all poles in series) – induced ripple "
                 f"{ripple:.3g} {unit} pk-pk", fontsize=10, wrap=True)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")


MAP_Y_AXES = (("torque", "Torque [Nm]"), ("power", "Mechanical power [kW]"))


def _map_y(speed_rpm, torque, y_axis: str):
    """Ordinate of an efficiency-map plot: the torque itself or the mechanical power P = T·ω [kW]."""
    if y_axis == "power":
        return np.asarray(torque) * np.asarray(speed_rpm) * math.pi / 30.0 / 1e3
    return np.asarray(torque)


def _map_axes(ax, em, y_axis: str) -> None:
    """Envelope line, limits and labels of an efficiency-map plot (torque or power over speed); with a generator
    map its envelope below the axis."""
    env = _map_y(em.speed_rpm, em.envelope, y_axis)
    ax.plot(em.speed_rpm, env, "-", color=matplotlib.rcParams["text.color"], lw=2,
            label="maximum power" if y_axis == "power" else "maximum torque")
    ax.set_xlim(0, em.speed_rpm.max())
    gm = getattr(em, "generator_map", None)
    lo = 0.0
    if gm is not None:
        genv = -_map_y(gm.speed_rpm, gm.envelope, y_axis)
        ax.plot(gm.speed_rpm, genv, "--", color=matplotlib.rcParams["text.color"], lw=2,
                label="maximum braking power" if y_axis == "power" else "maximum braking torque")
        ax.axhline(0.0, color=matplotlib.rcParams["text.color"], lw=0.8)
        lo = float(np.nanmin(genv)) * 1.05
    ax.set_ylim(lo, float(np.nanmax(env)) * 1.05)
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel(dict(MAP_Y_AXES)[y_axis])


# map quantities with a fixed colour scale (comparable between machines and strategies): key -> (min, max, colour
# step, contour-line step); values outside are drawn in the edge colours
FIXED_MAP_SCALES = {"load_angle": (0.0, 90.0, 5.0, 10.0)}


def plot_efficiency_map(fig: Figure, em, key: str = "eta", y_axis: str = "torque", profile=None,
                        profile_result=None, eta_range: tuple[float, float] | None = None) -> None:
    """Contour of one efficiency-map quantity over speed and torque (or mechanical power), with the envelope; a
    generator map (``em.generator_map``) below the torque axis; ``profile``: the operating points of a load profile
    on top. ``eta_range``: colour range of the efficiency [%] (default: automatic; 0.5 % steps either way)."""
    from matplotlib.ticker import MaxNLocator

    label, unit = em.quantities()[key]
    gm = getattr(em, "generator_map", None)
    parts = [em] + ([gm] if gm is not None and key in gm.data else [])
    ax = fig.add_subplot()
    finite = np.concatenate([m.data[key][np.isfinite(m.data[key])] for m in parts])
    if finite.size == 0:
        ax.text(0.5, 0.5, "No operating points", ha="center", va="center", transform=ax.transAxes)
        return
    grids = []
    for m in parts:  # filled up to the envelope; the generator below the axis
        s, t, z = m.contour_grid(m.data[key], m.edge.get(key))
        grids.append((s, _map_y(s, -t if m is gm else t, y_axis), z))
    if key == "eta":
        if eta_range is not None:  # a colour range of the user (comparable between machines)
            lo, hi = sorted(float(v) for v in eta_range)
        else:  # automatic: from the 3rd percentile (at least 50 %) up to the peak
            lo, hi = max(50.0, math.floor(np.nanpercentile(finite, 3))), finite.max()
        lo, hi = math.floor(lo * 2) / 2, max(math.ceil(hi * 2) / 2, math.floor(lo * 2) / 2 + 0.5)
        # whole 0.5 % steps, the colour bar ticks on whole percent (not 25 uneven levels per machine)
        kw = {"levels": np.arange(lo, hi + 0.25, 0.5), "cmap": "turbo"}
        clip = (lo, hi)
        lines = [v for v in (60, 70, 80, 85, 88, 90, 92, 93, 94, 95, 96, 97, 98, 99) if lo < v < finite.max()]
    elif key == "i_f" and finite.min() < 0:  # HESM: signed field current – a diverging scale symmetric about 0
        lim = float(np.abs(finite).max())
        kw = {"levels": MaxNLocator(20, symmetric=True).tick_values(-lim, lim), "cmap": "RdBu_r"}
        clip = (None, None)
        lines = [v for v in MaxNLocator(8, symmetric=True).tick_values(-lim, lim)[1:-1]
                 if finite.min() < v < finite.max()]
    elif key in FIXED_MAP_SCALES:
        lo, hi, step, line_step = FIXED_MAP_SCALES[key]
        if gm is not None:  # generator: negative load angles
            lo = -hi
        kw = {"levels": np.arange(lo, hi + step / 2, step), "cmap": "turbo"}
        clip = (lo, hi)
        lines = [v for v in np.arange(lo + line_step, hi, line_step) if finite.min() < v < finite.max()]
    else:
        kw = {"levels": MaxNLocator(20).tick_values(finite.min(), finite.max()), "cmap": "turbo"}
        clip = (None, None)
        lines = MaxNLocator(8).tick_values(finite.min(), finite.max())[1:-1]
    absorbs = False  # generator cells with η < 0: the losses exceed the braking power
    for s, t, z in grids:
        zc = np.clip(z, *clip) if clip != (None, None) else z
        if key == "eta" and np.nanmin(z, initial=0.0) < 0:  # not the "≤ lo" colour: an own grey, hatched
            neg = np.where(np.isfinite(z), (z < 0).astype(float), np.nan)
            zc = np.where(z < 0, np.nan, zc)
            if np.nanmax(neg, initial=0.0) > 0:
                ax.contourf(s, t, neg, levels=[0.5, 1.5], colors=["#9CA3AF"], hatches=["//"], alpha=0.9)
                absorbs = True
        cf = ax.contourf(s, t, zc, **kw)
        if len(lines):
            cs = ax.contour(s, t, z, levels=lines, colors="black", linewidths=0.6, alpha=0.8)
            ax.clabel(cs, fmt="%.4g", fontsize=7)
    _map_axes(ax, em, y_axis)
    if key == "eta":
        v, n, tq = em.peak("eta")
        p_kw = tq * n * math.pi / 30.0 / 1e3
        ax.plot(n, float(_map_y(n, tq, y_axis)), "w*", ms=13, mec="black",
                label=f"η_max = {v:.2f} % ({n:.0f} rpm, {tq:.1f} Nm, {p_kw:.1f} kW)")
        if gm is not None:
            v, n, tq = gm.peak("eta")
            ax.plot(n, float(_map_y(n, -tq, y_axis)), "w*", ms=11, mec="black",
                    label=f"generator η_max = {v:.2f} % ({n:.0f} rpm, {-tq:.1f} Nm)")
    if profile is not None:
        from ..loadprofile.plots import overlay_profile

        overlay_profile(ax, profile, y_axis, profile_result, n_max=float(em.speed_rpm[-1]))  # the map: up to n_max
    cb = fig.colorbar(cf, ax=ax, label=f"{label} [{unit}]" if unit and unit != "-" else label)
    if key == "eta":  # ticks on whole steps of 0.5, 1, 2, 5 or 10 % (at most ≈ 12)
        lo, hi = kw["levels"][0], kw["levels"][-1]
        step = next(st for st in (0.5, 1.0, 2.0, 5.0, 10.0) if (hi - lo) / st <= 12)
        cb.set_ticks(np.arange(math.ceil(lo / step) * step, hi + step / 4, step))
    ax.set_title(f"{label} – {em.label}\n({voltage_limit_label(em.connection)} = {em.v_max:.0f} V, "
                 f"{em.connection}, Î ≤ {em.i_max:g} A, R_s = {em.r_phase * 1e3:.1f} mΩ)", fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    if absorbs:
        from matplotlib.patches import Patch

        handles.append(Patch(facecolor="#9CA3AF", hatch="//"))
        labels.append("η < 0: losses above the braking power (draws electrical power)")
    ax.legend(handles, labels, fontsize=9, loc="upper right")
    ax.grid(alpha=0.25)


def plot_efficiency_difference(fig: Figure, a, b, key: str = "eta", y_axis: str = "torque") -> None:
    """Difference A − B of one quantity between two operating strategies (diverging colours)."""
    label, unit = a.quantities()[key]
    z = a.data[key] - b.data[key]
    ax = fig.add_subplot()
    finite = z[np.isfinite(z)]
    if finite.size == 0 or np.abs(finite).max() < 1e-12:
        ax.text(0.5, 0.5, f"No difference in {label}", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    lim = float(np.abs(finite).max())
    edge = a.edge[key] - b.edge[key] if key in a.edge and key in b.edge else None
    s, t, z = a.contour_grid(z, edge)  # filled up to the envelope
    cf = ax.contourf(s, _map_y(s, t, y_axis), z, levels=np.linspace(-lim, lim, 25), cmap="RdBu_r")
    _map_axes(ax, a, y_axis)
    fig.colorbar(cf, ax=ax, label=f"Δ {label} [{unit}]" if unit and unit != "-" else f"Δ {label}")
    ax.set_title(f"Δ {label}:  {a.label}  −  {b.label}\n(red: A larger, blue: B larger; max |Δ| = {lim:.3g})",
                 fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.25)


def mech_rotor(mr) -> str:
    """" of the inner rotor" / " of the outer rotor" for a double-rotor machine (which rotor the mechanics computed),
    else ""."""
    label = getattr(mr, "label", "")
    return f" of the {label}" if label else ""


def gap_growth_note(mr) -> str:
    """The sense of the radial growth for an outer rotor: it widens the air gap (an inner rotor's narrows it)."""
    return " (outer rotor: growth widens the gap)" if getattr(mr, "outer", False) else ""


def _mech_full(mr, values: np.ndarray, nodes: np.ndarray):
    """Replicate a sector result around the rotor: (nodes, triangles, values) of every sector."""
    reps = round(360.0 / mr.sector_deg)
    out_n, out_t, out_v = [], [], []
    for k in range(reps):
        a = math.radians(k * mr.sector_deg)
        c, s = math.cos(a), math.sin(a)
        out_n.append(nodes @ np.array([[c, s], [-s, c]]))
        out_t.append(mr.tri + k * len(nodes))
        out_v.append(values)
    return np.vstack(out_n), np.vstack(out_t), np.concatenate(out_v)


def plot_mech_stress(fig: Figure, ax: Axes, mr, ev: dict, full: bool = False) -> None:
    """Von Mises stress of the centrifugal load at the evaluation speed (sector or whole rotor)."""
    vm = mr.von_mises_at(ev["speed_rpm"]) / 1e6
    nodes, tri, v = _mech_full(mr, vm, mr.nodes) if full else (mr.nodes, mr.tri, vm)
    y = ev["yield"] / 1e6
    # up to the largest (0.1 mm averaged) peak of all parts: single elements at sharp corners above it are saturated –
    # they would otherwise compress the rest of the scale. Not the lamination's yield strength: a sleeve or a shaft
    # with a higher strength would look "failed" (red)
    peaks = [d["max"] / 1e6 for d in ev.get("regions", {}).values()]
    top = float(max(peaks)) if peaks and max(peaks) > 0 else float(vm.max()) if vm.max() > 0 else 1.0
    norm = Normalize(0.0, top)
    ax.clear()
    ax.tripcolor(Triangulation(nodes[:, 0], nodes[:, 1], tri), facecolors=v, cmap=CMAP, norm=norm, shading="flat")
    reps = round(360.0 / mr.sector_deg) if full else 1
    edges = mr.outlines()
    for k in range(reps):
        a = math.radians(k * mr.sector_deg)
        rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        ax.add_collection(LineCollection(edges @ rot, colors="white", linewidths=0.4, alpha=0.6))
    peak, k = mr.peak_von_mises(mr.stress_at(ev["speed_rpm"]), "iron")
    c = mr.nodes[mr.tri[k]].mean(axis=0)
    ax.plot(*c, "w*", ms=12, mec="black", label=f"peak lamination {peak / 1e6:.0f} MPa (0.1 mm mean)")
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(f"Von Mises stress{mech_rotor(mr)} at {ev['speed_rpm']:.0f} rpm (centrifugal) – lamination safety "
                 f"factor {ev['safety']:.2f} (R_p0.2 = {y:.0f} MPa)" + ("  – S < 1" if ev["safety"] < 1 else ""),
                 fontsize=10, wrap=True)
    ax.legend(fontsize=9, loc="upper right")
    fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=ax, label="σ_vM [MPa]", shrink=0.85,
                 extend="max" if vm.max() > top else "neither")


def plot_mech_deformation(fig: Figure, ax: Axes, mr, ev: dict) -> None:
    """Deformed rotor sector (exaggerated) coloured by the displacement magnitude."""
    u = mr.u_at(ev["speed_rpm"]) * 1e3  # [mm]
    mag = np.hypot(u[:, 0], u[:, 1])
    scale = 0.03 * mr.r_out / max(mag.max(), 1e-12)
    nodes = mr.nodes + scale * u
    norm = Normalize(0.0, float(mag.max() * 1e3))
    ax.clear()
    ax.add_collection(LineCollection(mr.outlines(), colors="gray", linewidths=0.4, alpha=0.6, linestyles=":"))
    ax.tripcolor(Triangulation(nodes[:, 0], nodes[:, 1], mr.tri), mag * 1e3, cmap=CMAP, norm=norm,
                 shading="gouraud")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(f"Displacement{mech_rotor(mr)} at {ev['speed_rpm']:.0f} rpm (deformation × {scale:.0f}); radial "
                 f"growth {ev['growth_max'] * 1e3:.1f} µm = {ev['growth_gap_pct']:.1f} % of the air gap"
                 + gap_growth_note(mr), fontsize=10, wrap=True)
    fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=ax, label="|u| [µm]", shrink=0.85)


def plot_mech_speed(fig: Figure, mr, ev: dict, n_max: float) -> None:
    """Maximum von Mises stress per region over speed with the yield strength."""
    from matplotlib.transforms import blended_transform_factory

    from .mechanics import REGION_LABELS

    ax = fig.add_subplot()
    n = np.linspace(0.0, max(ev["speed_rpm"], min(ev["yield_speed"], 3 * n_max)) * 1.1, 200)
    # every part its own colour; its strength line dashed in the same colour
    colors = {"iron": "C0", "magnet": "C1", "coil": "#B45309", "wedge": "C2", "liner": "#64748B",
              "shaft": "#0D9488", "sleeve": "C3"}
    for reg, s in mr.max_stress_curve(n).items():
        ax.plot(n, s / 1e6, lw=2 if reg == "iron" else 1.2, color=colors.get(reg), label=REGION_LABELS[reg])
    ax.axhline(ev["yield"] / 1e6, color=colors["iron"], ls="--", lw=1.2, label="yield strength (lamination)")
    sl = ev.get("sleeve")
    if sl is not None and math.isfinite(sl["strength"]):
        if "retention_hoop" in sl:  # the governing check: bonded model or the magnets held by the sleeve alone
            key = "hoop" if sl["composite"] else "vm"
            ret = np.array([mr.retention(x)[key] for x in n])
            ax.plot(n, ret / 1e6, color=colors["sleeve"], lw=1.2, ls="-.",
                    label=f"sleeve holding the magnets alone ({'hoop' if sl['composite'] else 'von Mises'})")
        ax.axhline(sl["strength"] / 1e6, color=colors["sleeve"], ls="--", lw=1.2,
                   label="sleeve strength" + (" (checked with the hoop stress)" if sl["composite"] else ""))
    wd = ev.get("wedge")
    if wd is not None:
        from .wedge import STRENGTH_LABELS

        ax.axhline(wd["strength"] / 1e6, color=colors["wedge"], ls="--", lw=1.2,
                   label=f"wedge {STRENGTH_LABELS.get(wd['kind'], 'strength')} ({wd['name']})")
    sh = ev.get("shaft")
    if sh is not None:
        ax.axhline(sh["strength"] / 1e6, color=colors["shaft"], ls="--", lw=1.2, label="shaft yield strength")
    ax.axvline(n_max, color="gray", ls=":", lw=1)
    ax.axvline(ev["speed_rpm"], color="gray", ls="--", lw=1)
    low = blended_transform_factory(ax.transData, ax.transAxes)  # at the bottom: clear of the legend
    ax.text(n_max, 0.02, " n_max", fontsize=8, va="bottom", transform=low)
    ax.text(ev["speed_rpm"], 0.08, " overspeed", fontsize=8, va="bottom", transform=low)
    if np.isfinite(ev["yield_speed"]) and ev["yield_speed"] <= n.max():
        ax.plot(ev["yield_speed"], ev["yield"] / 1e6, "o", color=colors["iron"])
        ax.annotate(f"yields at {ev['yield_speed']:.0f} rpm", (ev["yield_speed"], ev["yield"] / 1e6),
                    textcoords="offset points", xytext=(-10, -16), ha="right", fontsize=8)
    ax.set_xlabel("Speed [rpm]")
    ax.set_ylabel("Max. von Mises stress [MPa]")
    pre = getattr(mr, "stress0", None) is not None
    ax.set_title(f"Centrifugal stress{mech_rotor(mr)} over speed"
                 + (" (pre-stress of the interference fits + ∝ n²)" if pre else " (∝ n²)"), fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.9)


def plot_loss_map(fig: Figure, lm, core, speed_rpm: float, magnet=None, sleeve=None, wedge=None) -> None:
    """Iron loss components (and the magnet losses, if ``magnet`` data are given and the map has them) over the
    current plane (the strongest excitation, the largest no-load ψ_d: the highest field level) at ``speed_rpm``."""
    magnet = magnet if getattr(lm, "has_magnets", False) else None
    sleeve = sleeve if getattr(lm, "has_sleeve", False) else None
    wedge = wedge if getattr(lm, "has_wedges", False) and wedge is not None and wedge.sigma > 0 else None
    levels = list(lm.fine_grids(n_current=41, step_deg=1.0, magnet=magnet, sleeve=sleeve, wedge=wedge))
    f, arr = levels[-1]
    i_f = np.asarray(lm.i_f, dtype=float)
    if lm.has_field and len(i_f) > 1:  # the strongest excitation (EESM: the highest level; equal: the higher one)
        k0 = int(np.argmin(np.abs(np.asarray(lm.currents, dtype=float))))  # the no-load row
        psi0 = np.asarray(lm.psi_d)[:, k0, 0]
        f_ref = float(i_f[max(range(len(i_f)), key=lambda j: (float(psi0[j]), j))])
        if f_ref != float(i_f.max()):
            f, arr = min(levels, key=lambda x: abs(x[0] - f_ref))
    f1 = speed_rpm / 60.0 * lm.model.pole_pairs
    fac = np.array([f1, f1**2, f1**1.5])
    # stator and rotor with the loss data of their own lamination
    p = arr["S_stator"] * core.stator.scale * fac + arr["S_rotor"] * core.rotor.scale * fac  # (n_I, n_γ, 3)
    d, q = arr["i_d"], arr["i_q"]
    names = ("Hysteresis", "Eddy current", "Excess", "Total iron loss")
    values = [p[..., 0], p[..., 1], p[..., 2], p.sum(axis=-1)]
    rotor_eddy = magnet is not None or sleeve is not None or wedge is not None
    if rotor_eddy:
        p_pm = (magnet.sigma * f1**2 * arr["S_magnet"] if magnet is not None else 0.0) + (
            f1**2 * arr["S_sleeve"] if sleeve is not None else 0.0) + (f1**2 * arr["S_wedge"] if wedge is not None
                                                                      else 0.0)
        what = " + ".join((["magnets"] if magnet is not None else []) + (["sleeve"] if sleeve is not None else [])
                          + (["wedges"] if wedge is not None else []))
        names += (f"Eddy-current loss\n{what}", "Iron + rotor\neddy-current losses")
        values += [p_pm + np.zeros_like(p[..., 0]), p.sum(axis=-1) + p_pm]
    axes = fig.subplots(2, 3 if rotor_eddy else 2)
    for ax, name, z in zip(axes.flat, names, values, strict=True):
        if np.ptp(z) < 1e-12:
            ax.text(0.5, 0.5, f"{name}: 0 W (k = 0)", ha="center", va="center", transform=ax.transAxes)
        else:
            cf = ax.contourf(d, q, z, levels=15, cmap="inferno")
            fig.colorbar(cf, ax=ax, label="[W]")
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(f"i_d [{lm.current_unit}]", fontsize=8)
        ax.set_ylabel(f"i_q [{lm.current_unit}]", fontsize=8)
    extra = f", i_f = {f:.4g} {lm.field_unit}" if lm.has_field else ""
    title = "Iron and rotor eddy-current losses" if rotor_eddy else "Iron losses"
    scale = "hysteresis ∝ n, eddy ∝ n², excess ∝ n^1.5" + (", rotor eddy currents ∝ n²" if rotor_eddy else "")
    fig.suptitle(f"{title} at {speed_rpm:g} rpm{extra} (scale: {scale})",
                 fontsize=10)