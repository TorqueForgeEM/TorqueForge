"""Matplotlib views of a winding: linear slot layout, harmonic spectrum and coil phasor diagram."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from .plotting import PHASE_COLORS, PHASE_LINES, phase_color
from .slot_fill import HAIRPIN, SlotConductors, SlotSection
from .winding import (
    PHASE_NAMES,
    WindingLayout,
    coil_phasors,
    divides_coils,
    parallel_paths_problem,
    phase_branches,
    phase_coils,
    series_turns,
)

PHASE_LINE_COLORS = [phase_color(p, 1) for p in range(3)]


def _dark() -> bool:
    import matplotlib

    return matplotlib.colors.to_rgb(_fg())[0] > 0.5


def _fg() -> str:
    """Foreground of the current theme (Matplotlib text colour)."""
    import matplotlib

    return matplotlib.rcParams["text.color"]


def plot_slot_layout(ax: Axes, w: WindingLayout) -> None:
    """Slots side by side; per slot the bottom layer is drawn above the top layer."""
    ax.clear()
    rows = [w.top] if w.single_layer else [w.top, w.bottom]
    h = 0.42
    for s in range(w.slots):
        for r, layer in enumerate(rows):
            c = layer[s]
            if c is None:
                continue
            y0 = r * (h + 0.06)
            ax.add_patch(Rectangle((s - 0.4, y0), 0.8, h, facecolor=phase_color(c.phase, c.sign),
                                   edgecolor="#333", linewidth=0.5))
            ax.text(s, y0 + h / 2, c.letter, ha="center", va="center", color="white",
                    fontsize=8 if w.slots <= 48 else 6, fontweight="bold")
        top = len(rows) * (h + 0.06)
        ax.plot([s - 0.46, s - 0.46, s + 0.46, s + 0.46], [top, -0.04, -0.04, top], color=_fg(), alpha=0.5, lw=0.8)
    step = 1 if w.slots <= 36 else (2 if w.slots <= 72 else 4)
    for s in range(0, w.slots, step):
        ax.text(s, -0.14, str(s + 1), ha="center", va="top", fontsize=7, color=_fg(), alpha=0.7)
    ax.set_xlim(-0.8, w.slots - 0.2)
    ax.set_ylim(-0.35, len(rows) * (h + 0.06) + 0.05)
    ax.set_axis_off()
    # two lines: one line is cut off in a narrow window; the layer names as everywhere (winding.py): the
    # model puts the layers side by side, this row view does not say where they lie in the slot
    ax.set_title("Slot layout – A, B, C: positive (go), a, b, c: negative (return) coil sides\n"
                 + ("lower row: top layer (go sides of the coils), upper row: bottom layer (return sides)"
                    if not w.single_layer else "single layer"), fontsize=10)


MAX_BARS = 40


def slot_harmonic_orders(slots: int, poles: int, max_order: float = 30, max_k: int | None = None) -> list[float]:
    """Orders ν = k·Q/p ± 1 (k = 1, 2, … ``max_k``) of the slot harmonics, relative to the working wave
    (|k_w| = k_w1)."""
    p = poles / 2
    out, k = [], 1
    while k * slots / p - 1 <= max_order and (max_k is None or k <= max_k):
        out += [v for v in (k * slots / p - 1, k * slots / p + 1) if 0 < v <= max_order]
        k += 1
    return out


def plot_harmonics(ax: Axes, spectrum: list[tuple[float, float]], slots: int | None = None,
                   poles: int | None = None) -> None:
    """The winding factors of the spectrum. Fractional-slot windings have many sub- and inter-harmonics: the first
    ``MAX_BARS`` orders are drawn, plus the slot harmonics of the first two orders (k = 1, 2) beyond them
    (``slots`` / ``poles`` given); the title says so."""
    ax.clear()
    total = len(spectrum)
    note = ""
    if total > MAX_BARS:
        slot_orders = slot_harmonic_orders(slots, poles, max_k=2) if slots and poles else []
        extra = [(v, k) for v, k in spectrum[MAX_BARS:] if any(abs(v - s) < 1e-9 for s in slot_orders)]
        note = (f"\nfirst {MAX_BARS} of {total} orders (to ν = {spectrum[MAX_BARS - 1][0]:.3g})"
                + (" + slot harmonics ν = kQ/p ± 1 (k ≤ 2) beyond" if extra else ""))
        spectrum = spectrum[:MAX_BARS] + extra
    orders = [v for v, _ in spectrum]
    kws = [k for _, k in spectrum]
    dark = _dark()  # (the fundamental strong, the relevant harmonics, the small ones)
    strong, mid, weak = ("#8FBDF0", "#4C6C9C", "#33415A") if dark else ("#1B4F9C", "#9DB4D8", "#D5DDE9")
    colors = [strong if v == 1 else (mid if k > 0.1 else weak) for v, k in spectrum]
    ax.bar(range(len(orders)), kws, color=colors)
    if len(orders) > MAX_BARS:  # the orders left out lie between
        ax.axvline(MAX_BARS - 0.5, color=_fg(), lw=0.8, ls=(0, (3, 2)), alpha=0.6)
    crowded = len(orders) > 20  # many sub- and inter-harmonics: only the orders that matter are labelled
    labels = [f"{v:.3g}" if not crowded or v == 1 or k > 0.1 else "" for v, k in spectrum]
    ax.set_xticks(range(len(orders)), labels, fontsize=7,
                  rotation=90 if crowded or any(isinstance(v, float) for v in orders) else 0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Order ν = n/p (n: pole pairs of the wave around the circumference)")
    ax.set_ylabel(r"$|k_{w\nu}|$")
    ax.set_title("Harmonic spectrum" + note, fontsize=10)
    ax.grid(axis="y")


def plot_phasors(ax: Axes, w: WindingLayout, mode: str = "individual") -> None:
    """Coil EMF phasors chained per phase (``individual``) or the phase resultants (``resultant``).
    The dashed circle is the length of an ideal winding (k_w = 1)."""
    ax.clear()
    ax.add_patch(Circle((0, 0), 1.0, fill=False, linestyle="--", color="#BBB"))
    by_phase = coil_phasors(w)
    n_max = max((len(p) for p in by_phase), default=0)
    if n_max:
        scale = 1.0 / (2 * n_max)
        for ph, coils in enumerate(by_phase):
            if not coils:
                continue
            color = PHASE_LINE_COLORS[ph]
            pts = [0j, *np.cumsum(coils)] if mode == "individual" else [0j, sum(coils)]
            pts = [p * scale for p in pts]
            lw = 1.6 if mode == "individual" else 3.0
            for a, b in pairwise(pts):
                ax.annotate("", xy=(b.real, b.imag), xytext=(a.real, a.imag),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "shrinkA": 0, "shrinkB": 0})
            tip = pts[-1]
            off = tip / abs(tip) * 0.09 if abs(tip) > 0 else 0
            ax.text((tip + off).real, (tip + off).imag, PHASE_NAMES[ph], color=color, fontweight="bold",
                    ha="center", va="center")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Phasor diagram (slot star)", fontsize=10)


def plot_connection(ax: Axes, w: WindingLayout, turns_per_coil: float, a: int, connection: str = "star") -> None:
    """All three phases: the coils of every phase as series chains (rows, the ``a`` parallel branches
    stacked) from the phase terminal (left) to the winding end (right); the ends joined in the star point
    N (star) or each one connected to the terminal of the next phase (delta: A→B, B→C, C→A). Every box
    shows the coil's slots and its turns."""
    ax.clear()
    ax.set_axis_off()
    fg = _fg()
    # the N_s of the model: a must divide the coils of a phase (else no winding exists and nothing is computed)
    st = series_turns(w, turns_per_coil, a) if divides_coils(w, a) else None
    all_branches = [phase_branches(w, a, ph) for ph in range(3)]
    problem = parallel_paths_problem(w, a) if any(b is None for b in all_branches) else ""
    if problem:
        all_branches = [[phase_coils(w, ph)] for ph in range(3)]
    n = len(all_branches[0][0])
    pitch, box_w, box_h, row_h, gap = 1.35, 1.0, 0.62, 1.0, 0.75
    x0, x_end = 1.2, 1.2 + n * pitch - (pitch - box_w)
    fs = 8 if n <= 12 else (7 if n <= 18 else 6)
    y_mids, y = [], 0.0
    for ph, branches in enumerate(all_branches):
        pos, neg = PHASE_COLORS[ph]
        line = PHASE_LINE_COLORS[ph]
        y_top = y
        for branch in branches:
            ax.plot([x0 - 0.5, x0], [y, y], color=line, lw=1.2)
            for k, c in enumerate(branch):
                x = x0 + k * pitch
                ax.add_patch(FancyBboxPatch((x, y - box_h / 2), box_w, box_h,
                                            boxstyle="round,pad=0.02,rounding_size=0.08",
                                            fc=pos if c.sign > 0 else "#FFFFFF", ec=neg, lw=1.3))
                txt_color = "white" if c.sign > 0 else neg
                ax.text(x + box_w / 2, y + 0.12, f"{c.start + 1}→{c.end + 1}", ha="center", va="center",
                        fontsize=fs, color=txt_color, fontweight="bold")
                ax.text(x + box_w / 2, y - 0.16, f"{turns_per_coil:g} t", ha="center", va="center",
                        fontsize=fs - 1, color=txt_color)
                if k < n - 1:
                    ax.plot([x + box_w, x + pitch], [y, y], color=line, lw=1.2)
            ax.plot([x_end, x_end + 0.5], [y, y], color=line, lw=1.2)
            y -= row_h
        y_low = y + row_h
        for xb in (x0 - 0.5, x_end + 0.5):  # bus bars joining the parallel branches
            ax.plot([xb, xb], [y_low, y_top], color=line, lw=2.2)
        y_mids.append((y_top + y_low) / 2)
        y = y_low - row_h - gap
    y_bottom = y + row_h + gap  # lowest branch row

    x_t = x0 - 1.7  # phase terminals
    for ph, ym in enumerate(y_mids):
        line, neg = PHASE_LINE_COLORS[ph], PHASE_COLORS[ph][1]
        ax.add_patch(FancyArrowPatch((x_t, ym), (x0 - 0.5, ym), arrowstyle="-|>", mutation_scale=12, color=line,
                                     lw=1.5))
        ax.add_patch(Circle((x_t, ym), 0.09, fc=ax.get_facecolor(), ec=fg, lw=1.2, zorder=3))
        ax.text(x_t - 0.18, ym, PHASE_NAMES[ph], ha="right", va="center", fontsize=12, fontweight="bold", color=neg)
    if connection == "delta":
        for ph, ym in enumerate(y_mids):  # end of phase ph -> terminal of the next phase
            nxt = (ph + 1) % 3
            line = PHASE_LINE_COLORS[ph]
            x_r = x_end + 0.9 + 0.3 * ph
            x_l = x0 - 0.85 - 0.25 * ph
            y_lane = y_bottom - 0.55 - 0.3 * ph
            ax.plot([x_end + 0.5, x_r, x_r, x_l, x_l], [ym, ym, y_lane, y_lane, y_mids[nxt]], color=line, lw=1.3)
            ax.add_patch(Circle((x_l, y_mids[nxt]), 0.07, color=fg, zorder=3))
            ax.text(x_r + 0.1, ym, f"{PHASE_NAMES[ph]} end → {PHASE_NAMES[nxt]}", ha="left", va="bottom",
                    fontsize=8, color=fg, alpha=0.8)
        y_min, x_max, kind = y_bottom - 0.55 - 0.3 * 2 - 0.4, x_end + 3.6, "delta (Δ)"
    else:
        x_n = x_end + 1.3
        for ph, ym in enumerate(y_mids):
            ax.plot([x_end + 0.5, x_n], [ym, ym], color=PHASE_LINE_COLORS[ph], lw=1.3)
            ax.add_patch(Circle((x_n, ym), 0.07, color=fg, zorder=3))
        ax.plot([x_n, x_n], [y_mids[-1], y_mids[0]], color=fg, lw=2.4)
        ax.text(x_n + 0.2, y_mids[1], "N\n(star point)", ha="left", va="center", fontsize=9, color=fg,
                fontweight="bold")
        y_min, x_max, kind = y_bottom - 0.6, x_end + 3.2, "star (Y)"
    ax.set_xlim(x_t - 0.8, x_max)
    y_top = 0.75
    if problem:  # inside the axes above the drawing: not over the title
        y_top += 0.7
        ax.text((x_t - 0.8 + x_max) / 2, 1.1, f"{problem} Drawn with a = 1.", ha="center", va="center",
                color="#B31A1A", fontsize=9, fontweight="bold")
    ax.set_ylim(y_min, y_top)
    ax.set_aspect("equal")
    a_eff = len(all_branches[0])
    if not problem:
        result = f"N_s = {n * turns_per_coil:g} series turns per phase"
    elif st is not None:  # unequal branch voltages: the model still computes with a (as said in the Windings tab)
        result = f"drawn with a = 1; the model uses a = {a}: N_s = {st['series_turns']:g} series turns per phase"
    else:
        result = f"drawn with a = 1; a = {a} is no winding"
    ax.set_title(f"Connection: {kind} – per phase a = {a_eff} parallel branch(es) × {n} coils in series × N_c = "
                 f"{turns_per_coil:g} turns\n→ {result}", fontsize=10)
    ax.text(0.0, -0.01, "Coloured: coil connected in the positive direction · white: connected reversed "
                        "(slot numbers go → return side)", transform=ax.transAxes, fontsize=8, color=fg, alpha=0.75,
            va="top")


# ---------------------------------------------------------------------- winding diagram (developed view)
def coil_groups(w: WindingLayout) -> list[list[tuple[int, int, int, int]]]:
    """Coils grouped as in a winding diagram: consecutive coils (by start slot) of one phase with the same
    direction. Coil = ``(from slot, to slot, phase, sign of the start conductor)``; groups in slot order."""
    coils = sorted((s, e, ph, w.top[s].sign) for s, e, ph in w.coils)
    groups: list[list] = []
    for c in coils:
        prev = groups[-1][-1] if groups else None
        if prev is not None and prev[2] == c[2] and prev[3] == c[3] and c[0] - prev[0] == 1:
            groups[-1].append(c)
        else:
            groups.append([c])
    if len(groups) > 1 and groups[0][0][0] == 0:  # a group running over the last slot continues the first
        last, first = groups[-1], groups[0]
        if last[-1][2] == first[0][2] and last[-1][3] == first[0][3] and last[-1][0] == w.slots - 1:
            groups[0] = last + first
            groups.pop()
    return groups


def plot_winding_diagram(ax: Axes, w: WindingLayout, phases=(0, 1, 2), connections: bool = True,
                         parallel_paths: int = 1, connection: str = "star") -> str:
    """Classical developed winding diagram: slots as vertical conductors (numbered), every coil drawn with
    its end windings (hexagon) above and below; double layer: the go conductor (top layer, solid) and the
    return conductor (bottom layer, dashed) side by side in the slot.

    ``connections``: the coils of each phase connected in series into ``parallel_paths`` branches (as in the
    Connection view): coil-to-coil jumpers below the end windings, each branch from the phase terminal
    (A, B, C bus) to the star point (N bus) – delta: to the terminal bus of the next phase (A→B, B→C, C→A);
    coils connected reversed are entered at their return conductor.
    Returns a note (empty, or why the connections fall back to one branch)."""
    from .winding import phase_branches

    ax.clear()
    fg = _fg()
    Q = w.slots
    d = 0.0 if w.single_layer else 0.16  # offset of the two layers within a slot
    h_max = 0.13 * w.coil_span + 0.25
    # the diagram always fits the axes: text and line widths follow the width available per slot
    px_slot = ax.get_window_extent().width / (Q + 1.0)
    fs = min(8.0, max(3.5, 0.33 * px_slot))
    lw = min(1.4, max(0.6, 0.05 * px_slot))
    for s in range(Q):  # slot conductors (faint) and numbers
        x = s + 1
        for off in ((0.0,) if w.single_layer else (-d, d)):
            ax.plot([x + off, x + off], [-1, 1], color=fg, lw=0.5, alpha=0.25)
        if Q <= 60 or s % 2 == 0 or fs > 5:
            ax.text(x, 0, str(s + 1), ha="center", va="center", fontsize=fs, color=fg,
                    bbox={"boxstyle": "round,pad=0.12", "fc": ax.get_facecolor(), "ec": "none", "alpha": 0.9})

    solid_kw = {"lw": lw, "solid_capstyle": "round"}
    dashed_kw = {"lw": lw, "ls": (0, (4, 2))}

    def coil(x1, x2, color):
        xm = (x1 + x2) / 2
        h = 0.13 * (x2 - x1) + 0.25
        ret = solid_kw if w.single_layer else dashed_kw
        for dx in ((0.0, -Q) if x2 > Q + 0.5 else (0.0,)):
            a, b, m = x1 + dx, x2 + dx, xm + dx
            ax.plot([a, a], [-1, 1], color=color, **solid_kw)  # go conductor
            ax.plot([a, m], [1, 1 + h], color=color, **solid_kw)
            ax.plot([a, m], [-1, -1 - h], color=color, **solid_kw)
            ax.plot([m, b], [1 + h, 1], color=color, **ret)
            ax.plot([m, b], [-1 - h, -1], color=color, **ret)
            ax.plot([b, b], [-1, 1], color=color, **ret)  # return conductor

    def x_go(c):
        return c.start + 1 - d

    def x_ret(c):
        x = c.start + 1 + ((c.end - c.start) % Q) + d
        return x - Q if x > Q + 0.5 else x

    for s_, e_, ph in w.coils:
        if ph in phases:
            coil(s_ + 1 - d, s_ + 1 + ((e_ - s_) % Q) + d, PHASE_LINE_COLORS[ph])

    y0 = -1 - h_max - 0.25  # first connection row
    row_h = 0.2
    note, y_min = "", y0
    if connections:
        a = parallel_paths
        branches = {ph: phase_branches(w, a, ph) for ph in phases}
        if any(b is None for b in branches.values()):
            note = f"{parallel_paths_problem(w, a)} Drawn with one branch."
            a = 1
            branches = {ph: phase_branches(w, 1, ph) for ph in phases}
        rows: list[list[tuple[float, float]]] = []  # occupied x intervals per row

        def row_for(x1, x2):
            lo, hi = min(x1, x2) - 0.08, max(x1, x2) + 0.08
            for k, occ in enumerate(rows):
                if all(hi < o_lo or lo > o_hi for o_lo, o_hi in occ):
                    occ.append((lo, hi))
                    return k
            rows.append([(lo, hi)])
            return len(rows) - 1

        def wire(x1, x2, color):  # from the lower end of a conductor down to its row, across, up
            y = y0 - row_h * row_for(x1, x2)
            ax.plot([x1, x1, x2, x2], [-1, y, y, -1], color=color, lw=0.8 * lw, alpha=0.95)
            return y

        ends: dict[int, list[tuple[float, float]]] = {}  # phase -> [(branch in, branch out)]
        for ph, brs in branches.items():
            color = PHASE_LINE_COLORS[ph]
            for br in brs:
                for c1, c2 in pairwise(br):  # out of c1 -> in of c2
                    out1 = x_ret(c1) if c1.sign > 0 else x_go(c1)
                    in2 = x_go(c2) if c2.sign > 0 else x_ret(c2)
                    wire(out1, in2, color)
                first, last = br[0], br[-1]
                ends.setdefault(ph, []).append((x_go(first) if first.sign > 0 else x_ret(first),
                                                x_ret(last) if last.sign > 0 else x_go(last)))
        y_bus = y0 - row_h * (len(rows) + 0.8)
        bus_y = {}
        for k, (ph, brs) in enumerate(ends.items()):  # phase terminal buses
            color = PHASE_LINE_COLORS[ph]
            yb = y_bus - 0.3 * k
            bus_y[ph] = yb
            xs = [x_in for x_in, _ in brs]
            for x in xs:
                ax.plot([x, x], [-1, yb], color=color, lw=1.1)
            ax.plot([0.25, max(xs)], [yb, yb], color=color, lw=2.0)
            ax.text(0.2, yb, PHASE_NAMES[ph], ha="right", va="center", color=color, fontsize=9, fontweight="bold")
        y_n = y_bus - 0.3 * len(ends) - 0.15
        outs = [x_out for brs in ends.values() for _, x_out in brs]
        if outs and connection == "delta":  # winding ends to the terminal bus of the next phase
            for ph, brs in ends.items():
                nxt = (ph + 1) % 3
                for _, x in brs:
                    y_to = bus_y.get(nxt, y_n)
                    ax.plot([x, x], [-1, y_to], color=PHASE_LINE_COLORS[ph], lw=1.1, ls=(0, (2, 1.5)))
                    ax.plot(x, y_to, "o", color=PHASE_LINE_COLORS[ph], ms=2.5)
                    if nxt not in bus_y:  # next phase hidden: name where the end goes
                        ax.text(x, y_to - 0.05, f"→{PHASE_NAMES[nxt]}", ha="center", va="top", fontsize=fs,
                                color=PHASE_LINE_COLORS[ph])
            y_n = min(bus_y.values()) if len(bus_y) == 3 else y_n - 0.2
        elif outs:  # star point
            for ph, brs in ends.items():
                for _, x in brs:
                    ax.plot([x, x], [-1, y_n], color=PHASE_LINE_COLORS[ph], lw=1.1, ls=(0, (2, 1.5)))
            ax.plot([0.25, max(outs)], [y_n, y_n], color=fg, lw=2.0)
            ax.text(0.2, y_n, "N", ha="right", va="center", color=fg, fontsize=9, fontweight="bold")
        y_min = y_n
        if a > 1:
            note = note or f"{a} parallel branches per phase."
    ax.set_xlim(-0.3, Q + 0.7)
    ax.set_ylim(y_min - 0.4, 1 + h_max + 0.2)
    ax.set_axis_off()
    kind = "single layer" if w.single_layer else "double layer: solid = top layer, dashed = bottom layer"
    ax.set_title(f"Winding diagram – Q = {Q}, 2p = {w.poles}, y = {w.coil_span} ({kind})"
                 + (f", a = {parallel_paths}, {'delta' if connection == 'delta' else 'star'}" if connections
                    else ""), fontsize=10)
    return note


# ---------------------------------------------------------------------- conductors in a slot
def plot_slot_fill(ax: Axes, section: SlotSection, fill: SlotConductors, w: WindingLayout) -> None:
    """One slot, true to scale, with its round wires or hairpins in the colours of the phases of slot 1."""
    import matplotlib
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import PathPatch

    from .plotting import geometry_path

    ax.clear()
    fg = _fg()
    dark = matplotlib.colors.to_rgb(fg)[0] > 0.5
    ax.add_patch(PathPatch(geometry_path(section.iron), facecolor="#3A475A" if dark else "#E3E8EF", edgecolor="none"))
    ax.add_patch(PathPatch(geometry_path(section.opening), facecolor="none", edgecolor=fg, lw=0.5, alpha=0.35))
    slot = section.slot
    ax.add_patch(PathPatch(geometry_path(slot), facecolor="none", edgecolor=fg, lw=1.0))
    if fill.liner > 0:  # the slot liner along the slot perimeter
        liner = slot.difference(section.lined(fill.liner)[0])
        if not liner.is_empty:
            ax.add_patch(PathPatch(geometry_path(liner), facecolor="#E2B25C", edgecolor="none", zorder=2))

    top, bottom = w.top[0], (w.top[0] if w.single_layer else w.bottom[0])
    by_layer = (top, bottom)
    colors = [phase_color(by_layer[k].phase, by_layer[k].sign) if by_layer[k] is not None else "#9CA3AF"
              for k in fill.layers]
    def shapes(w_, h_):
        if fill.shape == HAIRPIN:
            return [Rectangle((x - w_ / 2, y - h_ / 2), w_, h_) for x, y in fill.centers]
        return [Circle((x, y), w_ / 2) for x, y in fill.centers]

    edge = fg if fill.placed <= 400 else "none"
    if fill.enamel > 0:  # the enamel: a ring around the copper
        ax.add_collection(PatchCollection(shapes(fill.outer_width, fill.outer_height), facecolors="#8A4B14",
                                          edgecolors=edge, linewidths=0.5, zorder=3))
        edge = "none"
    ax.add_collection(PatchCollection(shapes(fill.width, fill.height), facecolors=colors, edgecolors=edge,
                                      linewidths=0.5, zorder=3))

    x0, y0, x1, y1 = slot.bounds
    if not w.single_layer:  # border of the two layers
        if fill.shape == HAIRPIN:
            n_top = int(np.sum(fill.layers == 0))
            if 0 < n_top < fill.placed:
                y = float(fill.centers[n_top - 1, 1] + fill.centers[n_top, 1]) / 2
                ax.plot([x0, x1], [y, y], color=fg, lw=0.8, ls=(0, (4, 2)), zorder=4)
        else:
            ax.plot([0, 0], [y0, y1], color=fg, lw=0.8, ls=(0, (4, 2)), zorder=4)
    # legend: the phase of every layer and where it lies (the names as everywhere: top layer = go sides)
    where = (("half at the opening", "half at the bottom") if fill.shape == HAIRPIN else ("left half", "right half"))
    for k, c in enumerate(by_layer[:1 if w.single_layer else 2]):
        if c is not None:
            layer = "" if w.single_layer else f"{'top' if k == 0 else 'bottom'} layer ({where[k]}): "
            ax.plot([], [], "s", color=phase_color(c.phase, c.sign), label=f"{layer}{PHASE_NAMES[c.phase]}"
                                                                           f"{'+' if c.sign > 0 else '−'}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, title="Slot 1",
              title_fontsize=8)  # beside the slot: it would cover conductors

    bx0, by0, bx1, by1 = slot.union(section.opening).bounds
    margin = 0.12 * max(bx1 - bx0, by1 - by0)
    ax.set_xlim(bx0 - margin, bx1 + margin)
    ax.set_ylim(by0 - margin, by1 + margin)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"Conductors in one slot – {'hairpins' if fill.shape == HAIRPIN else 'round wires'}, "
                 f"N_slot = {fill.turns}", fontsize=10)


# ---------------------------------------------------------------------- stator view
def plot_stator_winding(ax: Axes, w: WindingLayout, phases=(0, 1, 2)) -> None:
    """The stator (slots open towards the bore) with the coil sides (dot: current out of the plane, cross: into it) and
    the end winding of every coil on a track of its own over the yoke: up from the go side, along the circumference, down
    to the return side, an arrow in the direction of the current. The tracks of a phase lie side by side in one band,
    crossings are drawn with a gap in the lower track. Slots placed and numbered as in the cross-section (slot 1 next to
    the +x axis, counter-clockwise)."""
    import math

    from matplotlib.patches import PathPatch, Polygon
    from matplotlib.path import Path

    ax.clear()
    fg, dark, Q = _fg(), _dark(), w.slots
    pitch = 2 * math.pi / Q
    edge = "#93A1B5" if dark else "#4A5668"
    yoke, slot_face = ("#2A3750", ax.get_facecolor()) if dark else ("#EEF1F5", "#FFFFFF")
    lines = PHASE_LINE_COLORS if dark else PHASE_LINES
    r_bore, r_slot = 0.482, 0.669
    r_track0, r_out = 0.712, 1.0

    def at(r, a):
        return r * math.cos(a), r * math.sin(a)

    ang = lambda s: (s + 0.5) * pitch  # slot 1 just above the +x axis, numbered counter-clockwise
    ax.add_patch(Circle((0, 0), r_out, fc=yoke, ec=edge, lw=0.8, zorder=0))
    ax.add_patch(Circle((0, 0), r_bore, fc=ax.get_facecolor(), ec=edge, lw=0.8, zorder=1))
    half = min(0.34 * pitch, 0.16)

    def quad(a, r0, r1, h, **kw):
        ax.add_patch(Polygon([at(r0, a - h), at(r1, a - h), at(r1, a + h), at(r0, a + h)], **kw))

    def sides(s):
        """(layer, coil side, angle) of slot ``s``: single layer centred; double layer side by side (top layer CCW)."""
        if w.single_layer:
            return [("top", w.top[s], ang(s), 0.84 * half)]
        return [("top", w.top[s], ang(s) + 0.5 * half, 0.42 * half), ("bottom", w.bottom[s], ang(s) - 0.5 * half, 0.42 * half)]

    for s in range(Q):
        quad(ang(s), r_bore - 0.004, r_slot, half, closed=False, fc=slot_face, ec=edge, lw=0.7, zorder=2)
        for _layer, c, a, h in sides(s):
            if c is not None:
                quad(a, r_bore + 0.027, r_slot - 0.009, h, fc=phase_color(c.phase, c.sign), ec="none", zorder=3,
                     alpha=1.0 if c.phase in phases else 0.25)

    # the tracks: one band per phase; a coil takes the lowest track of its band that is free over its span
    coils = []
    for ph in range(3):
        spans = sorted((((e - s) % Q, s, e) for s, e, p in w.coils if p == ph), reverse=False)
        used: list[list[tuple[int, int]]] = []
        for span, s, e in sorted(spans, key=lambda x: x[1]):
            cells = {(s + k) % Q for k in range(span + 1)}
            k = next((k for k, taken in enumerate(used) if not cells & taken), None)
            if k is None:
                used.append(set())
                k = len(used) - 1
            used[k] |= cells
            coils.append((ph, k, s, e, span))
    n_tracks = [1 + max((k for ph, k, *_ in coils if ph == p), default=0) for p in range(3)]
    gap = (r_out - 0.03 - r_track0) / max(sum(n_tracks) + 2 * 0.9, 1)
    gap = min(gap, 0.026)
    base = [r_track0 + gap * (sum(n_tracks[:p]) + 0.9 * p) for p in range(3)]
    lw = min(2.0, max(0.7, gap * 85))
    angle = {s: {lay: a for lay, _c, a, _h in sides(s)} for s in range(Q)}
    drawn = []
    for ph, k, s, e, span in coils:
        if ph not in phases:
            continue
        a1 = angle[s]["top"]
        a2 = a1 + (angle[e]["top" if w.single_layer else "bottom"] - a1) % (2 * math.pi) if span else a1
        c = w.top[s]
        drawn.append((base[ph] + k * gap, ph, a1, a2, c.sign if c is not None else 1))
    r_dot = 0.59
    for r, ph, a1, a2, sign in sorted(drawn, key=lambda t: -t[0]):  # the outer tracks first
        c = min(0.018, 0.25 * r * (a2 - a1))
        d = c / r
        arc = [at(r, a) for a in np.linspace(a1 + d, a2 - d, max(8, int((a2 - a1) / 0.03)))]

        def track(r0):
            pts = [at(r0, a1), at(r - c, a1), at(r, a1), *arc, at(r, a2), at(r - c, a2), at(r0, a2)]
            codes = ([Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3] + [Path.LINETO] * (len(arc) - 1)
                     + [Path.CURVE3, Path.CURVE3, Path.LINETO])
            return Path(pts, codes)

        ax.add_patch(PathPatch(track(r_slot + 0.012), fc="none", ec=yoke, lw=2.2 * lw + 0.8, zorder=4))
        ax.add_patch(PathPatch(track(r_dot + 0.02), fc="none", ec=lines[ph], lw=lw, capstyle="round", zorder=4))
        m, t, q = (a1 + a2) / 2, (1 if sign > 0 else -1), min(0.02, 0.8 * gap + 0.004)
        ax.add_patch(Polygon([at(r, m + t * q / r), at(r + 0.8 * q, m - t * q / r), at(r - 0.8 * q, m - t * q / r)],
                             fc=lines[ph], ec="none", zorder=5))
    size = min(0.021, 0.36 * r_dot * pitch) if w.single_layer else min(0.016, 0.2 * r_dot * pitch)
    for s in range(Q):  # dot +, cross −
        for _layer, c, a, _h in sides(s):
            if c is None or c.phase not in phases:
                continue
            x, y = at(r_dot, a)
            color = lines[c.phase]
            ax.add_patch(Circle((x, y), size, fc="white", ec=color, lw=1.4 if size > 0.015 else 0.9, zorder=7))
            if c.sign > 0:
                ax.add_patch(Circle((x, y), 0.36 * size, fc=color, ec="none", zorder=8))
            else:
                k = 0.42 * size
                for dx in (1, -1):
                    ax.plot([x - k, x + k], [y - dx * k, y + dx * k], color=color, lw=1.2 if size > 0.015 else 0.8,
                            zorder=8, solid_capstyle="round")
        if s % (1 if Q <= 30 else 2 if Q <= 72 else 4) == 0:
            x, y = at(0.432, ang(s))
            ax.text(x, y, str(s + 1), ha="center", va="center", fontsize=8.5, color=fg, alpha=0.75)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"Stator with coils – Q = {Q}, 2p = {w.poles}, y = {w.coil_span}", fontsize=10)
    _stator_legend(ax, lines, phases)


class _CurrentHandler:
    """Legend symbol of a coil side: a circle with a dot (current out of the plane) or a cross (into it)."""

    def __init__(self, dot: bool, color: str):
        self.dot, self.color = dot, color

    def legend_artist(self, _legend, _handle, _fontsize, box):
        from matplotlib.lines import Line2D

        r = 0.62 * box.height
        c = (box.width / 2 - box.xdescent, box.height / 2 - box.ydescent)
        parts = [Circle(c, r, fc="none", ec=self.color, lw=1.1, transform=box.get_transform())]
        if self.dot:
            parts.append(Circle(c, 0.34 * r, fc=self.color, ec="none", transform=box.get_transform()))
        else:
            k = 0.42 * r
            parts += [Line2D([c[0] - k, c[0] + k], [c[1] - d * k, c[1] + d * k], color=self.color, lw=1.1,
                             transform=box.get_transform()) for d in (1, -1)]
        for p in parts:
            box.add_artist(p)
        return parts[0]


def _stator_legend(ax: Axes, lines, phases) -> None:
    import matplotlib
    from matplotlib.patches import Patch

    muted = matplotlib.rcParams["xtick.color"]
    handles = [Patch(fc=lines[p], ec="none") for p in phases]
    labels = [f"Phase {PHASE_NAMES[p]}" for p in phases]
    out, into = Patch(), Patch()
    ax.legend([*handles, out, into], [*labels, "Current out", "Current in"], loc="upper center",
              bbox_to_anchor=(0.5, 0.0), ncols=5, frameon=False, fontsize=9, handlelength=0.95, handleheight=0.95,
              handletextpad=0.55, columnspacing=1.35,
              handler_map={out: _CurrentHandler(True, muted), into: _CurrentHandler(False, muted)})
