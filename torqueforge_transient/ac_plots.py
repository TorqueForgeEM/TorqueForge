"""Graphs of the AC losses of the stator winding (resolved conductors, :mod:`.ac_multistatic`)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from .ac_losses import METHOD_NAMES

COLORS = {"rotation": "#B5651D", "open circuit": "#2A7CCC"}


def plot_ac_speed(fig: Figure, ops: dict, speed_rpm: float | None = None) -> None:
    """AC excess P_AC − P_DC of the active part over the speed (left) and k_AC = P / P_DC (right) of the AC results
    ``ops`` (name -> ``AcOperatingPoint``): A and B from their one field solution over the speed, B+ and C at their
    run speed only."""
    ax = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    for name, op in ops.items():
        if op is None:
            continue
        color = COLORS.get(name)
        label = f"{name} – {METHOD_NAMES.get(op.method, op.method).split(' (')[0]}"
        sp = np.asarray(op.curve_speed_rpm, float)
        ex = np.asarray(op.curve_excess, float)
        if len(sp) > 1:
            ax.plot(sp, ex, color=color, lw=1.8, label=label)
            if op.p_dc_active > 0:
                ax2.plot(sp, (op.p_dc_active + ex) / op.p_dc_active, color=color, lw=1.8, label=label)
        r = op.result
        ax.plot([op.speed_rpm], [r.p_active - r.p_dc_active], "o", color=color,
                label=None if len(sp) > 1 else label)
        if r.p_dc_active > 0:
            ax2.plot([op.speed_rpm], [r.k_ac], "o", color=color, label=None if len(sp) > 1 else label)
    for a in (ax, ax2):
        if speed_rpm:
            a.axvline(speed_rpm, color="gray", ls="--", lw=1)
        a.set_xlabel("Speed [rpm]")
        a.grid(True, alpha=0.3)
        a.set_xlim(left=0)
    ax.set_ylabel("AC excess P − P_DC of the active part [W]")
    ax.set_title("AC excess over the speed")
    ax2.set_ylabel("k_AC = P / P_DC (active part)")
    ax2.set_title("k_AC over the speed")
    ax.set_ylim(bottom=0)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(fontsize=8)


def plot_ac_positions(fig: Figure, ops: dict) -> None:
    """Conductor loss per radial position in the slot (0 next to the opening; whole machine) of the AC results
    ``ops``, with the DC share of the same currents where they carry current."""
    ax = fig.add_subplot()
    shown = [(name, op) for name, op in ops.items() if op is not None]
    width = 0.8 / max(1, len(shown))
    for k, (name, op) in enumerate(shown):
        pos = op.result.by_position()
        if not pos:
            continue
        x = np.array(sorted(pos)) + (k - (len(shown) - 1) / 2) * width
        ax.bar(x, [pos[i] for i in sorted(pos)], width=width * 0.95, color=COLORS.get(name),
               label=f"{name} ({op.speed_rpm:.0f} rpm)")
        if op.result.p_dc_active > 0:
            dc = op.result.p_dc_active / len(pos)  # the same currents uniform: equal per position (same areas)
            ax.hlines(dc, x.min() - width / 2, x.max() + width / 2, colors="k", linestyles=":", lw=1,
                      label="DC share per position" if k == 0 else None)
    ax.set_xlabel("Radial position in the slot (0 = next to the slot opening)")
    ax.set_ylabel("Conductor loss (whole machine) [W]")
    ax.set_title("AC losses per conductor position")
    ax.grid(True, axis="y", alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
