"""B–H view of the right panel: the B–H curves of the selected laminations or the demagnetisation lines of
the magnets. Hovering over an entry of a material list previews its curve; the curves in use are then
drawn slightly greyed."""

from __future__ import annotations

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QVBoxLayout, QWidget

from ..text import title_case_figure
from . import look, theme
from .widgets import LazyCanvas

COLORS = {"stator": "C0", "rotor": "C1", "magnet": "C3"}  # one colour per part (of the colours of the theme)
LINESTYLE = {"used": "-", "calibrated": "-", "reference": "--"}  # data-sheet reference dashed, model curve solid
HOVER = "Hover over an entry of a material list (Materials tab) to preview its curve."
KINDS = (("steel", "Laminations", f"B–H curves of the laminations. {HOVER}"),
         ("magnet", "Magnets", f"Demagnetisation curves of the magnets, down to the knee H_k(T) ●. {HOVER}"))


class BHPanel(QWidget):
    """``kind`` "steel": B over H (linear H axis, optionally logarithmic); "magnet": second-quadrant
    demagnetisation lines."""

    kind_changed = Signal(str)  # the user switched between laminations and magnets

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 20)
        self.figure = Figure(layout="constrained")
        self.canvas = LazyCanvas(self.figure)
        card = QFrame()
        card.setObjectName("plotCard")
        outer.addWidget(card)
        v = QVBoxLayout(card)
        v.setContentsMargins(16, 12, 16, 12)
        v.setSpacing(10)
        row = QHBoxLayout()
        self.kinds = look.Segments(KINDS)
        self.kinds.group.idToggled.connect(lambda _i, on: on and self.kind_changed.emit(self.kind))
        row.addWidget(self.kinds)
        row.addStretch(1)
        self.log_check = QCheckBox("Logarithmic H axis")
        self.log_check.setToolTip("B–H curves over log(H): shows the initial permeability and deep saturation")
        self.log_check.toggled.connect(lambda _on: self._draw())
        row.addWidget(self.log_check)
        v.addLayout(row)
        v.addWidget(self.canvas, 1)
        self._current: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {"steel": [], "magnet": []}
        self._preview: tuple[str, np.ndarray, np.ndarray] | None = None

    @property
    def kind(self) -> str:
        return KINDS[self.kinds.group.checkedId()][0]

    def set_kind(self, kind: str) -> None:
        if kind != self.kind:
            with QSignalBlocker(self.kinds.group):
                self.kinds.buttons[kind].setChecked(True)
            self._preview = None
            self._draw()

    def set_current(self, kind: str, curves: list[tuple]) -> None:
        """Curves in use: ``(label, H [A/m], B [T], role, group)`` – role "used", "reference" (data sheet, dashed)
        or "calibrated" (solid); group sets the colour (stator, rotor, magnet)."""
        self._current[kind] = curves
        if kind == self.kind:
            self._draw()

    def set_preview(self, label: str, h: np.ndarray, b: np.ndarray) -> None:
        self._preview = (label, h, b)
        self._draw()

    def clear_preview(self) -> None:
        if self._preview is not None:
            self._preview = None
            self._draw()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.kind_changed.emit(self.kind)  # the curves in use now (opened without the Materials step before)

    def redraw(self) -> None:
        self._draw()

    def _draw(self) -> None:
        fig = self.figure
        fig.clear()
        fig.set_facecolor(matplotlib.rcParams["figure.facecolor"])
        ax = fig.add_subplot()
        preview = self._preview is not None
        steel = self.kind == "steel"
        log = steel and self.log_check.isChecked()
        self.log_check.setVisible(steel)
        x = (lambda h: h) if log else (lambda h: h / 1e3)
        current = self._current[self.kind]
        for label, h, b, *style in current:
            if len(h) == 0:
                continue
            role, group = style or ("used", "stator")
            # in use: slightly greyed while another material is previewed
            ax.plot(x(h), b, color=COLORS.get(group, "C0"), ls=LINESTYLE[role],
                    lw=1.6 if role == "reference" else 2.2, alpha=0.45 if preview else 1.0,
                    zorder=3 if role == "reference" else 2,  # on top: it may coincide with another part's curve
                    label=label + (" (in use)" if preview and role != "reference" else ""))
            if not steel and "knee" in label:  # magnets: the line ends at the knee H_k(T)
                ax.plot(x(h[:1]), b[:1], "o", color=COLORS.get(group, "C0"), ms=6, zorder=4)
        if preview:
            label, h, b = self._preview
            if len(h):
                ax.plot(x(h), b, color=theme.BRAND_ORANGE, lw=2.6, label=f"{label} (preview)")
                if not steel and "knee" in label:
                    ax.plot(x(h[:1]), b[:1], "o", color=theme.BRAND_ORANGE, ms=6, zorder=4)
            else:
                ax.text(0.5, 0.5, f"No curve for {label}", transform=ax.transAxes, ha="center")
        curves = [c[:3] for c in [*current, *([self._preview] if preview else [])] if len(c[1])]
        if steel and log:
            ax.set_xscale("log")
            hs = [h[h > 0] for _, h, _ in curves]
            if hs:
                ax.set_xlim(10.0, max(float(np.max(h)) for h in hs))
            ax.set_xlabel("Field Strength H [A/m]")
            ax.set_ylabel("Flux Density B [T]")
            ax.set_title("B–H Curves of the Laminations (Material Database)", fontsize=10)
        elif steel:  # linear: up to well into saturation (1.5 × the field strength at 2 T), not to the last point
            ends = []
            for _, h, b in curves:
                over = np.flatnonzero(b >= 2.0)
                ends.append(1.5 * h[over[0]] if len(over) else float(np.max(h)))
            if ends:
                ax.set_xlim(0.0, max(ends) / 1e3)
            ax.set_ylim(bottom=0.0)
            ax.set_xlabel("Field Strength H [kA/m]")
            ax.set_ylabel("Flux Density B [T]")
            ax.set_title("B–H Curves of the Laminations (Material Database)", fontsize=10)
        else:
            ax.axhline(0, color=matplotlib.rcParams["text.color"], lw=0.6)
            ax.axvline(0, color=matplotlib.rcParams["text.color"], lw=0.6)
            ax.set_xlabel("Field Strength H [kA/m]")
            ax.set_ylabel("Flux Density B [T]")
            ax.set_title("Demagnetisation curves of the magnets (B = μ0·μr·(H + H_c), down to the knee H_k(T) ●)",
                         fontsize=10)
        ax.grid(which="both")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9, loc="lower right" if steel else "upper left")
        title_case_figure(self.figure)
        ax.title.set_visible(False)  # (what is shown: the switch above)
        ax.title.set_in_layout(False)
        self.canvas.draw_idle()
