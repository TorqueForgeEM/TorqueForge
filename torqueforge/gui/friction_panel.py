"""Mechanical losses in the Loss Models tab: the editor of the loss curve (speed [rpm], loss [W]) with a preview of the
curve and of the estimate from the geometry (see :mod:`torqueforge.femm.friction`)."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..femm.friction import FrictionModel
from ..text import title_case_figure
from .waveform_panel import _Table
from .widgets import LazyCanvas

CURVE_COLOR, ESTIMATE_COLOR = "C0", "#93A1B5"


def friction_text(model: FrictionModel, n_max: float) -> str:
    """One line on the mechanical losses of ``model`` up to ``n_max`` (the info under the inputs)."""
    if model.method == "off":
        return "Not included: no mechanical losses in the totals."
    if not model.active:
        return ("No loss curve yet – edit it." if model.method == "table"
                else "The geometry gives no estimate.")
    speeds = [n for n in (0.25 * n_max, 0.5 * n_max, n_max) if n > 0]
    at = ", ".join(f"{float(model.power(n)):.0f} W at {n:.0f} rpm" for n in speeds)
    if model.method == "table":
        return f"Loss curve, {len(model.table)} points: {at}."
    g = model.geometry
    parts = model.parts(n_max)
    split = " + ".join(f"{k.lower()} {float(v):.0f} W" for k, v in parts.items())
    return (f"Bearings d = {model.bearing_d:g} mm (shaft Ø {g.shaft_diameter:.0f} mm{', set' if model.bore > 0 else ''}),"
            f" d<sub>m</sub> = {model.bearing_dm:g} mm. {at}<br>At {n_max:.0f} rpm: {split}.")


class FrictionCurveEditor(QDialog):
    """The loss curve: a table of speed and loss, filled from the estimate on request, with a preview."""

    def __init__(self, rows: list[list[float]], estimate: FrictionModel | None, n_max: float,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.estimate, self.n_max = estimate, float(n_max)
        self.setWindowTitle("Mechanical Losses – Loss Curve")
        self.resize(900, 520)
        v = QVBoxLayout(self)
        intro = QLabel("Points (speed n [rpm], mechanical loss P [W]), e.g. from a run-down test: linear in between, "
                       "P = 0 at standstill unless given, above the last point a power law through the last two "
                       "(exponent 1 … 3). Paste rows from a spreadsheet with Ctrl+V.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        body = QHBoxLayout()
        left = QVBoxLayout()
        self.table = _Table()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["n [rpm]", "P [W]"])
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setMinimumWidth(240)
        left.addWidget(self.table, 1)
        bar = QHBoxLayout()
        for text, slot in (("Add Row", self._add_row), ("Remove Rows", self._remove_rows)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bar.addWidget(b)
        self.fill_button = QPushButton("Fill from Estimate")
        self.fill_button.setToolTip("Replace the table by the estimate from the geometry (bearings + windage) at 11 "
                                    "speeds up to the maximum speed.")
        self.fill_button.clicked.connect(self._fill_estimate)
        self.fill_button.setEnabled(estimate is not None and estimate.active)
        bar.addWidget(self.fill_button)
        left.addLayout(bar)
        body.addLayout(left, 2)
        right = QVBoxLayout()
        self.figure = Figure(layout="constrained", figsize=(5, 3.5))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        right.addWidget(self.canvas, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("small")
        right.addWidget(self.status)
        body.addLayout(right, 3)
        v.addLayout(body, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        v.addWidget(buttons)
        if not rows and estimate is not None and estimate.active:
            rows = estimate.curve(self.n_max, 11)
        self._fill(rows)
        self.table.cellChanged.connect(lambda *_: self._refresh())
        self._refresh()

    def _fill(self, rows) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j in range(2):
                self.table.setItem(i, j, QTableWidgetItem(f"{float(row[j]):g}" if j < len(row) else ""))
        self.table.blockSignals(False)

    def rows(self) -> list[list[float]]:
        """The complete rows, sorted by speed (empty rows left out); ValueError for a cell that is not a number."""
        out = []
        for i in range(self.table.rowCount()):
            texts = [(self.table.item(i, j).text().strip() if self.table.item(i, j) is not None else "")
                     for j in range(2)]
            if not any(texts):
                continue
            try:
                n, p = (float(t.replace(",", ".")) for t in texts)
            except ValueError:
                raise ValueError(f"Row {i + 1}: speed and loss need a number each.") from None
            if n < 0 or p < 0:
                raise ValueError(f"Row {i + 1}: speed and loss must not be negative.")
            out.append([n, p])
        return sorted(out, key=lambda r: r[0])

    def _add_row(self) -> None:
        r = self.table.currentRow() + 1 if self.table.currentRow() >= 0 else self.table.rowCount()
        self.table.insertRow(r)

    def _remove_rows(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._refresh()

    def _fill_estimate(self) -> None:
        if self.estimate is not None:
            self._fill(self.estimate.curve(self.n_max, 11))
            self._refresh()

    def _refresh(self) -> None:
        self.ax.clear()
        try:
            rows = self.rows()
            problem = "" if rows else "The table is empty: no mechanical losses."
        except ValueError as e:
            rows, problem = [], str(e)
        top = max([self.n_max, *(r[0] for r in rows)])
        n = np.linspace(0.0, 1.05 * top, 200)
        if self.estimate is not None and self.estimate.active:
            self.ax.plot(n, self.estimate.power(n), "--", color=ESTIMATE_COLOR, label="Estimate (geometry)")
        if rows:
            curve = FrictionModel("table", table=tuple(tuple(r) for r in rows))
            self.ax.plot(n, curve.power(n), color=CURVE_COLOR, label="Loss curve")
            self.ax.plot([r[0] for r in rows], [r[1] for r in rows], "o", color=CURVE_COLOR)
        self.ax.axvline(self.n_max, color="#6B7280", lw=0.8, ls=":")
        self.ax.set_xlabel("Speed n [rpm]")
        self.ax.set_ylabel("Mechanical loss P [W]")
        self.ax.grid(alpha=0.3)
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8)
        title_case_figure(self.figure)
        self.canvas.draw_idle()
        self.status.setText((problem) if problem else
                            f"{len(rows)} points; dotted line: maximum speed of the analyses ({self.n_max:.0f} rpm).")
        self.ok_button.setEnabled(not problem or problem.startswith("The table is empty"))

    def _accept(self) -> None:
        try:
            self.rows()
        except ValueError as e:
            QMessageBox.warning(self, "Loss Curve", str(e))
            return
        self.accept()


# the parts of the estimate: pink shades as in the loss breakdowns (femm.plots)
PART_COLORS = {"Bearings": "#3E69AB", "Windage (air gap)": "#7196CF", "Windage (end faces)": "#BFD1EB",
               "Friction and windage": CURVE_COLOR}


class _TipLabel(QLabel):
    """What a view shows, in words: the tooltip of the plot; an error is shown above it (:meth:`show_error`)."""

    def __init__(self, target: QWidget):
        super().__init__()
        self._target = target
        self.hide()

    def setText(self, text: str) -> None:
        super().setText(text)
        self._target.setToolTip(f"<p>{text}</p>" if text else "")
        self.hide()

    def show_error(self, text: str) -> None:
        self.setText(text)
        self.setVisible(bool(text))


class FrictionView(QWidget):
    """Right panel "Mechanical Losses": the loss P(n) over the speed – the estimate by its parts (stacked) or the loss
    curve with the estimate for comparison – and the drag torque P/Ω, with the speed of the operating point and the
    maximum speed marked."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from .plot_toolbar import PlotCard

        v = QVBoxLayout(self)
        v.setContentsMargins(20, 16, 20, 20)
        self.figure = Figure(layout="constrained")
        self.canvas = LazyCanvas(self.figure)
        self.info = _TipLabel(self.canvas)
        self.info.setWordWrap(True)
        self.info.setObjectName("hint")
        v.addWidget(self.info)
        self.card = PlotCard(self.canvas)
        v.addWidget(self.card, 1)
        self._data: tuple | None = None

    def set_data(self, model: FrictionModel, estimate: FrictionModel | None, n_max: float, n_op: float) -> None:
        """``model``: the mechanical losses in use (off: the estimate is shown as a preview), ``estimate``: the
        estimate from the geometry, ``n_max``: maximum speed of the analyses, ``n_op``: speed of the operating point."""
        self._data = (model, estimate, float(n_max), float(n_op))
        self._draw()

    def redraw(self) -> None:
        self._draw()

    def _draw(self) -> None:
        import matplotlib

        fig = self.figure
        fig.clear()
        fig.set_facecolor(matplotlib.rcParams["figure.facecolor"])
        if self._data is None:
            self.canvas.draw_idle()
            return
        model, estimate, n_max, n_op = self._data
        off = model.method == "off" or not model.active
        shown = model if not off else estimate
        ax, ax_t = fig.subplots(2, 1, sharex=True, height_ratios=(2.2, 1))
        top = max(n_max, *(r[0] for r in model.table)) if model.method == "table" and model.table else n_max
        n = np.linspace(0.0, 1.05 * max(top, 1.0), 300)
        w = n * np.pi / 30.0
        if shown is None or not shown.active:
            ax.text(0.5, 0.5, "No mechanical losses to show", transform=ax.transAxes, ha="center", va="center")
            total = np.zeros_like(n)
        elif shown.method == "estimate":
            parts = {k: np.asarray(p, float) for k, p in shown.parts(n).items() if np.any(np.asarray(p) > 0)}
            ax.stackplot(n, *parts.values(), labels=list(parts), colors=[PART_COLORS[k] for k in parts],
                         alpha=0.45 if off else 1.0, lw=0)
            total = np.asarray(shown.power(n), float)
            ax.plot(n, total, color=matplotlib.rcParams["text.color"], lw=1.2, ls="--" if off else "-",
                    label="Total (estimate, not included)" if off else "Total")
        else:
            total = np.asarray(shown.power(n), float)
            if estimate is not None and estimate.active:
                ax.plot(n, estimate.power(n), "--", color=ESTIMATE_COLOR, label="Estimate (geometry)")
            ax.plot(n, total, color=CURVE_COLOR, lw=2.0, label="Loss curve")
            ax.plot([r[0] for r in shown.table], [r[1] for r in shown.table], "o", color=CURVE_COLOR)
        with np.errstate(divide="ignore", invalid="ignore"):
            torque = np.where(w > 0, total / w, np.nan)
        ax_t.plot(n, torque, color=CURVE_COLOR if not off else ESTIMATE_COLOR, lw=1.6)
        for a in (ax, ax_t):
            a.axvline(n_max, color="#6B7280", lw=0.8, ls=":")
            if 0 < n_op <= 1.05 * top:
                a.axvline(n_op, color="C0", lw=0.9, ls="--")
            a.grid(True)
        if 0 < n_op and shown is not None and shown.active:
            p_op = float(shown.power(n_op))
            ax.plot([n_op], [p_op], "o", color="C0", zorder=5, label=f"Operating point {n_op:.0f} rpm: {p_op:.0f} W")
        ax.set_ylabel("Mechanical Loss P [W]")
        ax.set_ylim(bottom=0.0)
        ax_t.set_ylabel("Drag Torque P/Ω [Nm]")
        ax_t.set_ylim(bottom=0.0)
        ax_t.set_xlabel("Speed n [rpm]")
        ax.set_xlim(0.0, n[-1])
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9, loc="upper left")
        title = {"estimate": "Mechanical Losses – Estimate from the Geometry", "table": "Mechanical Losses – Loss Curve"}
        ax.set_title("Mechanical Losses Off – Preview of the Estimate" if off else title.get(model.method, ""),
                     fontsize=10)
        title_case_figure(fig)
        self.canvas.draw_idle()
        if off:
            txt = ("Mechanical losses are off (Loss Models tab): not in the totals. The estimate from the geometry is "
                   "shown as a preview.")
        else:
            txt = f"In the totals: {model.describe()}."
        if shown is not None and shown.method == "estimate" and shown.active:
            txt += (f" Bearings d = {shown.bearing_d:g} mm, d_m = {shown.bearing_dm:g} mm. At {n_max:.0f} rpm "
                    f"(dotted): {float(shown.power(n_max)):.0f} W.")
        elif not off:
            txt += f" At {n_max:.0f} rpm (dotted): {float(model.power(n_max)):.0f} W."
        self.info.setText(txt + " Dashed blue: speed of the operating point.")
