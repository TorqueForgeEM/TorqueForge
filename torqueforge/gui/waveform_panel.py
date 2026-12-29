"""Current waveform of the single operating point in the Operating Point tab: a summary line under the excitation
form with a button that opens the editor – the table of a custom waveform (θ, i_A[, i_B, i_C]) or of the harmonics
(order, amplitude, phase), ready-made tables, CSV import / export, paste from a spreadsheet and a preview of the three
phase currents (see :mod:`torqueforge.waveform`)."""

from __future__ import annotations

import csv

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..text import title_case_figure
from ..waveform import PRESETS, CurrentWaveform, read_table
from . import theme
from .widgets import Combo

PHASE_COLORS = ("#DC2626", "#16A34A", "#2563EB")  # A, B, C


def stats_text(wave: CurrentWaveform, amplitude: float | None = None, unit: str = "A", star: bool = True) -> str:
    """Peak, rms, fundamental, THD and the symmetries of ``wave`` (× ``amplitude`` if given) as rich text."""
    problems = wave.problems()
    if problems:
        return " ".join(problems)
    st = wave.stats()
    k = 1.0 if amplitude is None else float(amplitude)
    u = "p.u." if amplitude is None else unit
    out = (f"Peak {st['peak'] * k:.4g} {u}, rms {st['rms'] * k:.4g} {u}, fundamental {st['fundamental'] * k:.4g} {u} "
           f"at {st['fundamental_angle']:.3g}°, THD {100 * st['thd']:.3g} %")
    if not wave.sixth_symmetric:
        out += ("<br>No 1/6-period symmetry: the rotation is solved over a full electrical period"
                + ("" if wave.half_wave_symmetric else " (no half-wave symmetry either)") + ".")
    if st["zero_sequence"] > 1e-6:
        out += (f"<br>The phase currents do not sum to zero (up to {st['zero_sequence'] * k:.3g} {u})"
                + (": a star connection without neutral cannot carry that zero sequence." if star else "."))
    if abs(st["dc"]) > 1e-6:
        out += f"<br>The waveform has a mean value (DC part {st['dc'] * k:.3g} {u})."
    return out


def draw_waveform(ax, wave: CurrentWaveform, amplitude: float | None = None, unit: str = "A") -> None:
    """The three phase currents over one electrical period."""
    ax.clear()
    phi = np.linspace(0.0, 360.0, 1441)
    k = 1.0 if amplitude is None else float(amplitude)
    if not wave.problems():
        vals = wave.values(phi) * k
        for i, name in enumerate("ABC"):
            ax.plot(phi, vals[:, i], color=PHASE_COLORS[i], lw=1.6 if i == 0 else 1.1, label=f"i_{name}")
        if wave.kind == "table" and wave.table:
            th = np.array([r[0] for r in wave.table]) % 360.0
            ax.plot(th, np.array([r[1] for r in wave.table]) * k, "o", ms=3.5, color=PHASE_COLORS[0])
        ax.plot(phi, wave.stats()["fundamental"] * k * np.cos(np.radians(phi - wave.stats()["fundamental_angle"])),
                ":", color="#6B7280", lw=1.0, label="Fundamental of i_A")
    ax.axhline(0.0, color="#9CA3AF", lw=0.6)
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 60))
    ax.set_xlabel("Phase angle φ [° el.]")
    ax.set_ylabel(f"Current [{'p.u.' if amplitude is None else unit}]")
    ax.grid(True, alpha=0.3)
    if ax.lines:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=8, ncol=4, frameon=False)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.18 * (hi - lo))  # (room for the legend above the curves)


class _Table(QTableWidget):
    """A number table with Ctrl+V paste (rows from a spreadsheet, tab or ; separated) and Delete."""

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste()
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for it in self.selectedItems():
                it.setText("")
            return
        super().keyPressEvent(event)

    def paste(self) -> None:
        text = QGuiApplication.clipboard().text()
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            sep = "\t" if "\t" in line else (";" if ";" in line else ",")
            cells = [c.strip().replace(",", ".") if sep != "," else c.strip() for c in line.split(sep)]
            rows.append(cells)
        if not rows:
            return
        r0 = max(self.currentRow(), 0)
        c0 = max(self.currentColumn(), 0)
        self.setRowCount(max(self.rowCount(), r0 + len(rows)))
        for i, cells in enumerate(rows):
            for j, c in enumerate(cells):
                if c0 + j < self.columnCount():
                    self.setItem(r0 + i, c0 + j, QTableWidgetItem(c))
        self.cellChanged.emit(r0, c0)


class WaveformEditor(QDialog):
    """Editor of the table of a custom waveform or of the harmonics, with a preview of the three phase currents."""

    def __init__(self, values: dict, data: dict, amplitude: float = 1.0, star: bool = True,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.kind = values.get("current_waveform", "table")
        self.values = dict(values)
        self.amplitude, self.star = float(amplitude), star
        harm = self.kind == "harmonics"
        self.setWindowTitle("Current Waveform – " + ("Harmonics" if harm else "Custom Table"))
        self.resize(1100, 640)
        v = QVBoxLayout(self)
        intro = QLabel(
            "Harmonics added to the fundamental cos φ of phase A: order n, amplitude a<sub>n</sub> [p.u. of Î] and "
            "phase φ<sub>n</sub> [°]: i<sub>A</sub> = Î·(cos φ + Σ a<sub>n</sub>·cos(nφ + φ<sub>n</sub>)). Phases B, C "
            "120° / 240° later. Multiples of 3 are zero sequence (no current in a star connection without neutral)."
            if harm else
            "Points (θ [° el.], i<sub>A</sub> [p.u. of Î]) over one electrical period, linear in between, repeated "
            "every 360°. θ = 0 is where a sinusoidal current would peak (the current angle γ shifts the table). "
            "Two points at the same θ make a step. Phases B and C follow 120° / 240° later – or give them columns of "
            "their own. Paste rows from a spreadsheet with Ctrl+V.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        body = QHBoxLayout()
        left = QVBoxLayout()
        bar = QHBoxLayout()
        self.own_phases = QCheckBox("Own Columns for B and C")
        self.own_phases.setToolTip("Give i<sub>B</sub> and i<sub>C</sub> their own columns instead of shifting "
                                   "i<sub>A</sub> by 120° and 240° (e.g. unbalanced currents).")
        if not harm:
            bar.addWidget(self.own_phases)
            self.preset = Combo()
            self.preset.addItem("Insert Template…", None)
            for name in PRESETS:
                self.preset.addItem(name, name)
            self.preset.addItem("Sinusoid (24 points)", "sine")
            self.preset.activated.connect(self._insert_preset)
            bar.addWidget(self.preset)
        bar.addStretch(1)
        left.addLayout(bar)
        self.table = _Table()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(22)
        left.addWidget(self.table, 1)
        rows = QHBoxLayout()
        for text, slot in (("Add Row", self._add_row), ("Remove Rows", self._remove_rows), ("Sort by θ", self._sort)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            rows.addWidget(b)
        if not harm:
            for text, slot in (("Import CSV…", self._import), ("Export CSV…", self._export)):
                b = QPushButton(text)
                b.clicked.connect(slot)
                rows.addWidget(b)
        left.addLayout(rows)
        self.table.setMinimumWidth(300)
        body.addLayout(left, 2)

        right = QVBoxLayout()
        self.figure = Figure(layout="constrained", figsize=(5, 3.5))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        right.addWidget(self.canvas, 1)
        self.stats = QLabel()
        self.stats.setWordWrap(True)
        self.stats.setObjectName("small")
        right.addWidget(self.stats)
        body.addLayout(right, 4)
        v.addLayout(body, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        v.addWidget(buttons)

        key = "harmonics" if harm else "table"
        rows0 = [list(r) for r in (data.get(key) or [])]
        if not rows0:
            rows0 = [[5, 0.1, 0.0], [7, 0.05, 0.0]] if harm else [list(r) for r in PRESETS["120° block"]]
        self.own_phases.setChecked(not harm and len(rows0[0]) == 4)
        self.own_phases.toggled.connect(self._columns_changed)
        self._fill(rows0)
        self.table.cellChanged.connect(lambda *_: self._refresh())
        self._refresh()

    # ------------------------------------------------------------------ table
    def _headers(self) -> list[str]:
        if self.kind == "harmonics":
            return ["Order n", "Amplitude a_n [p.u.]", "Phase φ_n [°]"]
        return ["θ [° el.]", "i_A [p.u.]"] + (["i_B [p.u.]", "i_C [p.u.]"] if self.own_phases.isChecked() else [])

    def _fill(self, rows: list[list[float]]) -> None:
        self.table.blockSignals(True)
        heads = self._headers()
        self.table.clear()
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j in range(len(heads)):
                self.table.setItem(i, j, QTableWidgetItem("" if j >= len(row) else f"{row[j]:g}"))
        self.table.blockSignals(False)

    def rows(self) -> list[list[float]]:
        """The complete rows of the table (empty rows left out); ValueError for a cell that is not a number."""
        out = []
        for i in range(self.table.rowCount()):
            cells = [self.table.item(i, j) for j in range(self.table.columnCount())]
            texts = [c.text().strip() if c is not None else "" for c in cells]
            if not any(texts):
                continue
            try:
                out.append([float(t.replace(",", ".")) for t in texts])
            except ValueError:
                raise ValueError(f"Row {i + 1}: every cell needs a number.") from None
        return out

    def _columns_changed(self, own: bool) -> None:
        try:
            rows = self.rows()
        except ValueError:
            rows = []
        if own:  # B and C start as the shifted A
            w = CurrentWaveform("table", table=tuple(tuple(r[:2]) for r in rows))
            rows = ([[r[0], r[1], *[float(x) for x in w.values(r[0])[1:]]] for r in rows]
                    if not w.problems() else [r[:2] + [0.0, 0.0] for r in rows])
        else:
            rows = [r[:2] for r in rows]
        self._fill(rows)
        self._refresh()

    def _insert_preset(self, _index: int) -> None:
        name = self.preset.currentData()
        self.preset.setCurrentIndex(0)
        if name is None:
            return
        if name == "sine":
            th = np.arange(24) * 15.0
            rows = [[t, round(float(np.cos(np.radians(t))), 6)] for t in th]
        else:
            rows = [list(r) for r in PRESETS[name]]
        self.own_phases.blockSignals(True)
        self.own_phases.setChecked(False)
        self.own_phases.blockSignals(False)
        self._fill(rows)
        self._refresh()

    def _add_row(self) -> None:
        r = self.table.currentRow() + 1 if self.table.currentRow() >= 0 else self.table.rowCount()
        self.table.insertRow(r)

    def _remove_rows(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
        self._refresh()

    def _sort(self) -> None:
        try:
            rows = self.rows()
        except ValueError as e:
            QMessageBox.warning(self, "Current Waveform", str(e))
            return
        self._fill(sorted(rows, key=lambda r: r[0]))  # (stable: the order of a step stays)
        self._refresh()

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Current Table", "", "CSV / text (*.csv *.txt);;All (*)")
        if not path:
            return
        try:
            rows = read_table(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Import Current Table", str(e))
            return
        self.own_phases.blockSignals(True)
        self.own_phases.setChecked(len(rows[0]) == 4)
        self.own_phases.blockSignals(False)
        self._fill(rows)
        self._refresh()

    def _export(self) -> None:
        try:
            rows = self.rows()
        except ValueError as e:
            QMessageBox.warning(self, "Export Current Table", str(e))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Current Table", "current_waveform.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["theta_el_deg", "i_A_pu"] + (["i_B_pu", "i_C_pu"] if len(rows[0]) == 4 else []))
            wr.writerows(rows)

    # ------------------------------------------------------------------ preview
    def waveform(self) -> CurrentWaveform:
        rows = tuple(tuple(r) for r in self.rows())
        if self.kind == "harmonics":
            return CurrentWaveform.from_values(self.values | {"waveform_harmonics": rows})
        return CurrentWaveform.from_values(self.values | {"current_waveform": "table", "waveform_table": rows})

    def _refresh(self) -> None:
        try:
            wave = self.waveform()
            problems = wave.problems()
        except ValueError as e:
            wave, problems = None, [str(e)]
        if wave is not None and not problems:
            draw_waveform(self.ax, wave, self.amplitude)
            self.stats.setText(stats_text(wave, self.amplitude, star=self.star))
        else:
            self.ax.clear()
            self.stats.setText(" ".join(problems))
        title_case_figure(self.figure)
        self.canvas.draw_idle()
        self.ok_button.setEnabled(not problems)

    def _accept(self) -> None:
        try:
            self.waveform().check()
        except ValueError as e:
            QMessageBox.warning(self, "Current Waveform", str(e))
            return
        self.accept()

    def data(self) -> dict:
        """``{"table": rows}`` or ``{"harmonics": rows}`` of the edited table."""
        return {"harmonics" if self.kind == "harmonics" else "table": self.rows()}


class WaveformBox(QWidget):
    """Under the excitation form: the summary of the current waveform and a button to edit / preview it."""

    edit_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        row = QHBoxLayout()
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setObjectName("small")
        row.addWidget(self.summary, 1)
        self.edit_button = QPushButton("Edit Table…")
        self.edit_button.clicked.connect(self.edit_requested)
        row.addWidget(self.edit_button, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(row)
        self.figure = Figure(layout="constrained", figsize=(4, 1.6))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setFixedHeight(150)
        v.addWidget(self.canvas)

    def show_waveform(self, wave: CurrentWaveform, amplitude: float, star: bool) -> None:
        """Summary and preview of ``wave`` (hidden for the sinusoid)."""
        self.setVisible(wave.kind != "sine")
        if wave.kind == "sine":
            return
        self.edit_button.setVisible(wave.kind in ("table", "harmonics"))
        self.edit_button.setText("Edit Harmonics…" if wave.kind == "harmonics" else "Edit Table…")
        self.summary.setText(f"<b>{wave.describe()}</b><br>{stats_text(wave, amplitude, star=star)}")
        theme.set_kind(self.summary, "warn" if wave.problems() else "")
        draw_waveform(self.ax, wave, amplitude)
        self.ax.set_xlabel("")
        if self.ax.get_legend() is not None:
            self.ax.get_legend().remove()
        title_case_figure(self.figure)
        self.canvas.draw_idle()
