"""Results view of the 3D machine classes (axial and transverse flux), laid out as the radial-flux Results tab:
status, Stop, the export buttons and the sub-tabs **Table** (one section at a time, chosen in a dropdown with the
symbol of its analysis, notes below the table), **Graphs** (a list of graphs, one drawn at a time) and **Field** (the
2.5D slices and the 3D model of the AFM, the 3D field of the TFM).

The content comes from the workspace as a context dict (:meth:`Flux3dResultsView.show_content`):

* ``rows`` – the table (:mod:`torqueforge3d.report3d`);
* ``graphs`` – ``[(name, draw(fig))]`` (:func:`graphs`);
* ``fields`` – study → {solver: result} for the field views, ``order`` – the studies.
"""

from __future__ import annotations

import html
import math
import re
from functools import cache

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, QSize, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui import look, theme
from torqueforge.gui.analysis_style import STYLE as ANALYSIS_STYLE
from torqueforge.gui.analysis_style import analysis_of, badge_icon
from torqueforge.gui.results_look import (
    GraphList,
    PlotArea,
    ResultTable,
    ResultTabs,
    StatusLine,
    export_menu,
    notes_label,
    tab_card,
    table_page,
    top_row,
)
from torqueforge.gui.results_panel import DEMAG_TAB, GRAPH_TABS, TAB_BADGE, fit_popup, graph_tab_of
from torqueforge.gui.widgets import Combo, FlowLayout, LazyCanvas
from torqueforge.text import title_case, title_case_figure
from torqueforge.winding import PHASE_NAMES

from .report3d import HEADING, MACHINE_SECTION, NOTE_NAMES

ALL_SECTIONS = "All Sections"
PHASE_COLORS = ("#F97316", "#D946EF", "#06B6D4")  # as the radial-flux plots (torqueforge.femm.plots)
SOLVER_LABEL = {"slices": "2.5D (FEMM)", "fem3d": "3D (NGSolve)", "hybrid": "Hybrid (2.5D + 3D)"}
SOLVER_STYLE = {"slices": "-", "fem3d": "--", "hybrid": "-."}


def _ls(solver: str, rs: dict) -> str:
    """Line style of a solver: dashed / dash-dotted only to tell several solvers apart, solid for a single one."""
    return SOLVER_STYLE.get(solver, "-") if len(rs) > 1 else "-"


STUDY_STYLE = {"static": "static", "rotation": "rotation", "no_load": "open_circuit"}
# the analyses of the Field tab, named as the radial-flux field views (the results tab first)
STUDY_NAMES = {"static": "Single OP – Single Position", "rotation": "Single OP – Rotation",
               "no_load": "Single OP – Open Circuit"}
DEMAG_PREFIX = "demag:"  # the data of the entry of a demagnetisation case: "demag:<case name>"
FIELD_MODELS = (
    ("2.5D slices", ("Flux density and flux lines of the FEMM slices: any radius (interpolated between the solved "
                     "slices) and rotor position")),
    ("3D model", ("Flux density of the 3D model on cuts in the three directions (axial, circumferential, radial) with "
                  "the in-plane field as arrows")),
)


def _canvas(parent: QWidget) -> tuple[Figure, LazyCanvas, PlotArea]:
    fig = Figure(layout="constrained")
    canvas = LazyCanvas(fig)
    return fig, canvas, PlotArea(canvas, parent)


class Flux3dResultsView(QWidget):
    """Status, Stop, export; Table | Single OP | Field | Flux Maps | Torque–Speed | Demagnetisation (its graphs) –
    the tabs of the radial-flux results; one graph page (list and figure) moves into the graph tab shown and lists
    that tab's graphs (:func:`torqueforge.gui.results_panel.graph_tab_of`)."""

    shown_changed = Signal()  # the analysis of the field views changed
    stop_requested = Signal()
    run_requested = Signal()  # Run: the ticked analyses
    status_changed = Signal(str, str)  # every message of the status line and its kind (the log of the Analyses tab)
    # the demagnetisation check: an entry of the Field tab per load case ("Demagnetisation – <case>"), the magnets of
    # the 3D model coloured by it (:meth:`AfmField3dView.set_demag` – the AFM and the TFM)
    is_afm = True  # (the inputs of the table export)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 12, 20, 20)
        v.setSpacing(10)
        self.status = StatusLine("No results yet – tick the analyses in the Analyses step and run them.")
        theme.set_kind(self.status, "idle")
        from torqueforge.gui.widgets import LabelSpinner

        self.status_spinner = LabelSpinner(self.status)  # (turns while a run reports its progress)
        self.run_button = QPushButton("Run")
        self.run_button.setToolTip("Run the ticked analyses")
        self.run_button.setObjectName("run")
        self.run_button.clicked.connect(self.run_requested)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("top")
        self.stop_button.setToolTip("2.5D: stops after the FEMM problems that are running; 3D: ends the 3D process "
                                    "(the running solve is lost)")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_requested)
        self.csv_btn = QPushButton("Export Table…", self)
        self.csv_btn.setToolTip("Save the results table (all sections, every value as a number with its unit) and the "
                                "inputs as a CSV file (',' and '.', for MATLAB, Python, …) or as an Excel workbook "
                                "(.xlsx: numbers stay numbers in every language setting of Excel)")
        self.csv_btn.clicked.connect(self._export_csv)
        self.fig_btn = QPushButton("Export Figure…", self)
        self.fig_btn.setToolTip("Save the graph shown now (PNG, SVG or PDF)")
        self.fig_btn.clicked.connect(self._export_figure)
        self.all_btn = QPushButton("Export All Graphs…", self)
        self.all_btn.setToolTip("Save every graph of the list as PNG files into a folder")
        self.all_btn.clicked.connect(self._export_all)
        self.export_menu_btn = export_menu([(self.csv_btn, "Table (CSV, Excel)…"), (self.fig_btn, "Figure Shown…"),
                                            (self.all_btn, "All Plots…")])
        top_row(self.run_button, self.stop_button, self.status, self.export_menu_btn, v)
        # Data Table and Fields, then – after a line – the tabs per study (as the radial-flux results)
        self.tabs = ResultTabs()
        self.tabs.setObjectName("resultViews")
        self.tabs.add(self._build_table(), "Data Table", "table")
        self._graph_page = self._build_graphs()
        self._graph_holders: dict[str, QWidget] = {}
        self._graph_tabs: dict[str, int] = {}

        def holder(cat: str | None = None) -> QWidget:
            w = QWidget()
            QVBoxLayout(w).setContentsMargins(0, 0, 0, 0)
            if cat is not None:
                self._graph_holders[cat] = w
            return w

        def graph_tab(cat: str) -> None:
            i = self.tabs.add(holder(cat), GRAPH_TABS[cat], TAB_BADGE.get(cat, cat))
            self._graph_tabs[cat] = i

        self._field_index = self.tabs.add(self._build_field(), "Fields", "fields")
        self.tabs.setTabToolTip(self._field_index, "Flux density of the 2.5D slices (any radius and rotor position) "
                                                   "and of the 3D model (cuts in three directions)")
        graph_tab("single")
        graph_tab("fluxmap")
        graph_tab("torque_speed")
        for cat in ("fluxmap", "torque_speed"):
            self.tabs.setTabVisible(self._graph_tabs[cat], False)
        # the demagnetisation: its graphs in a tab of their own; the magnets of the 3D model coloured by a load case are
        # field views (Fields › Demagnetisation – <case>)
        self._demag_tab = self.tabs.add(holder("demag"), DEMAG_TAB, "demag")
        self.tabs.setTabVisible(self._demag_tab, False)
        graph_tab("mechanics")  # (centrifugal stresses: last, as in the radial-flux results)
        self.tabs.setTabVisible(self._graph_tabs["mechanics"], False)
        v.addWidget(tab_card(self.tabs), 1)
        self._rows: list = []
        self._graphs: list = []
        self._shown: list[int] = []  # indices into _graphs of the rows of the graph list (the graphs of the tab)
        self._graph_cat = "single"
        self._graph_choice: dict[str, str] = {}  # the graph last shown per tab
        self._graph_holders["single"].layout().addWidget(self._graph_page)
        self.tabs.currentChanged.connect(lambda _i: self._on_tab_changed())
        self._enable_exports()

    # ------------------------------------------------------------------ layout
    def _build_table(self) -> QWidget:
        self.section_combo = Combo()
        self.section_combo.setIconSize(QSize(20, 20))
        self.section_combo.setToolTip("Section of the results table: the model, the machine constants and one section "
                                      "per analysis (All Sections: everything in one list)")
        self.section_combo.currentIndexChanged.connect(lambda _i: self._show_section())
        self._section_choice = title_case(MACHINE_SECTION)  # (the default section, also without results)
        self.table, self.table_notes = ResultTable(), notes_label()
        return table_page(self.section_combo, self.table, self.table_notes)

    def _build_graphs(self) -> QWidget:
        page = QWidget()
        split = QHBoxLayout(page)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)
        self.graph_list = GraphList()
        self.graph_list.currentRowChanged.connect(self._draw_graph)
        split.addWidget(self.graph_list)
        self.figure, self.canvas, w = _canvas(self)
        split.addWidget(w, 1)
        self.limit_check = QCheckBox("Electrical limit")  # torque–speed: limit of voltage and current
        self.limit_check.setToolTip("Dashed: the limit set by voltage and current alone: the torque at Î up to the corner "
                                    "speed, then the apparent power 3/2·Û·Î of the phase windings as mechanical power "
                                    "(cos φ = 1, no losses).")
        self.limit_check.toggled.connect(lambda _on: self._draw_graph(self.graph_list.currentRow()))
        self.limit_check.setVisible(False)
        w.options.addWidget(self.limit_check)
        # "Fields": to the field of the analysis the graph comes from (where it has one), as radial flux
        self.show_field_btn = QPushButton("Fields")
        self.show_field_btn.clicked.connect(self._show_field_of_graph)
        self._field_target = None
        self.show_field_btn.setVisible(False)
        w.add_right(self.show_field_btn)
        return page

    def _make_field3d_view(self) -> QWidget:
        from torqueforge3d.afm.field3d_view import AfmField3dView

        return AfmField3dView()

    def _build_field(self) -> QWidget:
        from torqueforge3d.afm.field_view import AfmFieldView

        field_tab = QWidget()
        fv = QVBoxLayout(field_tab)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(0)
        choices = QWidget()  # (wrap on a narrow window)
        row = FlowLayout(choices, spacing=10)
        row.setContentsMargins(14, 10, 14, 0)
        fv.addWidget(choices)
        self.field_choice = look.Segments([(str(i), text, tip) for i, (text, tip) in enumerate(FIELD_MODELS)])
        self.field_group = self.field_choice.group
        self.field_choice.setVisible(self.is_afm)  # (the TFM has the 3D model only)
        row.addWidget(self.field_choice)
        self.study_combo = Combo()
        self.study_combo.setIconSize(QSize(20, 20))
        self.study_combo.setFixedWidth(226)
        self.study_combo.setToolTip("The analysis whose field is shown")
        self.study_combo.currentIndexChanged.connect(lambda _i: self.shown_changed.emit())
        row.addWidget(self.study_combo)
        self.field_stack = QStackedWidget()
        self.field_view = AfmFieldView()
        self.field3d_view = self._make_field3d_view()
        views = (self.field_view, self.field3d_view)
        for w in views:
            self.field_stack.addWidget(w)
            row.addWidget(w.quantity)
        row.addStretch(1)
        for w in views:
            row.addWidget(w.view_button)
        fv.addWidget(self.field_stack, 1)

        def show(i: int) -> None:
            self.field_stack.setCurrentWidget(views[i])
            for k, w in enumerate(views):
                w.quantity.setVisible(k == i)
                w.view_button.setVisible(k == i)

        self.field_group.idToggled.connect(lambda i, on: on and show(i))
        show(0)
        if not self.is_afm:
            self.field_group.button(1).setChecked(True)
        return field_tab

    # ------------------------------------------------------------------ state
    def set_status(self, text: str, kind: str = "info") -> None:
        # (busy: the turning arc in front instead of the hourglass of the message – the log keeps the message)
        from torqueforge.gui.results_panel import short_status

        self.status.setText(short_status(text) if kind == "busy" else text)  # (the details: in the log)
        self.status.show_kind(kind)
        self.status_spinner.set_busy(kind == "busy")
        self.status_changed.emit(text, kind)

    def shown_study(self) -> str | None:
        return self.study_combo.currentData()

    def table_text(self) -> str:
        """Every row of the table as text (section, quantity, value, unit – one line each)."""
        return "\n".join(" | ".join(r) for r in self._rows)

    def graph_names(self) -> list[str]:
        return [name for name, _ in self._graphs]

    def _enable_exports(self) -> None:
        self.csv_btn.setEnabled(bool(self._rows))
        self.fig_btn.setEnabled(bool(self._graphs))
        self.all_btn.setEnabled(bool(self._graphs))

    def show_content(self, rows: list, graphs: list, fields: dict, order: list) -> None:
        """Fill the table, the graph list and the field views (see the module docstring)."""
        self._fill_table(rows)
        self._fill_graphs(graphs)
        self._order = list(order)
        self._fill_studies()
        self._fields = fields
        self.show_field()
        self._enable_exports()

    def _fill_studies(self) -> None:
        """The analyses of the Field tab: the single operating point, then a demagnetisation entry per load case of
        the check (the choice kept where it is still there)."""
        current = self.study_combo.currentData()
        demag = getattr(self, "_demag_data", None)
        cases = list(demag[1].cases) if demag is not None else []
        with QSignalBlocker(self.study_combo):
            self.study_combo.clear()
            for s in getattr(self, "_order", []):
                key = STUDY_STYLE[s]
                self.study_combo.addItem(badge_icon(key, 20), STUDY_NAMES.get(s, ANALYSIS_STYLE[key][2]), s)
            for c in cases:
                self.study_combo.addItem(badge_icon("demag", 20), f"Demagnetisation – {c.label}",
                                         DEMAG_PREFIX + c.name)
            i = self.study_combo.findData(current)
            self.study_combo.setCurrentIndex(max(i, 0))
        fit_popup(self.study_combo)  # (the entries in full)

    def show_demag(self, res, ev, copies: int = 1, step_deg: float = 0.0, whole_label: str = "",
                   params: dict | None = None) -> None:
        """The demagnetisation check: an entry *Demagnetisation – <case>* of the Field tab per load case while there is
        one – the magnets of the 3D model coloured by it (the inputs ``params`` it was solved with). ``copies``,
        ``step_deg``, ``whole_label``: kept for the callers (the 3D view repeats the model itself)."""
        self._inputs = dict(params) if params else {}  # (the inputs of the results: the table export)
        on = res is not None and ev is not None and bool(ev.cases) and bool(params)
        self._demag_data = (res, ev, params) if on else None
        self._fill_studies()
        self.show_field()
        self._update_demag_tab()

    def _update_demag_tab(self) -> None:
        """The Demagnetisation tab while it has graphs."""
        on = any(graph_tab_of(n) == "demag" for n, _ in self._graphs)
        if not on and self.tabs.currentIndex() == self._demag_tab:
            self.tabs.setCurrentIndex(0)
        self.tabs.setTabVisible(self._demag_tab, on)

    def show_field(self) -> None:
        """The field views of the analysis chosen in the Field tab."""
        study = self.study_combo.currentData()
        if isinstance(study, str) and study.startswith(DEMAG_PREFIX):  # the magnets of the 3D model coloured by a case
            res, ev, params = getattr(self, "_demag_data", None) or (None, None, None)
            self.field3d_view.set_demag(res, ev, params, case=study[len(DEMAG_PREFIX):])
            self.field_group.button(0).setEnabled(False)
            self.field_group.button(1).setEnabled(True)
            self.field_group.button(1).setChecked(True)
            self.field_stack.setCurrentWidget(self.field3d_view)
            return
        if getattr(self.field3d_view, "_demag", None) is not None:  # (back from the check)
            self.field3d_view.set_result(None)
        shown = dict(getattr(self, "_fields", {}).get(study, {}))
        slices = shown.get("slices")
        if slices is not self.field_view.result or slices is None:
            msg = ""
            if slices is None and "fem3d" in shown:
                msg = "This analysis ran with the 3D model only – see “3D model” above."
            self.field_view.set_result(slices, msg)
        fem3d = shown.get("fem3d") or shown.get("hybrid")
        if fem3d is not self.field3d_view.result or fem3d is None:
            msg = ""
            if fem3d is None and "slices" in shown:
                msg = "This analysis ran with the 2.5D model only – run it with the 3D model (or both) for the 3D field."
            self.field3d_view.set_result(fem3d, msg)
        has2, has3 = self.field_view.result is not None, self.field3d_view.result is not None
        self.field_group.button(0).setEnabled(has2 or not has3)
        self.field_group.button(1).setEnabled(has3 or not has2)
        if has3 != has2:
            self.field_group.button(1 if has3 else 0).setChecked(True)

    # ------------------------------------------------------------------ table
    def _fill_table(self, rows: list) -> None:
        self._rows = [(title_case(sec), name if name in NOTE_NAMES else title_case(name), value, unit)
                      for sec, name, value, unit in rows]
        sections = list(dict.fromkeys(sec for sec, *_ in self._rows))
        combo = self.section_combo
        combo.blockSignals(True)
        combo.clear()
        for sec in sections:
            combo.addItem(badge_icon(analysis_of(sec), 20), sec)
        if len(sections) > 1:
            combo.addItem(ALL_SECTIONS)
        k = combo.findText(self._section_choice)
        if k < 0:
            key = analysis_of(self._section_choice)
            k = next((i for i, sec in enumerate(sections) if key is not None and analysis_of(sec) == key), 0)
        combo.setCurrentIndex(k)
        combo.blockSignals(False)
        self._show_section(remember=False)

    def _show_section(self, remember: bool = True) -> None:
        chosen = self.section_combo.currentText()
        if remember and chosen:
            self._section_choice = chosen
        every = chosen == ALL_SECTIONS
        self.table.fill(self.table_notes, [r for r in self._rows if every or r[0] == chosen], every, HEADING, NOTE_NAMES,
                        ("Total", "Mean torque", "Mean Torque", "Torque"))

    # ------------------------------------------------------------------ graphs
    def _fill_graphs(self, graphs: list) -> None:
        self._graphs = [(title_case(name), draw) for name, draw in graphs]
        for cat in ("fluxmap", "torque_speed", "mechanics"):  # the tabs of the maps and stresses while they have graphs
            i = self._graph_tabs[cat]
            on = any(graph_tab_of(n) == cat for n, _ in self._graphs)
            if not on and self.tabs.currentIndex() == i:
                self.tabs.setCurrentIndex(self._graph_tabs["single"])
            self.tabs.setTabVisible(i, on)
        self._update_demag_tab()
        self._list_graphs()

    def _on_tab_changed(self) -> None:
        """A graph tab in front: the graph page moves into it and lists its graphs."""
        w = self.tabs.currentWidget()
        cat = next((c for c, h in self._graph_holders.items() if h is w), None)
        if cat is None or (cat == self._graph_cat and self._graph_page.parent() is w):
            return
        if self.graph_list.currentItem() is not None:
            self._graph_choice[self._graph_cat] = self.graph_list.currentItem().text()
        self._graph_cat = cat
        w.layout().addWidget(self._graph_page)
        self._list_graphs()

    def _list_graphs(self) -> None:
        """The graphs of the tab shown (:attr:`_graph_cat`) in the list; the one chosen there before stays."""
        cat = self._graph_cat
        current = self.graph_list.currentItem().text() if self.graph_list.currentItem() else None
        current = self._graph_choice.get(cat, current)
        self._shown = [i for i, (n, _) in enumerate(self._graphs) if graph_tab_of(n) == cat]
        names = [self._graphs[i][0] for i in self._shown]
        self.graph_list.blockSignals(True)
        self.graph_list.clear()
        for name in names:
            self.graph_list.addItem(QListWidgetItem(name))
        self.graph_list.set_tab(TAB_BADGE.get(cat, cat))
        self.graph_list.setCurrentRow(names.index(current) if current in names else 0)
        self.graph_list.blockSignals(False)
        if not names:
            self.figure.clear()
            ax = self.figure.add_subplot()
            ax.axis("off")
            ax.text(0.5, 0.5, "No results yet.", ha="center", va="center", transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        self._draw_graph(self.graph_list.currentRow())

    def show_graph(self, name: str) -> None:
        """Bring the graph ``name`` (as listed) to the front: its tab and its row (nothing if there is none)."""
        if name not in self.graph_names():
            return
        cat = graph_tab_of(name)
        if cat == "demag":
            self.tabs.setCurrentIndex(self._demag_tab)
        else:
            self.tabs.setCurrentIndex(self._graph_tabs.get(cat, self._graph_tabs["single"]))
        names = [self._graphs[i][0] for i in self._shown]
        self.graph_list.setCurrentRow(names.index(name))

    def _field_study_of(self, name: str):
        """The entry of the Field tab of the analysis a graph comes from (None: it has no field results)."""
        from torqueforge.gui.analysis_style import analysis_of

        key = analysis_of(name)
        if key in ("demag", "demag_crit"):
            i = next((k for k in range(self.study_combo.count())
                      if str(self.study_combo.itemData(k)).startswith(DEMAG_PREFIX)), -1)
            return self.study_combo.itemData(i) if i >= 0 else None
        study = {"static": "static", "rotation": "rotation", "losses": "rotation", "open_circuit": "no_load"}.get(key)
        return study if study is not None and self.study_combo.findData(study) >= 0 else None

    def _show_field_of_graph(self) -> None:
        i = self.study_combo.findData(self._field_target)
        if i >= 0:
            self.study_combo.setCurrentIndex(i)
            self.tabs.setCurrentIndex(self._field_index)

    def refresh_theme(self) -> None:
        """The colours of the other theme: the graph drawn again."""
        import matplotlib

        self.figure.set_facecolor(matplotlib.rcParams["figure.facecolor"])
        self._draw_graph(self.graph_list.currentRow())

    def _draw_graph(self, row: int) -> None:
        self.figure.clear()
        self.figure.set_layout_engine("constrained")
        name = self._graphs[self._shown[row]][0] if 0 <= row < len(self._shown) else ""
        self._field_target = self._field_study_of(name) if name else None
        self.show_field_btn.setVisible(self._field_target is not None)
        if self._field_target is not None:
            self.show_field_btn.setToolTip("Show the field of this analysis: "
                                           + self.study_combo.itemText(self.study_combo.findData(self._field_target)))
        draw = self._graphs[self._shown[row]][1] if 0 <= row < len(self._shown) else None
        limit = getattr(draw, "limit_option", False)  # the torque–speed graph: with the electrical limit
        self.limit_check.setVisible(limit)
        if draw is not None:
            try:
                if limit:
                    draw(self.figure, self.limit_check.isChecked())
                else:
                    draw(self.figure)
            except Exception as e:  # noqa: BLE001 – a graph that cannot be drawn says why
                self.figure.clear()
                ax = self.figure.add_subplot()
                ax.axis("off")
                ax.text(0.5, 0.5, f"This graph could not be drawn:\n{e}", ha="center", va="center",
                        transform=ax.transAxes, wrap=True)
            title_case_figure(self.figure)
        if any(ax.name == "3d" for ax in self.figure.axes):
            self.canvas.draw()
            self.figure.set_layout_engine("none")
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ export
    def _export_failed(self, title: str, what: str, e: Exception) -> None:
        """An export that failed: the status and a message say which file and why."""
        from PySide6.QtWidgets import QMessageBox

        where = getattr(e, "filename", None)
        cause = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
        text = f"{what}{f': {where}' if where else ''}\n{cause}"
        if isinstance(e, PermissionError):
            text += "\n\nIs the file open in another program (e.g. Excel), or is the folder write-protected?"
        self.set_status(f"{html.escape(what)}{html.escape(f' ({where})') if where else ''}: {html.escape(cause)}",
                        "error")
        QMessageBox.warning(self, title, text)

    def _export_figure(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", "graph.png", "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not path:
            return
        try:
            self.figure.savefig(path, dpi=200)
        except (OSError, ValueError) as e:
            self._export_failed("Export Figure", "The figure could not be written", e)
            return
        self.set_status(f"Figure written to {html.escape(path)}", "ok")

    def _export_all(self) -> None:
        import os
        import re

        folder = QFileDialog.getExistingDirectory(self, "Export All Graphs")
        if not folder:
            return
        written, failed = 0, []
        for k, (name, draw) in enumerate(self._graphs):
            fig = Figure(figsize=(10, 6.5), layout="constrained")
            try:
                draw(fig)
                title_case_figure(fig)
                stem = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
                fig.savefig(os.path.join(folder, f"{k + 1:02d}_{stem}.png"), dpi=150)
                written += 1
            except Exception as e:  # noqa: BLE001 – one failing graph does not stop the others; reported below
                failed.append(f"{name}: {getattr(e, 'strerror', None) or e}")
        if not written and failed:
            self._export_failed("Export All Graphs", f"No graph could be written to {folder}", RuntimeError(failed[0]))
            return
        msg = f"Exported {written} graphs to {html.escape(folder)}"
        if failed:
            self.set_status(f"{msg} – {len(failed)} failed: " + html.escape("; ".join(failed)), "warn")
        else:
            self.set_status(f"{msg}", "ok")

    def table_export(self):
        """The table for the exports (:func:`torqueforge.femm.report.summary_table`): the results – every value as a
        number with its unit, a value "a / b" in two columns – and the section *Inputs*: every input of the session
        (dimensions, materials, temperatures, U_dc, …), so the file of a variant is complete on its own."""
        from torqueforge.femm.report import summary_table

        rows = list(self._rows) + [("Inputs", label, value, unit) for label, value, unit in self._input_rows()]
        return summary_table(rows, name="results")

    def _input_rows(self) -> list[tuple]:
        """(label [key], value, unit) of every scalar input of the last results shown (:meth:`show_demag`)."""
        specs = _input_specs(afm=type(self).is_afm)
        out = []
        for key, value in (getattr(self, "_inputs", None) or {}).items():
            if not isinstance(value, bool | int | float | str) or isinstance(value, str) and len(value) > 200:
                continue
            p = specs.get(key)
            label = re.sub(r"\s*\[[^\]]*\]\s*$", "", p.label).strip() if p is not None else key
            out.append((f"{label} [{key}]", str(value) if isinstance(value, bool | str) else repr(value),
                        _unit_of(p)))
        return out

    def _export_csv(self) -> None:
        import os

        from torqueforge.femm.report import write_csv, write_xlsx_tables

        path, chosen = QFileDialog.getSaveFileName(self, "Export Table", "results.csv",
                                                   "CSV (*.csv);;Excel workbook (*.xlsx)")
        if not path:
            return
        xlsx = path.lower().endswith(".xlsx") or ("xlsx" in chosen and not path.lower().endswith(".csv"))
        if xlsx and not path.lower().endswith(".xlsx"):
            path = os.path.splitext(path)[0] + ".xlsx"
        try:
            table = self.table_export()
            if xlsx:
                write_xlsx_tables(path, [table])
            else:
                write_csv(path, table)
        except Exception as e:  # noqa: BLE001 – shown, not raised
            self._export_failed("Export Table", "The table could not be written", e)
            return
        self.set_status(f"Table written to {html.escape(path)} ({len(table.rows)} rows"
                        + (", with the inputs)" if any(r[0] == "Inputs" for r in table.rows) else ")"), "ok")


@cache
def _input_specs(afm: bool) -> dict:
    """key -> Param of the inputs of the 3D classes (the class shown first) and of the TorqueForge tabs."""
    import importlib

    from torqueforge import core
    from torqueforge.geometry.catalog import Param

    specs: dict = {}
    mods = ("torqueforge3d.afm.params", "torqueforge3d.tfm.params")
    for name in mods if afm else mods[::-1]:
        try:
            mod = importlib.import_module(name)
        except Exception:  # noqa: BLE001,S112 – labels only
            continue
        for attr, val in vars(mod).items():
            if attr.endswith("_PARAMS") and isinstance(val, tuple):
                for p in val:
                    if isinstance(p, Param):
                        specs.setdefault(p.key, p)
    for ps in core.section_params("ipmsm_v").values():
        for p in ps:
            specs.setdefault(p.key, p)
    return specs


def _unit_of(p) -> str:
    if p is None:
        return ""
    from torqueforge.naming import unit

    try:
        return unit(p)
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------------------------------- graphs
def _relabel(fig: Figure, model: str) -> None:
    """The radial-flux plots call the field solutions "FEMM": the field model of the 3D classes instead."""
    if not model or model.startswith("2.5D"):
        return
    for ax in fig.axes:
        leg = ax.get_legend()
        for t in (leg.get_texts() if leg is not None else []):
            t.set_text(t.get_text().replace("FEMM solutions", f"{model} solutions").replace("FEMM", model))
        ax.set_title(ax.get_title().replace("FEMM", model))


def _wrap(draw, model: str):
    def go(fig):
        draw(fig)
        _relabel(fig, model)
    return go


def _ax(fig: Figure):
    ax = fig.add_subplot()
    ax.grid(alpha=0.35)
    return ax


def _emf_spectrum(e: np.ndarray, max_order: int = 25) -> np.ndarray:
    spec = np.abs(np.fft.rfft(e)) * 2 / len(e)
    return spec[: max_order + 1]


def study_graphs(results: dict, order: list, tfm: bool = False) -> list:
    """Graphs of rotation, open circuit and single position (``results``: (study, solver) → result)."""
    g: list = []
    by = {s: {sv: r for (st, sv), r in results.items() if st == s} for s in order}
    for study in order:
        rs = by.get(study) or {}
        if not rs:
            continue
        if study == "static":
            g.append(("Single position: air-gap flux density", lambda fig, rs=rs: _plot_gap(fig, rs)))
            if tfm:
                r = next(iter(rs.values()))
                if r.info.get("torque_phases"):
                    g.append(("Single position: torque of the three phases",
                              lambda fig, r=r: _plot_phase_bars(fig, r)))
            continue
        pre = "Rotation" if study == "rotation" else "Open circuit"
        tname = "torque" if study == "rotation" else "cogging torque"
        g.append((f"{pre}: {tname}", lambda fig, rs=rs, s=study: _plot_torque(fig, rs, s)))
        if tfm:
            r = next(iter(rs.values()))
            if getattr(r, "tfm", None) is not None:
                g.append((f"{pre}: {tname} of each phase and the machine",
                          lambda fig, r=r, s=study: _plot_tfm_phases(fig, r.tfm, s)))
                if study == "rotation":
                    g.append(("Rotation: current and flux linkage of phase A",
                              lambda fig, r=r: _plot_tfm_phase_a(fig, r.tfm)))
                    g.append(("Rotation: energy loop ψ(i) of phase A",
                              lambda fig, r=r: _plot_tfm_loop(fig, r.tfm)))
        g.append(("Rotation: flux linkage" if study == "rotation" else "Open circuit: no-load flux linkage",
                  lambda fig, rs=rs, s=study: _plot_flux(fig, rs, s)))
        g.append((f"{pre}: phase voltage", lambda fig, rs=rs, s=study: _plot_emf(fig, rs, s)))
        g.append((f"{pre}: line voltage", lambda fig, rs=rs, s=study: _plot_line(fig, rs, s)))
        if study == "no_load":  # the harmonics at no load only (as the radial-flux results; at load the current
            g.append(("Open circuit: voltage harmonics", lambda fig, rs=rs: _plot_harmonics(fig, rs)))  # dominates)
        if any((r.gap or {}).get("b_z") for r in rs.values()):
            g.append((f"{pre}: air-gap flux density (first position)", lambda fig, rs=rs: _plot_gap(fig, rs)))
    return g


def _skewed(params: dict) -> bool:
    """A skewed axial-flux machine (teeth or magnets turned from R_i to R_o)."""
    return any(float(params.get(k, 0.0) or 0.0) != 0.0 for k in ("tooth_skew", "magnet_skew"))


def _plot_torque(fig, rs: dict, study: str) -> None:
    import matplotlib

    ax = _ax(fig)
    for solver, r in rs.items():
        th = r.p * (np.asarray(r.angles) - r.angles[0])
        t = np.asarray(r.torque)
        info = getattr(r, "info", None) or {}
        st = np.asarray(info.get("slice_torque") or [], dtype=float)
        if _skewed(getattr(r, "params", {}) or {}) and st.ndim == 2 and st.shape[0] == len(t) and st.shape[1] > 1:
            # skewed: the part of every radial slice (they add up to the total; hybrid: scaled as the total)
            st = st * float((info.get("hybrid") or {}).get("torque_factor", 1.0))
            radii = info.get("slice_radii") or []
            cmap = matplotlib.colormaps["viridis"]
            for k in range(st.shape[1]):
                at = f" r = {radii[k]:.1f} mm" if len(radii) == st.shape[1] else f" {k + 1}"
                ax.plot(np.r_[th, th + 180.0], np.r_[st[:, k], st[:, k]], "-", lw=0.9, alpha=0.75,
                        color=cmap(0.1 + 0.75 * k / (st.shape[1] - 1)),
                        label=f"slice{at} ({SOLVER_LABEL.get(solver, solver)}, part of the total)")
        ax.plot(np.r_[th, th + 180.0], np.r_[t, t], _ls(solver, rs),
                marker="o" if len(t) < 25 else None, ms=3, label=f"{SOLVER_LABEL.get(solver, solver)}: mean "
                                                                  f"{t.mean():.3f} Nm")
    lo, hi = ax.get_ylim()  # the torque axis from 0 (the ripple in proportion to the torque)
    ax.set_ylim(min(lo, 0.0), max(hi, 0.0))
    ax.set(xlabel="Electrical angle from the first position [°] (second half by symmetry)", ylabel="Torque [Nm]",
           title="Torque over one electrical period" if study == "rotation"
           else "Cogging torque (no stator current) over one electrical period")
    ax.legend(fontsize=9)


def _legend_above(ax, ncol: int) -> None:
    """The legend at the top of the axes, in a strip kept free of the curves; a solver per row (or, with as many
    columns as solvers, per column)."""
    rows = -(-len(ax.get_legend_handles_labels()[1]) // ncol)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.07 * (rows + 0.5))
    handles, labels = ax.get_legend_handles_labels()
    order = range(len(labels))  # (Matplotlib fills column by column)
    if ncol >= rows:
        order = [k for c in range(ncol) for k in range(c, len(labels), ncol)]
    ax.legend([handles[k] for k in order], [labels[k] for k in order], fontsize=9, ncol=ncol, loc="upper center")


def _plot_flux(fig, rs: dict, study: str) -> None:
    ax = _ax(fig)
    for solver, r in rs.items():
        th, psi = r.full_period()
        for k in range(3):
            ax.plot(th, 1e3 * psi[:, k], _ls(solver, rs), color=PHASE_COLORS[k],
                    label=f"{PHASE_NAMES[k]} – {SOLVER_LABEL.get(solver, solver)}")
    ax.set(xlabel="Rotor position [° el.]", ylabel="ψ [mWb]",
           title="Flux linkage of the phase windings" + (" (no load)" if study == "no_load" else ""))
    _legend_above(ax, 3)


def _plot_emf(fig, rs: dict, study: str) -> None:
    ax = _ax(fig)
    speed = None
    for solver, r in rs.items():
        th, e = r.back_emf()
        speed = float(r.params.get("speed", 1000.0))
        many = len(rs) > 1
        for k in range(3):
            ax.plot(th, e[:, k], _ls(solver, rs), color=PHASE_COLORS[k],
                    label=f"v_{PHASE_NAMES[k]}" + (f" – {SOLVER_LABEL.get(solver, solver)}" if many else ""))
        line = _line_voltages(e, _connection(r))
        ax.plot(th, line[:, 0], color=matplotlib.rcParams["text.color"], lw=1.0, ls=":",
                label="v_AB (line)" + (f" – {SOLVER_LABEL.get(solver, solver)}" if many else ""))
    conn = _connection(next(iter(rs.values())))
    what = "Phase voltage" if study == "rotation" else "No-load phase voltage"
    ax.set(xlabel="Rotor position [° el.]", ylabel="Phase voltage [V]",
           title=f"{what} dψ/dt at {speed:g} rpm – phase windings in {conn}")
    _legend_above(ax, 4 if len(rs) == 1 else len(rs))


def _connection(r) -> str:
    return "delta" if (getattr(r, "params", None) or {}).get("connection", "star") == "delta" else "star"


def _line_voltages(e: np.ndarray, conn: str) -> np.ndarray:
    """Line-to-line voltages AB, BC, CA from the phase voltages (as the radial-flux ``line_emf``): star e_A − e_B …,
    delta the winding voltage without its zero-sequence part."""
    return e - e.mean(axis=1)[:, None] if conn == "delta" else e - np.roll(e, -1, axis=1)


def _plot_line(fig, rs: dict, study: str) -> None:
    ax = _ax(fig)
    speed, conn = None, "star"
    many = len(rs) > 1
    for solver, r in rs.items():
        th, e = r.back_emf()
        speed, conn = float(r.params.get("speed", 1000.0)), _connection(r)
        line = _line_voltages(e, conn)
        for k, name in enumerate(("AB", "BC", "CA")):
            ax.plot(th, line[:, k], _ls(solver, rs), color=PHASE_COLORS[k],
                    label=f"v_{name}" + (f" – {SOLVER_LABEL.get(solver, solver)}" if many else ""))
    what = "Line voltage" if study == "rotation" else "No-load line voltage"
    ax.set(xlabel="Rotor position [° el.]", ylabel="Line voltage [V]",
           title=f"{what} at {speed:g} rpm – {conn} connection")
    _legend_above(ax, 3)


def _plot_harmonics(fig, rs: dict) -> None:
    ax = _ax(fig)
    n = len(rs)
    width = 0.8 / max(n, 1)
    for k, (solver, r) in enumerate(rs.items()):
        _, e = r.back_emf()
        spec = _emf_spectrum(e[:, 0])
        if len(spec) < 2 or spec[1] <= 0:
            continue
        orders = np.arange(1, len(spec))
        ax.bar(orders + (k - (n - 1) / 2) * width, 100 * spec[1:] / spec[1], width=width,
               label=SOLVER_LABEL.get(solver, solver))
    ax.set(xlabel="Harmonic order (electrical)", ylabel="% of the fundamental",
           title="Harmonics of the phase voltage (phase A)")
    ax.set_yscale("log")
    ax.legend(fontsize=9)


def _plot_gap(fig, rs: dict) -> None:
    ax = _ax(fig)
    title, xlabel, ylabel = "Air-gap field B_z at the mean radius (first position)", "r·θ [mm]", "B_z [T]"
    for solver, r in rs.items():
        gap = r.gap or {}
        if "title" in gap:
            title, xlabel, ylabel = gap["title"], gap.get("xlabel", xlabel), gap.get("ylabel", ylabel)
        x = np.asarray(gap.get("x_mm", ()))
        for i, bz in enumerate(gap.get("b_z") or ()):
            bz = np.asarray(bz)
            if len(bz) == len(x) and len(x):
                ax.plot(x, bz, _ls(solver, rs), lw=1.0,
                        label=f"gap {i + 1} – {SOLVER_LABEL.get(solver, solver)}")
    if not ax.lines:
        ax.text(0.5, 0.5, "No air-gap field stored for this analysis", ha="center", va="center",
                transform=ax.transAxes)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if ax.lines:
        ax.legend(fontsize=9)


def _plot_phase_bars(fig, r) -> None:
    ax = _ax(fig)
    t = list(r.info["torque_phases"])
    ax.bar(["A", "B", "C", "machine"], t + [sum(t)], color=list(PHASE_COLORS) + ["#555555"])
    ax.set(ylabel="Torque [Nm]", title=f"Torque of the three phase rings at θ = {r.p * float(r.angles[0]):g}° el. "
                                       "(superposition of independent phases)")


def _plot_tfm_phases(fig, res, study: str) -> None:
    """Torque of each phase ring (phase k = phase A shifted by k·120° el.) and their sum over one period."""
    ax = _ax(fig)
    th = np.asarray(res.theta)
    k3 = len(th) // 3
    t1 = np.asarray(res.torque1)
    for k in range(3):
        ax.plot(th, np.roll(t1, k * k3), color=PHASE_COLORS[k], lw=1.2, label=f"phase {PHASE_NAMES[k]}")
    ax.plot(th, res.torque, color="black", lw=2, label=f"machine (sum): mean {np.mean(res.torque):.3f} Nm")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set(xlabel="Electrical angle θ [°]", ylabel="Torque [Nm]",
           title=("Torque of each phase ring and of the machine" if study == "rotation"
                  else "Cogging torque of each phase ring and of the machine"))
    ax.legend(fontsize=9)


def _plot_tfm_phase_a(fig, res) -> None:
    ax = _ax(fig)
    th = np.asarray(res.theta)
    ax.plot(th, res.current, color="C0", label="i_A [A]")
    ax.set(xlabel="Electrical angle θ [°]", ylabel="Phase current i_A [A]",
           title="Phase A along the trajectory: current and flux linkage")
    ax2 = ax.twinx()
    ax2.plot(th, 1e3 * np.asarray(res.psi1), color="C3", label="ψ_A [mWb]")
    ax2.set_ylabel("ψ_A [mWb]", color="C3")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)


def _plot_tfm_loop(fig, res) -> None:
    ax = _ax(fig)
    i, s = np.asarray(res.current), 1e3 * np.asarray(res.psi1)
    ax.plot(np.r_[i, i[:1]], np.r_[s, s[:1]], "-o", ms=3, color="C4")
    w_el, w_mech = res.energy_balance()
    dev = 100 * (w_el / w_mech - 1) if abs(w_mech) > 1e-12 else math.nan
    ax.set(xlabel="Phase current i_A [A]", ylabel="ψ_A [mWb]")
    ax.set_title(f"Energy loop of phase A (its area: the energy converted per electrical period)\n∮ i dψ = {w_el:.3f} J "
                 f"vs. ∮ T₁ dθ = {w_mech:.3f} J ({dev:+.1f} %; trapezoidal over the {len(i)} positions)", fontsize=9)


def extra_graphs(extras, torque_speed, demag_eval, mech, mech_eval) -> list:
    """Graphs of flux maps, current angle sweep, torque–speed, demagnetisation and mechanics."""
    from torqueforge.femm import plots
    from torqueforge.femm.fluxmap import angle_sweep_from_maps

    g: list = []
    model = getattr(extras, "model", "") if extras is not None else ""
    short = "3D" if "3D" in model and not model.startswith("2.5D") else "2.5D" if model.startswith("2.5D") else model
    fm = getattr(extras, "fluxmap", None)
    if fm is not None:
        g += [("Flux map: ψ_d(i_d, i_q) – 3D", _wrap(lambda fig: plots.plot_map_3d(fig, fm, "psi_d"), short)),
              ("Flux map: ψ_q(i_d, i_q) – 3D", _wrap(lambda fig: plots.plot_map_3d(fig, fm, "psi_q"), short)),
              ("Flux map: torque(i_d, i_q) – 3D", _wrap(lambda fig: plots.plot_map_3d(fig, fm, "torque"), short)),
              ("Flux map: L_d, L_q – 3D", _wrap(lambda fig: plots.plot_inductance_3d(fig, fm), short)),
              ("Flux map: operating plane (torque contours, MTPA)",
               _wrap(lambda fig: plots.plot_operating_plane(fig, fm), short)),
              ("MTPA: torque and angle vs. current", _wrap(lambda fig: plots.plot_mtpa(fig, fm), short))]
    sw = getattr(extras, "angle_sweep", None)
    if sw is not None:
        g.append(("Current angle sweep at Î_max (torque–speed, fast)",
                  _wrap(lambda fig: plots.plot_angle_sweep(fig, sw), short)))
    elif fm is not None:
        g.append(("Current angle sweep at Î_max (from the flux maps)",
                  _wrap(lambda fig: plots.plot_angle_sweep(fig, angle_sweep_from_maps(fm)), short)))
    if torque_speed is not None:
        def ts_draw(fig, limit=False):
            plots.plot_torque_speed(fig, torque_speed, limit)

        ts_draw.limit_option = True  # the Results view adds the electrical-limit check box
        g += [("Torque–speed: torque and power", ts_draw),
              ("Torque–speed: voltage, current, angle",
               lambda fig: plots.plot_torque_speed_operating_point(fig, torque_speed))]
    res = getattr(extras, "demag", None)
    if res is not None and demag_eval is not None:
        if res.short_circuit is not None and res.short_circuit.t is not None:
            g.append(("Demagnetisation: short-circuit current",
                      lambda fig: plots.plot_short_circuit(fig, res.short_circuit, "A")))
        if demag_eval.cases:
            g.append(("Demagnetisation: critical current vs. magnet temperature",
                      lambda fig: plots.plot_demag_temperature(fig, demag_eval, res)))
        g.append(("Demagnetisation: H along the magnetisation (worst position)",
                  lambda fig: _plot_demag_hist(fig, res, demag_eval)))
        dmap = getattr(extras, "demag_map", None)
        if dmap is not None and demag_eval.map_share is not None:
            g.append(("Demagnetisation: d-q map",
                      _wrap(lambda fig: plots.plot_demag_dq_map(fig, dmap, demag_eval, res, None), short)))
    if mech is not None and mech_eval is not None and mech.parts:
        g.append(("Mechanics: stresses over the radius", lambda fig: _plot_mech_profile(fig, mech, mech_eval)))
        g.append(("Mechanics: stress vs. speed", lambda fig: _plot_mech_speed(fig, mech, mech_eval)))
    return g


def _plot_demag_hist(fig, res, ev) -> None:
    """Distribution of the margin H_∥ + H_k over the magnet volume for every load case (worst rotor position)."""
    ax = _ax(fig)
    vol = np.asarray(res.areas, dtype=float)
    for c in ev.cases:
        m = np.asarray(c.margin, dtype=float) / 1e3
        order = np.argsort(m)
        share = np.cumsum(vol[order]) / max(vol.sum(), 1e-30) * 100
        ax.plot(m[order], share, lw=2, label=f"{c.label}: min {c.min_margin / 1e3:.0f} kA/m, "
                                             f"{100 * c.demag_share:.2f} % demagnetised")
    ax.axvline(0, color="black", lw=1)
    ax.axhline(100 * ev.tolerance, color="gray", ls=":", lw=1, label=f"tolerated {100 * ev.tolerance:g} %")
    ax.set(xlabel="Margin H_∥ + H_k [kA/m] (< 0: beyond the knee)", ylabel="Share of the magnet volume below [%]",
           title=f"Margin to the knee over the magnet volume at {res.temp:g} °C (each point at its worst rotor "
                 "position)")
    ax.set_ylim(0, 100)
    if ax.lines:
        ax.legend(fontsize=9)


def _plot_mech_profile(fig, mr, ev: dict) -> None:
    ax = _ax(fig)
    for name, d in ev["parts"].items():
        pr = d["profile"]
        ax.plot(pr["r"], pr["sigma_t"] / 1e6, lw=1.5, label=f"σ_θ hoop – {name}")
        ax.plot(pr["r"], pr["sigma_r"] / 1e6, "--", lw=1.2, label=f"σ_r radial – {name}")
        ax.plot(pr["r"], pr["von_mises"] / 1e6, lw=2.2, label=f"von Mises – {name}")
    ax.axhline(ev["yield"] / 1e6, color="C3", ls=":", lw=1, label="yield strength")
    ax.set(xlabel="Radius [mm]", ylabel="Stress [MPa]",
           title=f"Centrifugal stresses of the {mr.label} at {ev['speed_rpm']:.0f} rpm (axisymmetric, plane stress)")
    ax.legend(fontsize=9)


def _plot_mech_speed(fig, mr, ev: dict) -> None:
    ax = _ax(fig)
    n_eval = ev["speed_rpm"]
    n = np.linspace(0, 1.25 * max(n_eval, ev["yield_speed"] if math.isfinite(ev["yield_speed"]) else n_eval), 120)
    k = (n / n_eval) ** 2 if n_eval > 0 else n * 0
    ax.plot(n, ev["max"] / 1e6 * k, lw=2, label="max. von Mises stress")
    for name, kind, stress, _where in ev["bond"]:
        ax.plot(n, stress / 1e6 * k, "--", lw=1.2,
                label=f"{name.split('(')[0].strip()} ({kind}) – compare with the bond, not the yield strength")
    ax.axhline(ev["yield"] / 1e6, color="C3", ls=":", lw=1, label="yield strength of the lamination")
    ax.axvline(n_eval, color="gray", ls=":", lw=1)
    ax.set(xlabel="Speed [rpm]", ylabel="Stress [MPa]", title="Centrifugal stresses over the speed (∝ n²)")
    ax.legend(fontsize=9)
