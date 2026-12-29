"""Winding view: coil span selection, winding factors, plots, the coil connection, and the slot/pole
matrix page (shown in the Geometry tab)."""

from __future__ import annotations

from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..slot_fill import (
    DEFAULT_ENAMEL_MM,
    DEFAULT_LINER_MM,
    HAIRPIN,
    MAX_DRAWN_TURNS,
    ROUND,
    SlotSection,
    achievable_fill,
    conductors,
    hairpin_problem,
    insulation_text,
)
from ..text import title_case_figure
from ..winding import (
    WindingLayout,
    coil_span_options,
    divides_coils,
    evaluate_cell,
    follow_coil_span,
    generate_winding,
    harmonic_analysis,
    is_balanced,
    is_single_layer,
    parallel_path_options,
    parallel_paths_problem,
    radial_force_order,
    series_turns,
    slot_turns,
    span_description,
)
from ..winding_plots import (
    plot_connection,
    plot_harmonics,
    plot_phasors,
    plot_slot_fill,
    plot_slot_layout,
    plot_stator_winding,
    plot_winding_diagram,
)
from . import look, theme
from .widgets import Combo, FlowLayout, IntSpin, LazyCanvas

_LIGHT_CELLS = {"integer": "#C9DAF3", "fractional": "#FBE3C6", "concentrated": "#CFE8D4", "unselected": "#EDF0F4",
                "unbalanced": "#EDF0F4"}
_DARK_CELLS = {"integer": "#2B4675", "fractional": "#6B4A20", "concentrated": "#2A5A3C", "unselected": "#1D2738",
               "unbalanced": "#1D2738"}


def cell_colors(kind: str) -> tuple[str, str]:
    """Background and text colour of a matrix cell in the present theme."""
    t = theme.current()
    return (_DARK_CELLS if t.dark else _LIGHT_CELLS)[kind], t.text


class _CellDelegate(QStyledItemDelegate):
    """The cells of the matrix as tiles with a gap between them."""

    def paint(self, p, option, index) -> None:
        r = option.rect.adjusted(1, 1, -1, -1)
        bg, fg = index.data(Qt.ItemDataRole.BackgroundRole), index.data(Qt.ItemDataRole.ForegroundRole)
        if bg is not None:
            p.fillRect(r, bg)
        text = index.data(Qt.ItemDataRole.DisplayRole)
        if text:
            p.save()
            font = index.data(Qt.ItemDataRole.FontRole)
            p.setFont(font.resolve(option.font) if font is not None else option.font)
            if fg is not None:
                p.setPen(fg.color())
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
            p.restore()


# colour by the lowest radial force order r = 1, 2, 3, 4, 5, ≥ 6 (low orders: noise and unbalanced pull)
ORDER_COLORS = ("#B91C1C", "#EA580C", "#B45309", "#4D7C0F", "#3F8F1A", "#15803D")


class WindingPanel(QWidget):
    changed = Signal()  # the winding layout changed (coil span or slot/pole combination)
    shape_requested = Signal(str)  # round wire / hairpin picked in the Slot Fill view
    config_selected = Signal(int, int)  # slots, poles chosen in the matrix

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.slots = self.poles = 0
        self.layout_: WindingLayout | None = None
        self._matrix_dirty = True
        self.layer_note = ""  # a coil span that switched between single and double layer (_on_span_changed)
        self._pending: tuple[int, int, int] | None = None  # (slots, poles, coil span) awaiting "Apply"

        self._turns_per_coil, self._parallel_paths, self._connection = 10, 1, "star"
        self._slot_section: SlotSection | None = None
        self._k_cu = 0.45
        self._strands = 1  # strands in hand of a round-wire turn
        self._insulation = (DEFAULT_LINER_MM, DEFAULT_ENAMEL_MM)  # slot liner, enamel per side [mm]
        self._wanted_shape = ROUND  # kept while the slot shape does not allow hairpins
        self._shape, self._hairpin_reason = ROUND, ""  # the shape drawn now; why hairpins are not possible ("": they are)
        tabs = QTabWidget()
        tabs.setUsesScrollButtons(True)
        tabs.addTab(self._build_analysis(), "Analysis")
        tabs.addTab(self._build_connection(), "Connection")
        tabs.addTab(self._build_diagram(), "Winding Diagram")
        stator_view = tabs.addTab(self._build_stator_view(), "Stator View")
        tabs.addTab(self._build_slot_fill(), "Slot Fill")
        tabs.setCurrentIndex(stator_view)  # the view in front at the start
        self._conn_dirty = False  # the connection view waits until its tab is shown (_redraw_connection)
        tabs.currentChanged.connect(self._on_tab_changed)
        # the slot/pole matrix is shown in Geometry › Pole/Slot Matrix (the main window adds it there)
        self.matrix_page = self._build_matrix()
        self._matrix_visible = False
        self._tabs = tabs
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 12, 20, 20)
        card = QFrame()
        card.setObjectName("plotCard")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(1, 3, 1, 8)
        inner = QWidget()
        inner.setObjectName("innerTabs")
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(0, 0, 0, 0)
        iv.addWidget(tabs)
        cv.addWidget(inner)
        v.addWidget(card)
        for i in range(tabs.count()):
            tabs.widget(i).layout().setContentsMargins(15, 10, 15, 4)

    # ---------------------------------------------------------------- analysis
    def _build_analysis(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.config_label = QLabel(w)  # (the slot / pole combination and the layout as text: tooltip of the figures)
        self.config_label.hide()
        # the coil span is chosen in the Windings tab (the main window places this combo there)
        self.span_combo = Combo()
        self.span_combo.setToolTip("Coil span in slots, with the fundamental winding factor kw1 – best first")
        self.span_combo.currentIndexChanged.connect(self._on_span_changed)
        self.kw_label = look.KeyFigures()
        v.addWidget(self.kw_label)
        self.layout_edit = QLineEdit(w, readOnly=True)
        self.layout_edit.hide()
        row = QHBoxLayout()
        lab = QLabel("Phasors")
        lab.setObjectName("hint")
        row.addWidget(lab)
        row.addSpacing(8)
        seg = look.Segments((("individual", "Individual Coils"), ("resultant", "Resultant")))
        self.rb_individual, self.rb_resultant = seg.buttons["individual"], seg.buttons["resultant"]
        for rb in (self.rb_individual, self.rb_resultant):
            rb.toggled.connect(lambda on: on and self._redraw_phasors())
        row.addWidget(seg)
        row.addStretch(1)
        v.addLayout(row)

        self.warning = QLabel()
        theme.set_kind(self.warning, "warn")
        self.warning.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warning.hide()
        v.addWidget(self.warning)

        self.figure = Figure(layout="constrained")
        gs = self.figure.add_gridspec(2, 2, height_ratios=[1, 2.2])
        self.ax_layout = self.figure.add_subplot(gs[0, :])
        self.ax_harm = self.figure.add_subplot(gs[1, 0])
        self.ax_phasor = self.figure.add_subplot(gs[1, 1])
        self.canvas = LazyCanvas(self.figure)
        v.addWidget(self.canvas, 1)
        return w

    @property
    def layout(self) -> WindingLayout | None:
        return self.layout_

    def set_config(self, slots: int, poles: int, coil_span: int | None = None) -> None:
        """Select the slot/pole combination; offers the coil spans and picks ``coil_span`` or the best. Without
        ``coil_span``, a span the user chose (not the best one of the former combination) is kept where the new
        combination has it; where it has not, the best one is taken and ``layer_note`` says so."""
        self._last_set = (slots, poles)  # (apply_pending: what the machine answered)
        if (slots, poles) == (self.slots, self.poles) and coil_span is None:
            return
        chosen = self.span_combo.currentData() if self.span_combo.count() else None
        want, note = ((coil_span, "") if coil_span is not None
                      else follow_coil_span((self.slots, self.poles), chosen, (slots, poles)))
        self.slots, self.poles = slots, poles
        self.layer_note = note.replace("coil_span =", "Coil span y =")  # (a chosen span the new combination does not have)
        self.config_label.setText(f"Q = {slots} slots, 2p = {poles} poles")
        with QSignalBlocker(self.span_combo):
            self.span_combo.clear()
            if is_balanced(slots, poles):
                for y, kw in coil_span_options(slots, poles):  # (the layers: a span may switch them – N_s)
                    layers = "single layer" if is_single_layer(slots, poles, y) else "double layer"
                    self.span_combo.addItem(f"y = {y}  |  kw1 = {kw:.4f}  ({span_description(slots, poles, y)}, "
                                            f"{layers})", y)
                    self.span_combo.set_short(self.span_combo.count() - 1,
                                              f"{y} · {span_description(slots, poles, y)}, {layers}")
                if want is not None and self.span_combo.findData(want) >= 0:
                    self.span_combo.setCurrentIndex(self.span_combo.findData(want))
        self._matrix_dirty = True
        self._recompute()
        if self._matrix_visible:
            self.build_matrix()

    def _on_span_changed(self) -> None:
        before = self.layout_
        self._recompute()
        after = self.layout_
        self.layer_note = ""  # another number of layers: the series turns change at the same N_c (said once)
        if before is not None and after is not None and before.single_layer != after.single_layer:
            self.layer_note = (f"Coil span y = {after.coil_span} gives a {'single' if after.single_layer else 'double'}"
                               f" layer winding: N_slot = {'N_c' if after.single_layer else '2·N_c'} – the series "
                               f"turns N_s {'halve' if after.single_layer else 'double'} at the same turns per coil "
                               "(resistance, voltage and torque per ampere change accordingly).")

    def fill_problem(self, section, k_cu: float, turns_per_coil: int, strands: int = 1,
                     insulation: tuple[float, float] | None = None) -> str:
        """Why the copper of the winding inputs does not fit into the slot ("" if it does): the round wires (copper
        of the area k_Cu·A_slot/N_slot with their enamel) packed from the slot bottom inside the slot liner, or the hairpins.
        ``insulation``: (slot liner, enamel per side) [mm], else the last one set (:meth:`set_slot_fill`)."""
        w = self.layout_
        if w is None or section is None:
            return ""
        if insulation is not None:
            self._insulation = (float(insulation[0]), float(insulation[1]))
        liner, enamel = self._insulation
        shape = self.conductor_shape
        n = int(slot_turns(w, turns_per_coil)) * (max(1, int(strands)) if shape == ROUND else 1)
        key = (id(section), shape, n, round(float(k_cu), 9), w.single_layer, liner, enamel)
        if getattr(self, "_fill_check", (None,))[0] != key:
            fill = conductors(section, shape, n, k_cu, w.single_layer, liner, enamel)
            ins = insulation_text(liner, enamel)
            text = ""
            if fill.not_drawn:
                text = ""
            elif shape == HAIRPIN and fill.max_fill is not None:
                text = (f"k_Cu = {k_cu:.2f} does not fit as hairpins ({ins}): the slot is full at k_Cu = "
                        f"{fill.max_fill:.2f}.")
            elif shape == HAIRPIN:
                text = hairpin_problem(fill)
            elif fill.placed < fill.turns:
                k_max = self._achievable(section, shape, n, w.single_layer, liner, enamel)
                text = (f"k_Cu = {k_cu:.2f}: only {fill.placed} of {fill.turns} round wires of Ø {fill.width:.2f} mm "
                        f"copper / Ø {fill.outer_width:.2f} mm enamelled fit into the slot ({ins}; they fit up to "
                        f"k_Cu ≈ {k_max:.2f}) – R_s and the current density are computed with copper that does not "
                        "fit. Lower k_Cu (Winding view › Slot Fill).")
            self._fill_check = (key, text, fill)
        return self._fill_check[1]

    def _achievable(self, section, shape: str, n: int, single_layer: bool, liner: float, enamel: float) -> float | None:
        """The highest k_Cu that fits (:func:`slot_fill.achievable_fill`), remembered for the slot and insulation."""
        key = (id(section), shape, n, single_layer, liner, enamel)
        cache = getattr(self, "_fill_max", None)
        if cache is None or cache[0] != key:
            self._fill_max = cache = (key, achievable_fill(section, shape, n, single_layer, liner, enamel))
        return cache[1]

    def hairpin_size(self) -> tuple[float, float] | None:
        """Width and height [mm] of the hairpin conductors of the last :meth:`fill_problem` check (None: round wires,
        or no hairpins drawn)."""
        check = getattr(self, "_fill_check", None)
        if check is None or self.layout_ is None:
            return None
        fill = check[2]
        return (fill.width, fill.height) if fill.shape == HAIRPIN and fill.placed else None

    def _recompute(self) -> None:
        y = self.span_combo.currentData()
        if not is_balanced(self.slots, self.poles) or y is None:
            self.layout_ = None
            self.warning.setText(f"No symmetric three-phase winding for Q = {self.slots}, 2p = {self.poles} "
                                 f"(Q / gcd(Q, p) must be a multiple of 3). Pick a combination in the matrix.")
            self.warning.show()
            self.kw_label.set_items([("Q / 2p", f"{self.slots} / {self.poles}"), ("k_w1", "–")])
            self.layout_edit.clear()
            for ax in (self.ax_layout, self.ax_harm, self.ax_phasor):
                ax.clear()
                ax.set_axis_off()
            self.canvas.draw_idle()
            self.changed.emit()
            return

        self.warning.hide()
        w = generate_winding(self.slots, self.poles, y)
        self.layout_ = w
        spectrum, sigma = harmonic_analysis(self.slots, self.poles, y)
        self.kw_label.set_items([
            ("Q / 2p", f"{self.slots} / {self.poles}", f"{w.kind}<br>Layout: {w.layout_string}"),
            ("k_w1", f"{dict(spectrum).get(1, 0.0):.4f}", "Winding factor of the fundamental – the share of the turns that "
             "adds up to the fundamental flux linkage (1 = ideal concentrated winding)."),
            ("σ_d", f"{sigma * 100:.2f} %", "Differential leakage coefficient – the air-gap MMF harmonics (all orders "
             "ν ≠ 1, sub- and inter-harmonics included) relative to the fundamental, "
             "Σ(k<sub>wν</sub>/ν)² / k<sub>w1</sub>² − 1. They add leakage inductance and rotor losses; small is better."),
            ("q", f"{w.q:.4g}", f"Slots per pole and phase – {w.kind}."),
            ("Radial force order", f"{radial_force_order(self.slots, self.poles)}", "Lowest spatial order r of the "
             "radial force waves, gcd(Q, 2p) – at no load and under load. r = 1: unbalanced magnetic pull on the rotor; "
             "r = 2: oval stator deformation, usually the loudest mode; r ≥ 4 is rarely critical for noise.")])
        self.layout_edit.setText(w.layout_string)
        plot_slot_layout(self.ax_layout, w)
        self.ax_layout.set_title("")
        plot_harmonics(self.ax_harm, spectrum, self.slots, self.poles)
        self.ax_harm.set_title(self.ax_harm.get_title().partition("\n")[2], fontsize=8.5, fontweight="normal")
        self._apply_shape()  # hairpins: double layer only
        self._redraw_phasors()
        self._redraw_connection()
        self._redraw_views()
        self.changed.emit()

    def _redraw_phasors(self) -> None:
        if self.layout_ is None:
            return
        plot_phasors(self.ax_phasor, self.layout_, "individual" if self.rb_individual.isChecked() else "resultant")
        self.ax_phasor.set_title("")
        title_case_figure(self.figure)
        self.canvas.draw_idle()

    # ---------------------------------------------------------------- connection
    def _build_connection(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.conn_label = look.KeyFigures()
        v.addWidget(self.conn_label)
        self.conn_figure = Figure(layout="constrained")
        self.ax_conn = self.conn_figure.add_subplot()
        self.conn_canvas = LazyCanvas(self.conn_figure)
        v.addWidget(self.conn_canvas, 1)
        return w

    def set_connection(self, turns_per_coil: int, parallel_paths: int, connection: str = "star") -> None:
        """Turns per coil, parallel paths and star / delta from the Windings tab (redraws the connection view)."""
        new = (turns_per_coil, parallel_paths, connection)
        if new != (self._turns_per_coil, self._parallel_paths, self._connection):
            self._turns_per_coil, self._parallel_paths, self._connection = new
            self._redraw_connection()

    def _on_tab_changed(self, index: int) -> None:
        if index == 1 and self._conn_dirty:
            self._redraw_connection()
        else:
            self._redraw_views()

    def _redraw_connection(self) -> None:
        if hasattr(self, "_tabs") and self._tabs.currentIndex() != 1:  # (~60 ms per edit) drawn when shown
            self._conn_dirty = True
            self._redraw_views()
            return
        self._conn_dirty = False
        w = self.layout_
        if w is None:
            self.ax_conn.clear()
            self.ax_conn.set_axis_off()
            self.conn_label.set_items([("Winding", "not symmetric")])
            self.conn_canvas.draw_idle()
            return
        options = parallel_path_options(w)
        a = self._parallel_paths
        fits = divides_coils(w, a)  # (a moment before the main window fits a: no N_s with a fractional number of coils)
        st = series_turns(w, self._turns_per_coil, a if fits else 1)
        self.conn_label.set_items([
            ("N_c", f"{self._turns_per_coil}", "Turns per coil"),
            ("N_slot", f"{st['turns_per_slot']:g}", f"Conductors per slot "
             f"({'single' if w.single_layer else 'double'} layer)"),
            ("Coils per phase", f"{st['coils_per_phase']}"),
            ("N_s", f"{st['series_turns']:g}" if fits else "–",
             "Series turns per phase" if fits else parallel_paths_problem(w, a)),
            ("Possible paths", ", ".join(map(str, options)), "Numbers of parallel paths that share the coils evenly")])
        plot_connection(self.ax_conn, w, self._turns_per_coil, self._parallel_paths, self._connection)
        self.ax_conn.set_title("")
        self.conn_canvas.draw_idle()
        self._redraw_views()  # the diagram shows the same parallel branches

    # ---------------------------------------------------------------- winding diagram / stator view
    def _phase_row(self, v: QVBoxLayout, extra=None) -> Combo:
        row = QHBoxLayout()
        lab = QLabel("Phases")
        lab.setObjectName("hint")
        row.addWidget(lab)
        combo = Combo()
        for text, phases in (("All", (0, 1, 2)), ("A", (0,)), ("B", (1,)), ("C", (2,))):
            combo.addItem(text, phases)
        combo.currentIndexChanged.connect(lambda _i: self._redraw_views(force=True))
        combo.setFixedWidth(84)
        row.addWidget(combo)
        if extra is not None:
            row.addSpacing(12)
            row.addWidget(extra)
        row.addStretch(1)
        v.addLayout(row)
        return combo

    def _build_diagram(self) -> QWidget:
        """Classical developed winding diagram (slots numbered, coils with end windings, terminal leads)."""
        w = QWidget()
        v = QVBoxLayout(w)
        self.diag_leads = QCheckBox("Connections")
        self.diag_leads.setToolTip("Series connection of the coils into the parallel branches (Windings tab) "
                                   "with phase terminals and star point (delta: to the next phase)")
        self.diag_leads.setChecked(True)
        self.diag_leads.toggled.connect(lambda _on: self._redraw_views(force=True))
        self.diag_phases = self._phase_row(v, self.diag_leads)
        self.diag_note = QLabel()
        self.diag_note.setObjectName("hint")
        v.addWidget(self.diag_note)
        self.diag_figure = Figure(layout="constrained")
        self.ax_diag = self.diag_figure.add_subplot()
        self.diag_canvas = LazyCanvas(self.diag_figure)
        v.addWidget(self.diag_canvas, 1)
        # always fits the tab: redrawn on resize (font sizes follow the width per slot)
        self.diag_canvas.mpl_connect("resize_event", lambda _e: self._redraw_views())
        return w

    def _build_stator_view(self) -> QWidget:
        """Simplified stator with coil sides and end-winding arcs."""
        w = QWidget()
        v = QVBoxLayout(w)
        self.stator_phases = self._phase_row(v)
        self.stator_figure = Figure(layout="constrained")
        self.ax_stator = self.stator_figure.add_subplot()
        self.stator_canvas = LazyCanvas(self.stator_figure)
        v.addWidget(self.stator_canvas, 1)
        return w

    def _build_slot_fill(self) -> QWidget:
        """One slot with its conductors, true to scale (display only: FEMM keeps homogenised coil sides)."""
        w = QWidget()
        v = QVBoxLayout(w)
        self.slot_figures = look.KeyFigures()
        v.addWidget(self.slot_figures)
        row = QHBoxLayout()  # (the conductor shape itself: Windings tab, set_conductor_shape)
        self.shape_segments = look.Segments(((ROUND, "Round Wire"), (HAIRPIN, "Hairpin")))
        for key, b in self.shape_segments.buttons.items():
            b.clicked.connect(lambda _c=False, k=key: self.shape_requested.emit(k))
        row.addWidget(self.shape_segments)
        self.hairpin_btn = QPushButton("Open Hairpin Winding Configurator")
        self.hairpin_btn.setToolTip("Demo: the configurator is not implemented yet")
        self.hairpin_btn.clicked.connect(self._open_hairpin_configurator)
        self.hairpin_btn.hide()
        row.addWidget(self.hairpin_btn)
        row.addStretch(1)
        v.addLayout(row)
        self.slot_note = QLabel(w)
        self.slot_note.setObjectName("hint")
        self.slot_note.setWordWrap(True)
        self.slot_note.hide()  # (only without a slot to show; else the tooltip of the figures)
        v.addWidget(self.slot_note)
        self.slot_warning = QLabel()
        theme.set_kind(self.slot_warning, "warn")
        self.slot_warning.setWordWrap(True)
        self.slot_warning.hide()
        v.addWidget(self.slot_warning)
        self.slot_figure = Figure(layout="constrained")
        self.ax_slot = self.slot_figure.add_subplot()
        self.slot_canvas = LazyCanvas(self.slot_figure)
        v.addWidget(self.slot_canvas, 1)
        return w

    @property
    def conductor_shape(self) -> str:
        """The shape drawn now: round wires, or hairpins if chosen and the slot allows them."""
        return self._shape

    @property
    def hairpin_reason(self) -> str:
        """Why the slot and the coil span allow no hairpins ("" if they do)."""
        return self._hairpin_reason

    @property
    def wanted_conductor_shape(self) -> str:
        """The shape the user chose (stored in the project; a parallel tooth slot draws round wires meanwhile)."""
        return self._wanted_shape

    def set_conductor_shape(self, shape: str) -> None:
        self._wanted_shape = HAIRPIN if shape == HAIRPIN else ROUND
        self._sync_shape()

    def set_slot_fill(self, section: SlotSection | None, k_cu: float, strands: int = 1,
                      insulation: tuple[float, float] | None = None) -> None:
        """Slot (None: invalid geometry), copper fill factor and ``insulation`` (slot liner, enamel per side [mm]; None:
        keep the last one) from the main window; the turns: ``set_connection``."""
        self._slot_section, self._k_cu, self._strands = section, k_cu, max(1, int(strands))
        if insulation is not None:
            self._insulation = (float(insulation[0]), float(insulation[1]))
        self._sync_shape()

    def _sync_shape(self) -> None:
        self._apply_shape()
        self._redraw_views()

    def _apply_shape(self) -> None:
        """Hairpins are only offered for a parallel slot and a double-layer winding (a hairpin puts its two legs
        into two layers); the choice comes back with that slot shape / coil span."""
        slot_ok = self._slot_section is not None and self._slot_section.hairpin_possible
        layers_ok = self.layout_ is None or not self.layout_.single_layer
        possible = slot_ok and layers_ok
        self._hairpin_reason = ("" if possible else
                                "Hairpins need a slot of constant width: set Slot Shape to Parallel Slot in the "
                                "Geometry tab" if not slot_ok else
                                "Hairpins need a double-layer winding: this coil span gives a single layer "
                                "(choose another coil span in the Windings tab)")
        self._shape = HAIRPIN if possible and self._wanted_shape == HAIRPIN else ROUND
        self.hairpin_btn.setVisible(self.conductor_shape == HAIRPIN)
        self.shape_segments.buttons[self._shape].setChecked(True)
        self.shape_segments.buttons[HAIRPIN].setEnabled(possible)
        self.shape_segments.buttons[HAIRPIN].setToolTip(self._hairpin_reason)

    def _open_hairpin_configurator(self) -> None:
        QMessageBox.information(self, "Hairpin Winding Configurator",
                                "Demo – the hairpin winding configurator is not implemented yet.")

    def _draw_slot_fill(self) -> None:
        w, section = self.layout_, self._slot_section
        warn = ""
        if section is None:
            self.ax_slot.clear()
            self.ax_slot.set_axis_off()
            self.slot_note.setText("No valid slot geometry.")
            self.slot_note.show()
            self.slot_figures.set_items([])
            self.slot_warning.hide()
            return
        strands = self._strands if self.conductor_shape == ROUND else 1  # wires of one turn (round wire)
        liner, enamel = self._insulation
        n = int(slot_turns(w, self._turns_per_coil)) * strands
        fill = conductors(section, self.conductor_shape, n, self._k_cu, w.single_layer, liner, enamel)
        plot_slot_fill(self.ax_slot, section, fill, w)
        ins = insulation_text(liner, enamel)
        note = (f"N_c = {self._turns_per_coil} · k_Cu = {self._k_cu:.2f} · A_slot = {section.area:.1f} mm² · "
                f"A_Cu = {fill.copper_area * strands:.2f} mm² per turn")
        if strands > 1:
            note += f" · {strands} strands in hand"
        if fill.shape == HAIRPIN:
            if fill.placed:
                note += (f" · copper {fill.width:.2f} × {fill.height:.2f} mm · clearance {fill.clearance:.2f} mm")
            if fill.max_fill is not None:
                warn = (f"The slot is full at k_Cu = {fill.max_fill:.2f} ({ins}): the hairpins are drawn smaller "
                        f"than A_Cu (insulation, corner radius or curved bottom).")
            else:
                warn = hairpin_problem(fill)
        else:
            note += f" · wire Ø {fill.width:.2f} mm copper, Ø {fill.outer_width:.2f} mm enamelled"
            if fill.placed < fill.turns and not fill.not_drawn:
                warn = (f"Only {fill.placed} of {fill.turns} round wires of Ø {fill.outer_width:.2f} mm (enamelled) fit "
                        f"into the slot, packed from the slot bottom ({ins}"
                        + ("" if w.single_layer else "; two layers side by side")
                        + "): lower k_Cu, more turns, or a wider slot.")
        k_max = self._achievable(section, fill.shape, n, w.single_layer, liner, enamel)
        if k_max is not None:
            note += f"<br>Fits up to k_Cu ≈ {k_max:.2f} {ins}"
        if fill.not_drawn:
            warn = f"More than {MAX_DRAWN_TURNS} conductors per slot are not drawn."
        if section.surfaces > 1:
            note += " · inner slots shown"
        self.slot_note.setText(note + "<br>For display only: the FEMM model keeps homogenised coil sides; k_Cu, R_s "
                               "and the FEMM ampere-turns are copper-based, liner and enamel only enter this fit.")
        self.slot_note.hide()
        self.ax_slot.set_title("")
        tip = self.slot_note.text()
        size = (f"{fill.width:.2f} × {fill.height:.2f} mm" if fill.shape == HAIRPIN and fill.placed
                else "–" if fill.shape == HAIRPIN else f"Ø {fill.width:.2f} mm")
        self.slot_figures.set_items([
            ("k_Cu", f"{self._k_cu:.2f}", tip), ("Slot area", f"{section.area:.1f} mm²", tip),
            ("Copper per turn", f"{fill.copper_area * strands:.2f} mm²", tip),
            ("Conductor" if fill.shape == HAIRPIN else "Wire", size, tip),
            *([("Fits up to", f"{k_max:.2f}", f"Highest k_Cu that fits {ins}")] if k_max is not None else [])])
        self.slot_warning.setText(warn)
        self.slot_warning.setVisible(bool(warn))

    def _draw_diagram(self) -> None:
        w = self.layout_
        note = plot_winding_diagram(self.ax_diag, w, self.diag_phases.currentData(), self.diag_leads.isChecked(),
                                    self._parallel_paths, self._connection)
        self.ax_diag.set_title("")
        self.diag_note.setText(note)
        self.diag_note.setVisible(bool(note))

    def _draw_stator_view(self) -> None:
        plot_stator_winding(self.ax_stator, self.layout_, self.stator_phases.currentData())
        self.ax_stator.set_title("")

    def _redraw_views(self, force: bool = False) -> None:
        """Winding diagram and stator view (only the visible one is drawn; the other when it is shown)."""
        if not hasattr(self, "_tabs"):
            return
        page = self._tabs.currentIndex()
        w = self.layout_
        for idx, ax, canvas, draw in (
                (2, self.ax_diag, self.diag_canvas, self._draw_diagram),
                (3, self.ax_stator, self.stator_canvas,
                 self._draw_stator_view),
                (4, self.ax_slot, self.slot_canvas, self._draw_slot_fill)):
            if page != idx and not force:
                continue
            if w is None:
                ax.clear()
                ax.set_axis_off()
                if idx == 4:
                    self.slot_note.setText("No symmetric winding.")
                    self.slot_note.show()
                    self.slot_figures.set_items([])
                    self.slot_warning.hide()
            else:
                draw()
            canvas.draw_idle()

    def matrix_shown(self, visible: bool) -> None:
        """The matrix page became visible (or hidden): build it lazily, it takes a moment."""
        self._matrix_visible = visible
        if visible and self._matrix_dirty:
            self.build_matrix()

    def summary(self) -> str:
        w = self.layout_
        if w is None:
            return "Winding: Unbalanced"
        return f"Winding: {w.kind}, q = {w.q:.3g}, y = {w.coil_span}"

    # ---------------------------------------------------------------- matrix
    def _build_matrix(self) -> QWidget:
        w = QWidget()
        w.setProperty("fills", True)  # (Geometry: takes the height of the panel)
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(8)
        row = FlowLayout(spacing=8)  # (wraps in a narrow geometry column)

        def muted(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setObjectName("hint")
            return lab

        self.max_poles = IntSpin(minimum=2, maximum=48, singleStep=2, value=40)
        self.max_slots = IntSpin(minimum=3, maximum=120, singleStep=3, value=72)
        for text, spin in (("Max 2p", self.max_poles), ("Max Q", self.max_slots)):
            spin.setFixedWidth(58)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda _v: self.build_matrix())
            row.addWidget(muted(text))
            row.addWidget(spin)
        self.chk = {}
        for key, text in (("distributed", "Distributed"), ("concentrated", "Concentrated"),
                          ("magnitude", "Color by value")):
            cb = QCheckBox(text, checked=(key != "magnitude"))
            cb.toggled.connect(self.build_matrix)
            self.chk[key] = cb
        # what the cells show: the best fundamental winding factor or the lowest radial force order r = gcd(Q, 2p)
        self.matrix_value = Combo()
        self.matrix_value.addItem("Show kw1", "kw")
        self.matrix_value.addItem("Show Radial Force Order r", "r")
        self.matrix_value.set_short(1, "Show order r")
        self.matrix_value.setFixedWidth(122)
        self.matrix_value.setToolTip(
            "Cell values: the best fundamental winding factor k<sub>w1</sub>, or the lowest spatial order r of the "
            "radial air-gap force waves, r = gcd(Q, 2p) (no load and load). r = 1: unbalanced magnetic pull; r = 2: "
            "oval stator deformation, usually the loudest mode; the higher r, the stiffer the stator against it "
            "(deformation ~ 1/r⁴).")
        self.matrix_value.currentIndexChanged.connect(self.build_matrix)
        row.addWidget(self.matrix_value)
        row.addWidget(self.chk["magnitude"])
        v.addLayout(row)
        row = FlowLayout(spacing=14)
        row.addWidget(self.chk["distributed"])
        row.addWidget(self.chk["concentrated"])
        row.addStretch()
        self.matrix_legend = QLabel()
        self.matrix_legend.setObjectName("small")
        self.matrix_legend.setToolTip("<p>Click a cell to select it, then confirm with <b>Apply to Machine</b>. Dark blue: "
                                      "the current machine. Empty cells: no balanced three-phase winding.</p>")
        row.addWidget(self.matrix_legend)
        v.addLayout(row)

        self.pending_row = QWidget()  # shown once a combination is selected
        apply_row = QHBoxLayout(self.pending_row)
        apply_row.setContentsMargins(0, 0, 0, 0)
        self.pending_label = QLabel()
        self.pending_label.setWordWrap(True)
        apply_row.addWidget(self.pending_label, 1)
        self.apply_btn = QPushButton("Apply to Machine")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.apply_pending)
        apply_row.addWidget(self.apply_btn)
        self.pending_row.hide()
        v.addWidget(self.pending_row)

        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.horizontalHeader().setDefaultSectionSize(41)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.verticalHeader().setFixedWidth(40)
        self.table.verticalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setObjectName("matrix")
        self.table.setShowGrid(False)
        self.table.setItemDelegate(_CellDelegate(self.table))
        self.table.setMinimumHeight(260)
        corner = QLabel("Q \\ 2p", self.table)
        corner.setObjectName("small")
        corner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        corner.setGeometry(0, 0, 40, 23)
        self.table.horizontalHeader().setFixedHeight(23)
        self.table.cellClicked.connect(self._on_cell_clicked)
        v.addWidget(self.table, 1)
        return w

    def _legend_kinds(self) -> list[tuple[str, str]]:
        return [("integer", "Integer q"), ("fractional", "Fractional q"), ("concentrated", "Concentrated")]

    def build_matrix(self, *_) -> None:
        self._matrix_dirty = False
        self.matrix_legend.setText("&nbsp;&nbsp; ".join(
            f"<span style='color:{cell_colors(k)[0]}; font-size:15px'>■</span> {name}" for k, name in self._legend_kinds()))
        slots_list = list(range(3, self.max_slots.value() + 1, 3))
        poles_list = list(range(2, self.max_poles.value() + 1, 2))
        self._matrix_axes = (slots_list, poles_list)
        flags = (self.chk["distributed"].isChecked(), self.chk["concentrated"].isChecked())
        by_kw = self.chk["magnitude"].isChecked()
        show_r = self.matrix_value.currentData() == "r"

        t = self.table
        t.clear()
        t.setRowCount(len(slots_list))
        t.setColumnCount(len(poles_list))
        t.setHorizontalHeaderLabels([str(p) for p in poles_list])
        t.setVerticalHeaderLabels([str(q) for q in slots_list])
        bold = QFont()
        bold.setBold(True)
        for r, q in enumerate(slots_list):
            for c, p in enumerate(poles_list):
                cell = evaluate_cell(q, p, *flags)
                valid = cell.kind not in ("unbalanced", "unselected")
                order = radial_force_order(q, p)
                text = (str(order) if show_r else f"{cell.kw:.3f}".lstrip("0")) if valid else ""
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                bg, fg = cell_colors(cell.kind)
                if by_kw and valid and show_r:  # r = 1 red, 2 orange, 3 amber, 4 / 5 light green, ≥ 6 green
                    bg_q, fg = QColor(ORDER_COLORS[min(order, len(ORDER_COLORS)) - 1]), "#FFFFFF"
                elif by_kw and valid:
                    x = max(0.0, min(1.0, (cell.kw - 0.80) / 0.20))  # heat map like the HTML tool
                    bg_q, fg = QColor.fromHslF(((260 + 130 * x) % 360) / 360, 0.6 + 0.4 * x, 0.25 + 0.35 * x), "#FFFFFF"
                else:
                    bg_q = QColor(bg)
                if (q, p) == (self.slots, self.poles):
                    bg_q, fg = QColor(theme.current().accent), theme.current().accent_text
                    item.setFont(bold)
                if self._pending and (q, p) == self._pending[:2]:
                    bg_q, fg = QColor(theme.current().highlight), "#16202E"
                    item.setFont(bold)
                item.setBackground(QBrush(bg_q))
                item.setForeground(QBrush(QColor(fg)))
                item.setToolTip(f"Q = {q}, 2p = {p}: {cell.kind}"
                                + (f", y = {cell.coil_span}, kw1 = {cell.kw:.3f}, radial force order r = {order}"
                                   if valid else ""))
                item.setData(Qt.ItemDataRole.UserRole, cell.coil_span if valid else None)
                t.setItem(r, c, item)

    def _say_pending(self, text: str) -> None:
        self.pending_label.setText(text)
        self.apply_btn.setVisible(self._pending is not None)
        self.pending_row.setVisible(bool(text))

    def _on_cell_clicked(self, row: int, col: int) -> None:
        """Select a combination; it is only applied after confirming with the button."""
        y = self.table.item(row, col).data(Qt.ItemDataRole.UserRole)
        if y is None:
            return
        slots, poles = self._matrix_axes[0][row], self._matrix_axes[1][col]
        if (slots, poles) == (self.slots, self.poles):
            self._pending = None
            self._say_pending(f"Q = {slots}, 2p = {poles} is already used by the machine.")
        else:
            self._pending = (slots, poles, y)
            kind = self.table.item(row, col).toolTip().split(": ")[1].split(",")[0]
            cell = evaluate_cell(slots, poles, self.chk["distributed"].isChecked(), self.chk["concentrated"].isChecked())
            self._say_pending(
                f"Selected: <b>Q = {slots} slots, 2p = {poles} poles</b> ({kind}, kw1 = {cell.kw:.3f}, radial force "
                f"order r = {radial_force_order(slots, poles)}). Press <b>Apply to Machine</b> to change the stator."
            )
        self.apply_btn.setEnabled(self._pending is not None)
        self.build_matrix()

    def apply_pending(self) -> None:
        if self._pending is None:
            return
        slots, poles, y = self._pending
        self._pending = None
        self.apply_btn.setEnabled(False)
        self._last_set = None
        self.config_selected.emit(slots, poles)
        if self._last_set is not None and self._last_set != (slots, poles):  # the machine kept its configuration
            self._say_pending(f"Not applied: the machine keeps Q = {self._last_set[0]}, "
                                       f"2p = {self._last_set[1]}.")
            self.build_matrix()
            return
        self._say_pending(f"Applied Q = {slots}, 2p = {poles} to the machine.")
        self.set_config(slots, poles, y)
        self.build_matrix()
