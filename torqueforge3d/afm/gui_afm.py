"""Axial-flux machines (AFM) in the TorqueForge 3D window, in the input tabs of TorqueForge.

The machine class switch (Topology step) turns the main window into the axial-flux workflow; the steps stay those of
the radial-flux machines and most of their tabs are used as they are (:class:`torqueforge3d.gui.Flux3dExtension`):

* **Topology** – the AFM topologies (schematic buttons) and their options (:class:`AfmTopologyPage`);
* **Geometry** – *Stator* and *Rotor* forms of the AFM (:data:`.params.STATOR_PARAMS`, :data:`.params.ROTOR_PARAMS`)
  and the *Pole/Slot Matrix* with the concentrated (tooth-coil) windings only
  (:class:`ConcentratedWindingPanel`); hovering or editing a dimension shows it in the views;
* **Windings**, **Materials**, **Operating Point**, **Calibration**, **FEMM**, **Display** – the TorqueForge tabs
  (turns, parallel paths, fill factor, connection, phase resistance; the material database; current, current angle,
  speed, temperatures; …): read and written through :mod:`.evaluation` (:func:`.evaluation.shared_values`,
  :func:`.evaluation.shared_updates`);
* **Analyses** – the TorqueForge cards *Single position*, *Rotor rotation* and *Open circuit* plus the *Model* card
  (2.5D / 3D / both) of the AFM.

:class:`AfmWorkspace` owns the AFM forms, the views (Cross-Section: unrolled axial section and front views; 3D Model;
Winding; Results) and the runs: 2.5D (FEMM slices) in a ``QThread``, 3D (NGSolve) in a separate process
(:mod:`.worker`); the window stores :meth:`AfmWorkspace.settings` under the key ``"afm"`` of the project inputs.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QPointF, QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shapely.geometry import box

from torqueforge.femm.settings import ANALYSIS_PARAMS as TF_ANALYSIS_PARAMS
from torqueforge.gui import theme
from torqueforge.gui.analysis_style import STYLE as ANALYSIS_STYLE
from torqueforge.gui.plot_toolbar import PlotCard
from torqueforge.gui.widgets import DoubleSpin, ElidedLabel, IntSpin, LazyCanvas, ParamForm
from torqueforge.gui.winding_panel import WindingPanel
from torqueforge.slot_fill import SlotSection
from torqueforge.winding import coil_span_options, is_balanced, span_description, winding_factor

from ..evaluation3d import plain as _plain
from ..report3d import SOLVER_LABEL
from ..results3d import Flux3dResultsView
from ..workspace3d import Extras3dMixin, apply_sections, form_sections
from .evaluation import (  # noqa: F401 – re-exported for the window
    GAP_POINTS,
    NOT_RESULT_KEYS,
    PROJECT_KEY,
    STUDIES,
    AfmEvaluation,
    assemble,
    mean_turn_length,
    shared_updates,
    solvers,
    studies,
)
from .geometry import build_afm
from .params import (
    MESH3D_KEYS,
    MESH3D_PRESETS,
    ROTOR_PARAMS,
    SOLVER_PARAMS,
    STATOR_PARAMS,
    TOPOLOGIES,
    TOPOLOGY_LABEL,
    TOPOLOGY_PARAMS,
    coil_width,
    default_params,
    skew_warning,
    winding_warning,
    with_mesh_preset,
)
from .positions import position_maps, solved_positions
from .study import hybrid_reference
from .surface import afm_surface_mesh
from .views import COLORS, PHASE_COLORS, coil_color, draw_radius, plot_layer, plot_section

MACHINE_CLASSES = (("radial", "Radial Flux"), ("axial", "Axial Flux"), ("transverse", "Transverse Flux"))
TOPOLOGY_OPTIONS = tuple(q for q in TOPOLOGY_PARAMS if q.key != "topology")
TOPOLOGY_TIPS = {
    "sssr": "One rotor disc (back iron + magnets) facing one slotted stator with a yoke",
    "double_rotor": "A stator between two rotors (two air gaps): yokeless with segmented teeth or with a yoke",
    "double_stator": "A rotor between two slotted stators: coreless (magnets magnetised through) or with an iron core",
    "multistack": "Several stator discs and rotors stacked: rotors at both ends (with back iron) or stators at both "
                  "ends (with a yoke) – see the option below",
}
STUDY_STYLE = {s: style for s, _run, style, _n in STUDIES}
STUDY_TITLE = {s: ANALYSIS_STYLE[style][2] for s, style in STUDY_STYLE.items()}
# the single position: TorqueForge took it out of its Analyses tab (a rotation gives the same and more), the AFM
# keeps it in a card of its own – one 3D solution instead of the positions of a rotation
STATIC_PARAM = replace(next(q for q in TF_ANALYSIS_PARAMS if q.key == "run_static"),
                       help="One magnetostatic solution of the axial-flux model at the rotor position (Solver tab) and "
                            "current (Operating Point tab): torque, flux linkages, air-gap field and the field plots "
                            "– the quickest look at a 3D model (one solution instead of the positions of a rotation).")
ICON_SIZE = QSize(112, 76)  # topology schematics
MAX_Q = 0.5  # slots per pole and phase of the tooth-coil windings in the Pole/Slot Matrix
MESH3D_PRESET_TIP = "Set by the 3D mesh preset – click to edit (the preset becomes Custom)."
# the views of the axial-flux class in the main window's right-hand tabs
VIEW_NAMES = ("Cross-Section", "3D Model", "Winding", "Results")


def scroll_area(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


def _hint(text: str, name: str = "hint") -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setObjectName(name)
    return lab


# ---------------------------------------------------------------------------------------------------- shared inputs


# ---------------------------------------------------------------------------------------------------- machine class
class MachineClassSwitch(QWidget):
    """Radial Flux | Axial Flux | Transverse Flux. ``changed(class)`` on a click; :meth:`set_value` without a signal."""

    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("segments")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(1, 1, 1, 1)
        row.setSpacing(1)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        tips = {"radial": "Radial-flux machines: the TorqueForge workflow (cross-section, FEMM analyses)",
                "axial": "Axial-flux machines: discs along the axis – 2.5D (FEMM slices) and 3D (NGSolve) analyses",
                "transverse": "Transverse-flux machines: hoop coil and U-, UI- or claw-pole cores – 3D (NGSolve) "
                              "analyses of one phase, three phases by superposition"}
        for key, text in MACHINE_CLASSES:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setObjectName("segment")
            b.setToolTip(tips[key])
            self.group.addButton(b)
            self.buttons[key] = b
            b.clicked.connect(lambda _c=False, k=key: self.changed.emit(k))
            row.addWidget(b, 1)
        self.set_value("radial")

    def value(self) -> str:
        return next(k for k, b in self.buttons.items() if b.isChecked())

    def set_value(self, key: str) -> None:
        with QSignalBlocker(self.group):
            self.buttons[key].setChecked(True)


# ---------------------------------------------------------------------------------------------------- schematics
@functools.lru_cache(maxsize=64)
def _stack(topology: str, stator_yoke: str, rotor_core: str, n_stators: int, stack_ends: str = "rotors") -> tuple:
    """Layers (kind, thickness, magnet direction) of a topology with the default dimensions, bottom to top."""
    p = default_params(topology) | {"stator_yoke": stator_yoke, "rotor_core": rotor_core, "n_stators": n_stators,
                                    "stack_ends": stack_ends}
    m = build_afm(p)
    return tuple((la.kind, la.thickness, la.mag_dir) for la in m.layers if la.kind != "end")


def topology_icon(topology: str, options: dict, size: QSize = ICON_SIZE) -> QIcon:
    """Schematic axial section of a topology (z up): back irons, magnets N/S, teeth with coils, shoes, air gaps."""
    stack = _stack(topology, str(options.get("stator_yoke", "yokeless")), str(options.get("rotor_core", "coreless")),
                   int(options.get("n_stators", 2)), str(options.get("stack_ends", "rotors")))
    w, h = 2 * size.width(), 2 * size.height()
    pm = QPixmap(w, h)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    total = sum(t for _k, t, _d in stack)
    heights = [max(t, 0.05 * total) if k == "gap" else t for k, t, _d in stack]
    k_y = 0.94 * h / sum(heights)
    x0, width = 0.04 * w, 0.92 * w
    y = h - 0.03 * h
    edge = QPen(QColor("#334155"), 1.2)

    def rect(xa, xb, ya, yb, color):
        p.setPen(edge)
        p.setBrush(QColor(color))
        p.drawRect(QRectF(x0 + xa * width, ya, (xb - xa) * width, yb - ya))

    for (kind, _t, mag), hh in zip(stack, heights, strict=True):
        y1, y0 = y, y - hh * k_y
        if kind in ("rotor_yoke", "rotor_core"):
            rect(0, 1, y0, y1, COLORS["riron"])
        elif kind == "stator_yoke":
            rect(0, 1, y0, y1, COLORS["siron"])
        elif kind == "magnet":
            for j in range(4):
                north = mag * (1 if j % 2 == 0 else -1) > 0
                rect(j / 4 + 0.025, (j + 1) / 4 - 0.025, y0, y1, COLORS["N" if north else "S"])
        elif kind in ("coil", "shoe"):
            rect(0, 1, y0, y1, COLORS["siron"])
            for j in range(4):
                c = (j + 0.5) / 4
                if kind == "coil":
                    rect(c - 0.07, c, y0, y1, coil_color(PHASE_COLORS, j % 3, -1))  # two coil sides per slot
                    rect(c, c + 0.07, y0, y1, coil_color(PHASE_COLORS, (j + 1) % 3, 1))
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#FFFFFF"))
                    p.drawRect(QRectF(x0 + (c - 0.03) * width, y0 - 1, 0.06 * width, y1 - y0 + 2))
        y = y0
    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------------------------------- topology step
class AfmTopologyPage(QWidget):
    """The AFM part of the Topology step: topology buttons (schematic axial sections) and the options.
    ``changed(key)`` on every user edit (``"topology"`` for the buttons)."""

    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._topology = "sssr"
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        head = QLabel("Arrangement")
        head.setObjectName("sectionHead")
        head.setToolTip("<p>Axial-flux machine: stator and rotor discs along the axis, surface magnets and tooth coils. "
                        "Choose how the discs are stacked; the schematics show the axial section (axis upwards). "
                        "A new topology keeps the dimensions, the winding and the materials.</p>")
        v.addWidget(head)
        grid = QGridLayout()
        grid.setSpacing(10)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QToolButton] = {}
        for i, (key, label) in enumerate(TOPOLOGIES):
            b = QToolButton()
            b.setObjectName("tile")
            b.setCheckable(True)
            b.setText(label.replace(", ", ",\n").replace(" (", "\n("))  # two lines: two buttons side by side
            b.setToolTip(f"{label}: {TOPOLOGY_TIPS[key]}")
            b.setIconSize(ICON_SIZE)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            b.setMinimumHeight(128)
            b.clicked.connect(lambda _c=False, k=key: self.select(k))
            self.group.addButton(b)
            self.buttons[key] = b
            grid.addWidget(b, i // 2, i % 2)
        v.addLayout(grid)
        v.addSpacing(10)
        self.form = ParamForm(TOPOLOGY_OPTIONS)
        self.form.changed.connect(self._on_form_changed)
        v.addWidget(self.form)
        self.info = _hint("")
        v.addWidget(self.info)
        self.set_values(default_params())

    @property
    def topology(self) -> str:
        return self._topology

    def values(self) -> dict:
        return {"topology": self._topology} | self.form.values()

    def set_values(self, p: dict) -> None:
        """Topology and options from ``p`` (missing: kept), without ``changed``."""
        top = p.get("topology", self._topology)
        self._topology = top if top in TOPOLOGY_LABEL else "sssr"
        self.form.set_values(p)
        self._sync()

    def select(self, key: str) -> None:
        if key == self._topology:
            self.buttons[key].setChecked(True)
            return
        self._topology = key
        self._sync()
        self.changed.emit("topology")

    def _on_form_changed(self, key: str) -> None:
        self.form.update_visibility(self.values())
        self._update_icons()
        self.changed.emit(key)

    def _sync(self) -> None:
        with QSignalBlocker(self.group):
            self.buttons[self._topology].setChecked(True)
        self.form.update_visibility(self.values())
        self._update_icons()

    def _update_icons(self) -> None:
        opts = self.form.values()
        for key, b in self.buttons.items():
            try:
                b.setIcon(topology_icon(key, opts))
            except Exception:  # noqa: BLE001 – a schematic is not worth an error
                b.setIcon(QIcon())


# ---------------------------------------------------------------------------------------------------- winding
def afm_slot_section(p: dict) -> SlotSection | None:
    """One slot of the AFM (at the mean radius) for the slot-fill view: two coil sides of width (b_s − clearance)/2
    and height h_s, the slot opening (tooth shoes) at the air gap, the neighbouring teeth and the yoke."""
    try:
        q = int(p["N_slot"])
        b_s, h_s, c = float(p["b_s"]), float(p["h_s"]), float(p["coil_clearance"])
        h0 = float(p.get("h_s0", 0.0))
        b0 = float(p.get("b_s0", b_s)) if h0 > 0 else b_s
        pitch = math.pi * (float(p["R_i"]) + float(p["R_o"])) / q
        w = coil_width(p)
        if w <= 0 or pitch <= b_s:
            return None
        top = h0 + h_s
        left, right = box(-b_s / 2, h0, -c / 2, top), box(c / 2, h0, b_s / 2, top)
        iron = box(-pitch, 0.0, pitch, top + 0.4 * h_s).difference(box(-b_s / 2, h0, b_s / 2, top))
        opening = box(-b0 / 2, 0.0, b0 / 2, h0) if h0 > 0 else box(-b_s / 2, -1e-3, b_s / 2, 0.0)
        iron = iron.difference(opening)
        return SlotSection(left, right, iron, opening, "parallel_slot", True)
    except (KeyError, ValueError, ZeroDivisionError):
        return None


class ConcentratedWindingPanel(WindingPanel):
    """The TorqueForge winding view and Pole/Slot Matrix with the concentrated (tooth-coil) windings of
    the AFM only: coil span y = 1, the matrix without the distributed windings."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.chk["distributed"].setChecked(False)
        self.chk["distributed"].setVisible(False)
        self.chk["concentrated"].setChecked(True)
        self.chk["concentrated"].setVisible(False)
        self.span_combo.setToolTip("Tooth-coil winding: one coil around every tooth, coil span y = 1")
        self.matrix_legend.setToolTip("<p>Click a cell to select it, then confirm with <b>Apply to Machine</b>. Dark blue: "
                                      "the current machine. Empty cells: no balanced winding, or q &gt; ½ (a distributed "
                                      "winding, not for tooth coils).</p>")

    def _legend_kinds(self) -> list[tuple[str, str]]:
        return [("concentrated", "Tooth coils (y = 1)")]

    def build_matrix(self, *_) -> None:
        """The TorqueForge matrix of the tooth-coil windings, without the combinations of distributed windings:
        q = Q / (2p·m) > ½ (more than one slot per two poles and phase – a coil around one tooth spans only a small
        part of the pole pitch there) is greyed and cannot be selected."""
        super().build_matrix()
        from PySide6.QtGui import QBrush

        from torqueforge.gui.winding_panel import cell_colors

        bg, fg = cell_colors("unselected")
        slots_list, poles_list = self._matrix_axes
        for r, q in enumerate(slots_list):
            for c, poles in enumerate(poles_list):
                item = self.table.item(r, c)
                if item is None or q / (3 * poles) <= MAX_Q + 1e-9 or not is_balanced(q, poles):
                    continue
                item.setData(Qt.ItemDataRole.UserRole, None)
                item.setToolTip(f"Q = {q}, 2p = {poles}: q = {q / (3 * poles):.3g} > ½ – a distributed winding, "
                                "not a tooth-coil winding")
                if (q, poles) != (self.slots, self.poles):
                    item.setText("")
                    item.setBackground(QBrush(QColor(bg)))
                    item.setForeground(QBrush(QColor(fg)))

    def set_config(self, slots: int, poles: int, coil_span: int | None = None) -> None:
        """As the TorqueForge panel, but only the coil span 1 is offered."""
        if (slots, poles) == (self.slots, self.poles) and coil_span is None:
            return
        self.slots, self.poles = slots, poles
        self.config_label.setText(f"Q = {slots} slots, 2p = {poles} poles")
        with QSignalBlocker(self.span_combo):
            self.span_combo.clear()
            if is_balanced(slots, poles):
                kw = dict(coil_span_options(slots, poles)).get(1) or winding_factor(slots, poles, 1)
                self.span_combo.addItem(f"y = 1  |  kw1 = {kw:.4f}  (tooth coils, {span_description(slots, poles, 1)})",
                                        1)
        self._matrix_dirty = True
        self._recompute()
        if self._matrix_visible:
            self.build_matrix()


# ---------------------------------------------------------------------------------------------------- views
class AfmSectionView(QWidget):
    """Cross-Section view of the AFM: the unrolled axial section at a selectable radius and the front views of a
    magnet and a coil layer, with the dimension overlay of the hovered / edited input."""

    radius_changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 10, 20, 20)
        v.setSpacing(8)
        self.info = ElidedLabel("")
        theme.set_kind(self.info, "info")
        v.addWidget(self.info)
        self.metrics = QLabel(self)  # (the key figures: tooltip of the status line)
        self.metrics.hide()
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(QLabel("Section radius"))
        self.radius_slider = QSlider(Qt.Orientation.Horizontal)
        self.radius_slider.setRange(0, 1000)
        self.radius_slider.setValue(500)
        self.radius_slider.setToolTip("Radius of the unrolled axial section: R_i (left) … R_o (right)")
        self.radius_slider.valueChanged.connect(self._on_slider)
        row.addWidget(self.radius_slider, 1)
        self.radius_spin = DoubleSpin()
        self.radius_spin.setDecimals(1)
        self.radius_spin.setSuffix(" mm")
        self.radius_spin.setKeyboardTracking(False)
        self.radius_spin.valueChanged.connect(self._on_radius_spin)
        row.addWidget(self.radius_spin)
        self._radii = (60.0, 100.0)
        self.figure = Figure(layout="constrained")
        self.canvas = LazyCanvas(self.figure)
        self.card = PlotCard(self.canvas, title=False)
        self.card.layout().insertLayout(1, row)
        v.addWidget(self.card, 1)
        self.model = None
        self.section = None  # intervals of the drawn section
        self.ax_section = None
        self.front: list[tuple] = []  # (axes, layer index) of the front views
        self._dim_artists: list = []
        self._section_artists: list = []  # the artists of the section (replaced when only the radius changes)
        self._arcs: list = []  # the radius arcs of the front views
        self._style: dict = {}

    def set_radii(self, r_i: float, r_o: float) -> None:
        """Range of the section radius (the slider position stays relative)."""
        self._radii = (float(r_i), float(r_o))
        with QSignalBlocker(self.radius_spin):
            self.radius_spin.setRange(min(r_i, r_o), max(r_i, r_o))
            self.radius_spin.setValue(self.radius())

    def radius(self) -> float:
        r_i, r_o = self._radii
        return r_i + (r_o - r_i) * self.radius_slider.value() / 1000

    def _on_slider(self, _v: int) -> None:
        with QSignalBlocker(self.radius_spin):
            self.radius_spin.setValue(self.radius())
        self.radius_changed.emit()

    def _on_radius_spin(self, r: float) -> None:
        r_i, r_o = self._radii
        with QSignalBlocker(self.radius_slider):
            self.radius_slider.setValue(round(1000 * (r - r_i) / (r_o - r_i)) if r_o > r_i else 500)
        self.radius_changed.emit()

    def draw(self, m, error: str = "", *, colors: dict | None = None, by_phase: bool = True, labels: bool = True,
             magdir: bool = True, grid: bool = False) -> None:
        """Axial section at the chosen radius and the front views of a magnet and a coil layer of the model ``m``
        (None: the error text instead)."""
        from .section import model_section

        fig = self.figure
        fig.clear()
        fig.set_layout_engine("constrained")
        self._dim_artists = []
        self._section_artists, self._arcs = [], []
        self._style = {"colors": colors, "by_phase": by_phase, "labels": labels, "magdir": magdir}
        self.model, self.section, self.ax_section, self.front = m, None, None, []
        if m is None:
            ax = fig.add_subplot()
            ax.axis("off")
            ax.text(0.5, 0.5, f"Invalid inputs: {error}", ha="center", va="center", wrap=True, color="#B3201A",
                    transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        r = self.radius()
        self.section = model_section(m, r)
        gs = fig.add_gridspec(2, 2, height_ratios=(1.2, 1.0))
        self.ax_section = fig.add_subplot(gs[0, :])
        self._section_artists = plot_section(m, self.ax_section, r, sec=self.section, **self._style)
        picks = [next((i for i, la in enumerate(m.layers) if la.kind == kind), None) for kind in ("magnet", "coil")]
        for col, i in enumerate(picks):
            ax = fig.add_subplot(gs[1, col])
            if i is not None:
                plot_layer(m, ax, i, colors=colors, by_phase=by_phase)
                self._arcs.append(draw_radius(m, ax, r)[-1])  # radius of the section
                self.front.append((ax, i))
        for ax in fig.axes:
            if grid:
                ax.grid(True, alpha=0.4)
        self.canvas.draw_idle()

    def update_radius(self) -> bool:
        """Only the section and the radius arcs for a new radius (the front views stay; no new layout – fast while
        the slider is dragged). False if there is nothing drawn to update (then :meth:`draw`)."""
        from .section import model_section

        m = self.model
        if m is None or self.ax_section is None or not self._section_artists:
            return False
        r = self.radius()
        for a in self._section_artists:
            a.remove()
        self.section = model_section(m, r)
        self._section_artists = plot_section(m, self.ax_section, r, sec=self.section, **self._style)
        ang = np.linspace(0, math.radians(m.sector_deg if not m.full else 360.0), 120)
        for arc in self._arcs:
            arc.set_data(r * np.cos(ang), r * np.sin(ang))
        self.figure.set_layout_engine("none")  # keep the axes where they are (the next full draw lays out again)
        return True

    def show_dimension(self, key: str, draw: bool = True) -> None:
        """Replace the overlay by the dimension (or the component) of ``key`` ("" – none)."""
        from torqueforge.dimensions import draw_dimensions

        from .dimensions import front_dims, section_dims

        for a in self._dim_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass
        self._dim_artists = []
        m = self.model
        if key and m is not None and self.ax_section is not None:
            targets = [(self.ax_section, lambda: section_dims(m, self.section, self.radius(), key))]
            targets += [(ax, lambda i=i: front_dims(m, i, key)) for ax, i in self.front]
            for ax, dims in targets:
                xlim, ylim = ax.get_xlim(), ax.get_ylim()  # the overlay must not rescale the view
                try:
                    self._dim_artists += draw_dimensions(ax, dims())
                except Exception:  # noqa: BLE001,S110 – an overlay is not worth an error
                    pass
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
        if draw:
            self.canvas.draw_idle()


class Afm3dView(QWidget):
    """3D Model view of the AFM: one sector or the full machine, magnet segments (display), the 3D viewer."""

    changed = Signal()  # sector / full machine, magnet segments

    def __init__(self, parent: QWidget | None = None):
        from torqueforge3d.gui import View3D

        super().__init__(parent)
        from torqueforge.gui.look import Segments

        from .component_menu import ComponentButton

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.view3d = View3D()
        self.view3d.field_check.setVisible(False)  # no |B| display for the AFM models
        extent = Segments((("sector", "One sector", "The smallest symmetric sector (the modelled part)"),
                           ("full", "Full machine", "All sectors around the axis (360°)")), stretch=True)
        self.sector_group = extent.group
        self.sector_group.idToggled.connect(lambda _i, on: on and self.changed.emit())
        self.view3d.menu_top.addWidget(extent)
        row = QHBoxLayout()
        lab = QLabel("Magnet segments")
        lab.setObjectName("hint")
        lab.setToolTip("Magnets drawn in segments (display only; the analyses use whole magnets)")
        row.addWidget(lab, 1)
        self.seg_spins = []
        for text, tip in (("width", "Segments across the magnet width (circumferential)"),
                          ("radial", "Segments along the radius")):
            s = IntSpin()
            s.setRange(1, 20)
            s.setPrefix(f"{text} ")
            s.setToolTip(tip)
            s.setKeyboardTracking(False)
            s.setFixedWidth(76)
            s.valueChanged.connect(lambda _v: self.changed.emit())
            self.seg_spins.append(s)
            row.addWidget(s)
        self.view3d.card.menu.addLayout(row)
        self.components = ComponentButton()
        self.components.changed.connect(self.changed.emit)
        self.view3d.add_components(self.components)
        self.view3d.explode_slider.setToolTip("Exploded view: the discs move apart along the axis, then the magnets "
                                              "and the tooth shoes lift off, then the coils slide off their teeth, "
                                              "finally the parts move outwards level by level, like terraces")
        v.addWidget(self.view3d, 1)

    def full(self) -> bool:
        return self.sector_group.checkedId() == 1

    def magnet_segments(self) -> tuple[int, int]:
        return tuple(s.value() for s in self.seg_spins)

    def hidden(self) -> set[str]:
        """Keys of the hidden components (:mod:`.components`)."""
        return set(self.components.hidden)

    def settings(self) -> dict:
        return {"full": self.full(), "magnet_segments": list(self.magnet_segments()), "view3d": self.view3d.settings(),
                "hidden": sorted(self.components.hidden)}

    def apply_settings(self, values: dict) -> None:
        self.components.set_hidden(values.get("hidden") or ())
        with QSignalBlocker(self.sector_group):
            self.sector_group.button(1 if values.get("full") else 0).setChecked(True)
        segs = list(values.get("magnet_segments") or (1, 1))[:2]
        for s, n in zip(self.seg_spins, segs + [1] * (2 - len(segs)), strict=True):
            with QSignalBlocker(s):
                s.setValue(max(1, int(n)))
        v3 = dict(values.get("view3d") or {})
        self.view3d.apply_settings({"opacity": {c: 1.0 for c in self.view3d.opacity} | dict(v3.get("opacity") or {}),
                                    "explode": v3.get("explode", 0.0)})


class AfmResultsView(Flux3dResultsView):
    """Results view of the AFM: status, Stop, export; Table (the sections of the radial-flux table), Graphs and Field
    (2.5D slices and 3D model; the demagnetisation check on the 3D model) –
    :class:`torqueforge3d.results3d.Flux3dResultsView`."""

    is_afm = True


MODELS = (  # the model switch of the Analyses step: key, button text, tooltip
    ("slices", "2.5D slices\n(FEMM)", ("Planar FEMM models of circumferential sections at several radii, unrolled – "
                                       "seconds per rotor position")),
    ("fem3d", "3D model\n(NGSolve)", ("NGSolve magnetostatics of the modelled sector with end turns and radial edges – "
                                     "about 5 … 60 s per rotor position")),
    ("hybrid", "Hybrid\n(2.5D + 3D)", ("The 2.5D model at every rotor position, corrected with the 3D model at one or "
                                        "two positions (torque factor, ψ_d / ψ_q offsets) – about the time of the "
                                        "2.5D model plus two 3D solutions")),
    ("both", "Both\n(compared)", "2.5D, then 3D, compared in the Results view (ratio 3D / 2.5D)"),
)
MODEL_ICON = QSize(64, 40)


def model_icon(key: str, size: QSize = MODEL_ICON) -> QIcon:
    """Pictogram of a model: 2.5D – a disc sector with the slices (arcs at their radii); 3D – the discs of the
    machine in perspective; both – the two side by side."""
    from PySide6.QtGui import QPainterPath

    w, h = 2 * size.width(), 2 * size.height()
    pm = QPixmap(w, h)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    edge = QPen(QColor("#334155"), 1.6)

    def slices(x0: float, y0: float, sw: float, sh: float) -> None:
        cx, cy = x0 + 0.08 * sw, y0 + 0.95 * sh  # the axis at the lower left
        r_i, r_o = 0.42 * min(sw, sh / 0.95), 0.92 * min(sw, sh / 0.95)
        path = QPainterPath()
        path.arcMoveTo(QRectF(cx - r_o, cy - r_o, 2 * r_o, 2 * r_o), 0)
        path.arcTo(QRectF(cx - r_o, cy - r_o, 2 * r_o, 2 * r_o), 0, 90)
        path.arcTo(QRectF(cx - r_i, cy - r_i, 2 * r_i, 2 * r_i), 90, -90)
        path.closeSubpath()
        p.setPen(edge)
        p.setBrush(QColor(COLORS["siron"]))
        p.drawPath(path)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for k in range(3):  # the slices at the mid radii of equal sections
            r = r_i + (k + 0.5) / 3 * (r_o - r_i)
            p.setPen(QPen(QColor("#E08A2E"), 3.2))
            p.drawArc(QRectF(cx - r, cy - r, 2 * r, 2 * r), 0, 90 * 16)

    def discs(x0: float, y0: float, sw: float, sh: float) -> None:
        rx, ry = 0.46 * sw, 0.16 * sh
        cx = x0 + 0.5 * sw
        layers = (("riron", 0.13), ("N", 0.07), ("siron", 0.22), ("S", 0.07), ("riron", 0.13))
        y = y0 + sh - ry - 2
        for name, t in layers:  # from the bottom up: side band, then the top ellipse
            th = t * sh
            col = QColor(COLORS[name] if name in COLORS else COLORS["siron"])
            band = QPainterPath()
            band.moveTo(cx - rx, y)
            band.arcTo(QRectF(cx - rx, y - ry, 2 * rx, 2 * ry), 180, 180)
            band.lineTo(cx + rx, y - th)
            band.arcTo(QRectF(cx - rx, y - th - ry, 2 * rx, 2 * ry), 0, -180)
            band.closeSubpath()
            p.setPen(edge)
            p.setBrush(col.darker(115))
            p.drawPath(band)
            y -= th + 0.03 * sh
        p.setBrush(QColor(COLORS["riron"]))
        p.drawEllipse(QRectF(cx - rx, y + 0.03 * sh - ry, 2 * rx, 2 * ry))
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(cx - 0.4 * rx, y + 0.03 * sh - 0.4 * ry, 0.8 * rx, 0.8 * ry))

    if key == "slices":
        slices(0.2 * w, 0.04 * h, 0.6 * w, 0.92 * h)
    elif key == "fem3d":
        discs(0.15 * w, 0.02 * h, 0.7 * w, 0.96 * h)
    elif key == "hybrid":  # the slices, corrected by a small 3D model (arrow)
        slices(0.04 * w, 0.06 * h, 0.58 * w, 0.9 * h)
        discs(0.66 * w, 0.02 * h, 0.32 * w, 0.5 * h)
        p.setPen(QPen(QColor("#334155"), 3.0))
        x0, y0, x1, y1 = 0.80 * w, 0.58 * h, 0.58 * w, 0.82 * h
        p.drawLine(QPointF(x0, y0), QPointF(x1, y1))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + 0.07 * w, y1 - 0.01 * h))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + 0.015 * w, y1 - 0.11 * h))
    else:
        slices(0.02 * w, 0.2 * h, 0.42 * w, 0.62 * h)
        discs(0.52 * w, 0.06 * h, 0.46 * w, 0.9 * h)
    p.end()
    return QIcon(pm)


class ModelSwitch(QWidget):
    """The model of the analyses as pictogram buttons (like the topologies); writes the ``solver`` entry of its
    form and emits the form's ``changed("solver")``."""

    def __init__(self, form: ParamForm, parent: QWidget | None = None):
        super().__init__(parent)
        self.form = form
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(6)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QToolButton] = {}
        for key, text, tip in MODELS:
            b = QToolButton()
            b.setObjectName("tile")
            b.setCheckable(True)
            b.setText(text)
            b.setToolTip(tip)
            b.setIcon(model_icon(key))
            b.setIconSize(MODEL_ICON)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            b.clicked.connect(lambda _c=False, k=key: self.select(k))
            self.group.addButton(b)
            self.buttons[key] = b
            row.addWidget(b)
        self.sync()

    def value(self) -> str:
        return str(self.form.values().get("solver", "slices"))

    def select(self, key: str) -> None:
        if key != self.value():
            self.form.set_values({"solver": key})
            self.form.changed.emit("solver")
        self.sync()

    def sync(self) -> None:
        """The buttons from the form (after it was set from a project or the defaults)."""
        b = self.buttons.get(self.value())
        if b is not None:
            b.setChecked(True)


def model_card() -> tuple[QFrame, ParamForm]:
    """The *Model* part above the analyses (2.5D / 3D / both as pictogram buttons, and their settings)."""
    card = QFrame()
    card.setObjectName("analysisCard")
    cv = QVBoxLayout(card)
    cv.setContentsMargins(0, 4, 0, 12)
    cv.setSpacing(8)
    head = QLabel("Axial-flux model")
    head.setObjectName("sectionHead")
    head.setToolTip("Applies to every analysis below")
    cv.addWidget(head)
    form = ParamForm(SOLVER_PARAMS)
    form._layout.setRowVisible(form._rows["solver"], False)  # chosen with the pictogram buttons
    switch = ModelSwitch(form)
    set_values = form.set_values

    def set_and_sync(values: dict) -> None:  # every way the form is set (project, defaults) updates the buttons
        set_values(values)
        switch.sync()

    form.set_values = set_and_sync
    form.model_switch = switch
    cv.addWidget(switch)
    cv.addWidget(form)
    warn = _hint("", "warning")  # 2.5D of a skewed machine (params.skew_warning)
    warn.setVisible(False)
    theme.set_kind(warn, "warn")
    cv.addWidget(warn)
    form.skew_warning = warn
    return card, form


def static_card():
    """The *Single position* card of the Analyses step (the AFM's own: TorqueForge has none any more) – an analysis
    card as all the others (ring, summary line, Run)."""
    param = STATIC_PARAM
    from torqueforge.gui.analysis_cards import AnalysisCard

    form = ParamForm([param], show_help=lambda _p: False)  # (what it does: in the open card)
    form.layout().setContentsMargins(0, 0, 0, 0)
    form.set_values({"run_static": param.default})
    card = AnalysisCard("static", form, runnable=True)  # the card of every analysis: ring, summary, Run
    card.set_about(param.help or "")
    return card, form


# ---------------------------------------------------------------------------------------------------- runs
class AfmWorkspace(QObject, AfmEvaluation, Extras3dMixin):
    """The axial-flux workflow of the main window ``win``: the AFM forms and views, the model of the current inputs
    (AFM forms + the TorqueForge tabs) and the runs."""

    model_changed = Signal()  # a new model (or None) of the current inputs
    running_changed = Signal(bool)

    def __init__(self, win, parent: QObject | None = None):
        super().__init__(parent)
        self.win = win
        self.topology_page = AfmTopologyPage()
        self.stator_form = ParamForm(STATOR_PARAMS)
        self.rotor_form = ParamForm(ROTOR_PARAMS)
        self.model_card, self.solver_form = model_card()
        self.static_card, self.static_form = static_card()
        self.winding_panel = ConcentratedWindingPanel()
        self.section_view = AfmSectionView()
        self.view3d = Afm3dView()
        self.results_view = AfmResultsView()
        defaults = default_params()
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(defaults)
            form.changed.connect(self._on_changed)
        self.topology_page.changed.connect(self._on_changed)
        self.solver_form.drive_requested.connect(self._on_mesh_customise)
        self.winding_panel.config_selected.connect(self._on_config_selected)
        self.active = False  # shown (machine class "axial")
        self.model = None  # AfmModel of the current inputs (None: invalid)
        self.errors: list[str] = []
        self._init_results()
        self._init_runs()
        self._dirty = {"section": True, "3d": True}
        self._camera_key = None
        self._dim_key = ""
        self._timer = QTimer(self, singleShot=True, interval=120)  # coalesce rapid edits
        self._timer.timeout.connect(self.refresh)
        self._radius_timer = QTimer(self, singleShot=True, interval=0)
        self._radius_timer.timeout.connect(self._apply_radius)
        self.section_view.radius_changed.connect(self._on_radius_changed)
        self.view3d.changed.connect(self._on_model3d_changed)
        self.results_view.shown_changed.connect(self.results_view.show_field)
        self.results_view.stop_requested.connect(self.stop)
        self._update_visibility()

    # ---------------------------------------------------------------- inputs
    def own_values(self) -> dict:
        """The inputs of the AFM forms (topology, stator, rotor, model)."""
        return (self.topology_page.values() | self.stator_form.values() | self.rotor_form.values()
                | self.solver_form.values() | self.static_form.values())

    def params(self) -> dict:
        """All AFM parameters: the AFM forms and the TorqueForge tabs (:func:`.evaluation.assemble`)."""
        return assemble(self.own_values(), form_sections(self.win))

    def set_params(self, values: dict) -> None:
        """Change inputs programmatically (scripts, tests): AFM forms and TorqueForge tabs; everything updates."""
        values = with_mesh_preset(values)
        self.topology_page.set_values(values)
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(values)
        apply_sections(self.win, shared_updates(values))
        self.set_static(values)
        self._update_visibility()
        self.win.extension.afm_inputs_changed()
        self.refresh()

    def set_static(self, values: dict) -> None:
        """The single-position tick from ``run_static`` or the one analysis ``study``."""
        if "run_static" in values:
            self.static_form.set_values({"run_static": bool(values["run_static"])})
        elif "study" in values:
            self.static_form.set_values({"run_static": values["study"] == "static"})

    def reset(self) -> None:
        """Default topology options, dimensions and model settings (the TorqueForge tabs stay)."""
        d = default_params(self.topology_page.topology)
        self.topology_page.set_values(d)
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(d)
        self._update_visibility()
        self.refresh()

    def _update_visibility(self) -> None:
        p = self.own_values()
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.update_visibility(p)
        warn = skew_warning(p)
        self.solver_form.skew_warning.setText(warn)
        self.solver_form.skew_warning.setVisible(bool(warn))
        preset = p.get("mesh3d_quality", "custom") in MESH3D_PRESETS
        for key in MESH3D_KEYS:  # a preset's values are shown, greyed; Custom: editable
            self.solver_form.set_derived(key, preset, MESH3D_PRESET_TIP)

    def _on_mesh_customise(self, key: str) -> None:
        """A greyed 3D mesh value was clicked: the preset becomes Custom (its values stay), the value editable."""
        if key not in MESH3D_KEYS:
            return
        self.solver_form.set_values({"mesh3d_quality": "custom"})
        self._update_visibility()
        w = self.solver_form._widgets.get(key)
        if w is not None:
            w.setFocus()
            w.selectAll()

    def activate(self, on: bool = True) -> None:
        self.active = on
        if on:
            self.refresh()

    def _on_changed(self, key: str) -> None:
        if key == "mesh3d_quality":  # a preset: its values into the three mesh inputs (Custom keeps them)
            preset = MESH3D_PRESETS.get(self.solver_form.values().get("mesh3d_quality"))
            if preset:
                self.solver_form.set_values(preset)
        self._update_visibility()
        if key in ("N_slot", "Zp"):
            self._sync_winding()
            self.win.extension.afm_inputs_changed()  # parallel paths, winding tables
        self.win.show_view_of_edit(None if key in self.solver_form._params else "Cross-Section")
        self.schedule_refresh()

    def schedule_refresh(self) -> None:
        self._timer.start()

    def _on_config_selected(self, slots: int, poles: int) -> None:
        """Slot/pole combination applied in the matrix."""
        self.stator_form.set_values({"N_slot": slots})
        self.rotor_form.set_values({"Zp": poles // 2})
        self._on_changed("Zp")

    def _sync_winding(self) -> None:
        p = self.own_values()
        with QSignalBlocker(self.winding_panel):
            self.winding_panel.set_config(int(p["N_slot"]), 2 * int(p["Zp"]))

    # ---------------------------------------------------------------- model → views
    def refresh(self) -> None:
        """Rebuild the model of the current inputs, check them, update the views and the stale / done marks."""
        self._timer.stop()
        self._sync_winding()
        self.win.extension.couple_currents(self)
        p = self.params()
        m, self.errors = self.build(p)
        self.model = m
        self.section_view.set_radii(float(p["R_i"]), float(p["R_o"]))
        self.winding_panel.set_slot_fill(afm_slot_section(p), float(p["fill_factor"]))
        self.winding_panel.set_connection(int(p["turns"]), int(p["parallel_paths"]), p.get("connection", "star"))
        self._update_infos(p, m)
        self._dirty = {"section": True, "3d": True}
        self.redraw()
        self.update_results_if_shown()
        self._show_stale()
        self.model_changed.emit()

    def visible_view(self) -> str:
        tabs = getattr(self.win, "main_tabs", None)
        w = tabs.currentWidget() if tabs is not None else None
        return {self.section_view: "section", self.view3d: "3d"}.get(w, "")

    def redraw(self) -> None:
        """Draw the visible view if its inputs changed."""
        if not self.active:
            return
        if getattr(self, "_results_dirty", True) and self.results_shown():
            self.update_results_if_shown()
        view = self.visible_view()
        if not self._dirty.get(view, False):
            return
        self._dirty[view] = False
        if view == "section":
            self.draw_section()
        elif view == "3d":
            self.update_3d()

    def _on_radius_changed(self) -> None:
        """The section radius moved: redraw once the queued slider events are through (a fast drag does not pile
        up redraws), and only the section itself when nothing else changed."""
        if not self._radius_timer.isActive():
            self._radius_timer.start()

    def _apply_radius(self) -> None:
        if not self.active or self.visible_view() != "section" or self._dirty.get("section"):
            self._dirty["section"] = True
            self.redraw()
            return
        if not self.section_view.update_radius():
            self._dirty["section"] = True
            self.redraw()
            return
        self.show_dimension(self._dim_key, draw=False)
        self.section_view.canvas.draw_idle()

    def _on_model3d_changed(self) -> None:
        self._dirty["3d"] = True
        self.redraw()

    def draw_section(self) -> None:
        win = self.win
        checks = getattr(win, "checks", {})
        on = lambda k, d=True: checks[k].isChecked() if k in checks else d
        colors = win.colors.colors if hasattr(win, "colors") else None
        self.results_view.field_view.colors = colors
        self.section_view.draw(self.model, " ".join(self.errors), colors=colors, by_phase=on("phases"),
                               labels=on("phase_labels"), magdir=on("magdir"), grid=on("grid", False))
        self.show_dimension(self._dim_key, draw=False)
        self.section_view.canvas.draw_idle()

    def show_dimension(self, key: str, draw: bool = True) -> None:
        """Dimension overlay of the hovered / edited input (``win`` decides; "" – none)."""
        self._dim_key = key
        checks = getattr(self.win, "checks", {})
        shown = key if "dims" not in checks or checks["dims"].isChecked() else ""
        self.section_view.show_dimension(shown, draw)

    def update_3d(self) -> None:
        view = self.view3d.view3d
        m = self.model
        if m is None:
            view.set_message(f"{' '.join(self.errors)}")
            return
        full = self.view3d.full()
        segs = self.view3d.magnet_segments()
        from .components import components

        self.view3d.components.set_components(components(m))
        try:
            colors = self.win.colors.colors if hasattr(self.win, "colors") else None  # Display › Colors
            mesh = afm_surface_mesh(m, sectors="all" if full else 1, magnet_segments=segs, colors=colors,
                                    hidden=self.view3d.hidden())
        except Exception as e:  # noqa: BLE001
            view.set_message(f"3D model: {e}")
            return
        p = m.params
        shown = "full machine" if full or m.full else f"modelled sector: {m.symmetry.description}"
        seg = f"Magnets in {segs[0]} × {segs[1]} segments (width × radial). " if segs != (1, 1) else ""
        n_hidden = len(self.view3d.components.shown_hidden())
        hid = f"{n_hidden} component(s) hidden. " if n_hidden else ""
        info = (f"{TOPOLOGY_LABEL[p['topology']]} – 3D model, {shown}. Axial length {m.stack_length:.1f} mm. {seg}"
                f"{hid}Left drag: rotate · wheel: zoom · middle drag: pan")
        key = (p["topology"], p.get("stator_yoke"), p.get("rotor_core"), p.get("n_stators"), p.get("stack_ends"),
               full)
        view.set_mesh(mesh, info, reset_camera=key != self._camera_key)
        self._camera_key = key

    def _update_infos(self, p: dict, m) -> None:
        view, page = self.section_view, self.topology_page
        if m is None:
            text = " ".join(self.errors)
            view.info.setText(text)
            theme.set_kind(view.info, "error")
            view.metrics.setText("")
            page.info.setText("")
            return
        s = m.summary()
        warn = winding_warning(p)
        theme.set_kind(view.info, "warn" if warn else "valid")
        view.info.setText("✓  Valid geometry" + (f" – {warn}" if warn else ""))
        tooth_i = 2 * math.pi * float(p["R_i"]) / m.Q - float(p["b_s"])
        tooth_o = 2 * math.pi * float(p["R_o"]) / m.Q - float(p["b_s"])
        view.metrics.setText(f"Stack {s['stack_length_mm']:.1f} mm | Ø {s['outer_diameter_mm']:.1f} mm over the end "
                             f"turns | Tooth {tooth_i:.2f} … {tooth_o:.2f} mm (R_i … R_o) "
                             f"| Coil {m.coil_width:.2f} × {m.coil_height:.2f} mm | Air gap {float(p['g']):.2f} mm | "
                             f"{s['symmetry']} | {self.winding_panel.summary()}")
        view.info.setToolTip(f"<p>{TOPOLOGY_LABEL[p['topology']]}: {len(m.elements)} discs, {len(m.gap_layers())} air "
                             f"gap(s)</p><p>{view.metrics.text().replace(' | ', '<br>')}</p>" + (f"<p>{warn}</p>" if warn else ""))
        discs = " | ".join(e.label for e in m.elements)
        page.info.setText(f"Stack (bottom → top): {discs}. Axial length of the discs {s['stack_length_mm']:.1f} mm, "
                          f"{len(m.gap_layers())} air gap(s).")

    # ---------------------------------------------------------------- tables for the TorqueForge tabs
    def tables(self) -> dict:
        """Texts of the TorqueForge tabs for the current inputs: ``winding`` (Windings), ``currents`` and
        ``summary`` (Operating Point), ``femm`` (FEMM), ``analyses`` (Analyses), ``resistance`` (Windings),
        ``warnings``; ``conductor_area`` [mm²] of one turn."""
        from torqueforge.gui.tables import info_table
        from torqueforge.winding import CONNECTIONS, line_current_factor

        p, m = self.params(), self.model
        out = {"warnings": list(self.errors), "conductor_area": 0.0}
        if m is None:
            msg = " ".join(self.errors)
            return out | {"winding": msg, "currents": msg, "summary": msg, "femm": msg, "analyses": msg,
                          "resistance": ""}
        n_c, a, k_cu = int(p["turns"]), int(p["parallel_paths"]), float(p["fill_factor"])
        w_c, h_c = coil_width(p), float(p["h_s"])  # from the inputs: the model may still be rebuilding
        side = w_c * h_c
        a_cu = k_cu * side / n_c
        out["conductor_area"] = a * a_cu  # copper of all parallel turns
        diameter = 2 * (a_cu / math.pi) ** 0.5
        faces = len(m.coil_layers())
        from .shapes import winding_factor_coils

        out["winding"] = info_table([("Stator winding (tooth coils)", [
            ("Coils", f"one per tooth, {faces} stator face(s) × {m.Q} teeth", ""),
            ("Layers", "double (two coil sides per slot)", ""),
            ("Winding factor k<sub>w1</sub>", f"{winding_factor_coils(p):.4f}", ""),
            ("Turns per coil N<sub>c</sub>", f"{n_c}", ""),
            ("Conductors per slot N<sub>slot</sub>", f"{2 * n_c}", ""),
            ("Coils per phase (whole machine)", f"{m.coils_per_phase}", ""),
            ("Parallel branches a", f"{a} × {m.coils_per_phase / a:.3g} coils", ""),
            ("<b>Series turns per phase N<sub>s</sub></b>", f"<b>{m.coils_per_phase * n_c / a:g}</b>", ""),
            ("Coil side (width × height)", f"{w_c:.2f} × {h_c:.2f} = {side:.1f}", "mm²"),
            ("Conductor per turn A<sub>Cu</sub> = k<sub>Cu</sub>·A<sub>side</sub>/N<sub>c</sub>", f"{a_cu:.2f}",
             "mm²"),
            ("Equivalent wire diameter", f"{diameter:.2f}", "mm"),
            ("Mean turn length (tooth coil)", f"{mean_turn_length(p):.0f}", "mm"),
        ])])
        i_pk = float(p["current"])
        conn = p.get("connection", "star")
        k_line = line_current_factor(conn)
        j_cu = i_pk / a / a_cu
        g = math.radians(float(p["gamma"]))
        f_el = m.p * float(p["speed"]) / 60
        out["currents"] = info_table([("Stator currents (peak values) and current density", [
            ("Connection of the phase windings", dict(CONNECTIONS)[conn], ""),
            ("Phase (winding) current Î (peak) / per branch", f"{i_pk:g} / {i_pk / a:.4g}", "A"),
            ("Phase (winding) current (rms)", f"{i_pk / 2 ** 0.5:.4g}", "A"),
            ("Line current (peak / rms)" + (" = √3 · phase current" if conn == "delta" else " = phase current"),
             f"{k_line * i_pk:.4g} / {k_line * i_pk / 2 ** 0.5:.4g}", "A"),
            ("Current density in the conductor Ĵ<sub>Cu</sub> (peak / rms)", f"{j_cu:.2f} / {j_cu / 2 ** 0.5:.2f}",
             "A/mm²"),
            ("Coil-side current density Ĵ (homogenised, peak)", f"{n_c * i_pk / a / side:.2f}", "A/mm²"),
            ("Ampere-turns per coil side (peak)", f"{n_c * i_pk / a:.0f}", "A"),
            ("i<sub>d</sub> / i<sub>q</sub> (γ = " + f"{float(p['gamma']):.1f}°)",
             f"{-i_pk * math.sin(g):.2f} / {i_pk * math.cos(g):.2f}", "A"),
            ("Electrical frequency at the speed", f"{f_el:.1f}", "Hz"),
        ])])
        line = f" · line current {k_line * i_pk / 2 ** 0.5:.4g} A rms (delta)" if conn == "delta" else ""
        out["summary"] = (f"Î = {i_pk:g} A peak = <b>{i_pk / 2 ** 0.5:.4g} A rms</b> · Ĵ<sub>Cu</sub> = {j_cu:.2f} "
                          f"A/mm² peak ({j_cu / 2 ** 0.5:.2f} rms){line} · γ = {float(p['gamma']):.1f}°")
        cu = self.copper(p)
        out["resistance"] = cu["info"] if not cu["error"] else (
            f"<span style='color:{theme.current().status['error'][1]}'>Phase resistance: {cu['error']}</span>")
        from .slices import slice_radii

        radii, dr = slice_radii(p, int(p["n_slices"]))
        out["femm"] = "<br>".join([
            f"<b>Model:</b> {m.symmetry.description} of the {TOPOLOGY_LABEL[p['topology']].lower()} machine",
            (f"<b>2.5D:</b> {len(radii)} slices at r = {', '.join(f'{r:.1f}' for r in radii)} mm (Δr = {dr:.1f} mm), "
             f"each a planar FEMM model of the unrolled axial section with (anti-)periodic sides; mesh "
             f"{p['slice_mesh']}, precision {p['precision']:g}, min. angle {p['min_angle']:g}°."),
            ("Torque from the force on the rotor in every slice (weighted stress tensor); the rotor position is "
             "applied by redrawing the rotor discs.")])
        out["analyses"] = self._analysis_text(p, m)
        return out

    def _analysis_text(self, p: dict, m) -> str:
        from torqueforge.femm.runner import femm_instances

        todo = studies(p)
        more = self.extras_text(p)
        if not todo and not more:
            return f"<span style='color:{theme.current().status['error'][1]}'>Select at least one analysis.</span>"
        parts, done = [], []
        n_femm = 0
        for study, n in todo:
            pos = 1 if n is None else n
            pending = [s for s in solvers(p) if not self.is_done(study, s, p)]
            if not pending:
                done.append(STUDY_TITLE[study])
                continue
            what = f"{pos} rotor position{'s' if pos > 1 else ''}" + (" over ½ electrical period" if n else "")
            models = []
            n_sym = len(solved_positions(position_maps(p, pos))) if pos > 1 and p.get("winding_symmetry", True) \
                else pos  # positions solved (the others from the winding symmetry)
            sym = f" – {n_sym} solved, the others from the winding symmetry" if n_sym < pos else ""
            if "slices" in pending:
                n_femm += n_sym * int(p["n_slices"])
                models.append(f"2.5D {n_sym * int(p['n_slices'])} FEMM problems{sym}")
            if "fem3d" in pending:
                models.append(f"3D {n_sym} solution{'s' if n_sym > 1 else ''} (≈ 5 … 60 s each){sym}")
            if "hybrid" in pending:
                n_femm += n_sym * int(p["n_slices"])
                k = len(hybrid_reference(pos))
                models.append(f"hybrid: 2.5D {n_sym * int(p['n_slices'])} FEMM problems{sym}, then 3D at {k} "
                              f"position{'s' if k > 1 else ''} (≈ 5 … 60 s each)")
            parts.append(f"{STUDY_TITLE[study]}: {what} – " + ", ".join(models))
        inst = femm_instances(int(p.get("instances", 0)), max(1, n_femm)) if n_femm else 0
        txt = ("<br>".join(parts) + (f"<br>FEMM problems on {inst} process(es) in parallel" if inst > 1 else "")
               if parts else "<b>Everything selected is already done</b> for the current inputs." if todo else "")
        if more:
            txt += ("<br>" if txt else "") + "<br>".join(more)
        if done:
            txt += f"<br>Already done, not solved again: {', '.join(done)}"
        warn = skew_warning(p)
        if warn and parts:
            txt += f"<br><span style='color:{theme.current().status['warn'][1]}'>{warn}</span>"
        return txt

    # ---------------------------------------------------------------- runs (Extras3dMixin)
    def study_title(self, study: str) -> str:
        return STUDY_TITLE[study]

    def study_line(self, study: str, solver: str, summary: dict) -> str:
        val = (f"cogging {summary.get('cogging_pp', 0.0):.2f} Nm pk-pk" if study == "no_load"
               else f"T = {summary['torque_mean']:.2f} Nm")
        return f"{STUDY_TITLE[study]} {SOLVER_LABEL[solver]}: {val}"

    def run_warning(self) -> str:
        return skew_warning(self._run_params or {})  # (a 2.5D run of a skewed machine)

    # ---------------------------------------------------------------- project file
    def settings(self) -> dict:
        """AFM inputs and view settings (plain data for the project file); the inputs of the TorqueForge tabs are
        stored with the radial-flux project data, the results as :meth:`stored_results`."""
        return {"params": _plain(self.own_values()), "view": {"radius_pos": self.section_view.radius_slider.value() / 1000,
                                                              **_plain(self.view3d.settings())}}

    def apply_settings(self, values: dict) -> None:
        """Restore :meth:`settings` (missing keys: defaults)."""
        values = dict(values or {})
        self.end_run("Stopped – a project was opened.")
        stored = with_mesh_preset(dict(values.get("params") or {}))
        d = default_params(stored.get("topology") or "sssr")
        self.topology_page.set_values(d | stored)
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(d | stored)
        self.static_form.set_values({"run_static": STATIC_PARAM.default})
        self.set_static(stored)
        view = dict(values.get("view") or {})
        with QSignalBlocker(self.section_view.radius_slider):
            self.section_view.radius_slider.setValue(round(1000 * min(max(float(view.get("radius_pos", 0.5)), 0.0),
                                                                      1.0)))
        self.view3d.apply_settings(view)
        self._camera_key = None
        self._update_visibility()
        self.refresh()  # (first: the table's Model rows need the model of these inputs)
        self.show_results_view()
        self._show_stale()
