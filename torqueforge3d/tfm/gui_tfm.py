"""Transverse-flux machines (TFM) in the TorqueForge 3D window, in the input tabs of TorqueForge – the same workflow as
the axial-flux machines (:mod:`torqueforge3d.afm.gui_afm`).

The machine class switch (Topology step) turns the main window into the transverse-flux workflow; the steps stay those
of the radial-flux machines and most of their tabs are used as they are (:class:`torqueforge3d.gui.Flux3dExtension`):

* **Topology** – in three stages as the radial-flux machines: the arrangement (inner / outer runner), the core
  topology (UI, U, claw pole, Z, E; schematic r–z sections) and the rotor (surface magnets / flux concentrating), then
  the reference machines of Kaiser et al. (2023) (:class:`TfmTopologyPage`);
* **Geometry** – *Stator* (main dimensions and the cores) and *Rotor* (pole pairs, magnets, back iron) forms of the TFM;
  hovering or editing a dimension shows it in the Cross-Section view;
* **Windings** (turns of the hoop coil, fill factor, connection, phase resistance), **Materials**, **Operating Point**
  (current, current angle, speed, temperatures), **Calibration**, **Display** – the TorqueForge tabs:
  read and written through :mod:`.evaluation` (:func:`.evaluation.shared_values`, :func:`.evaluation.shared_updates`);
* **Analyses** – the *Model* card of the TFM (3D mesh, symmetry, nonlinear iron), its *Single position* card (as the
  AFM: the three-phase machine at the rotor position of the Solver tab) and the TorqueForge cards *Rotor rotation* and
  *Open circuit*.

:class:`TfmWorkspace` owns the TFM forms, the views (Cross-Section: r–z sections and unrolled surfaces with the
dimension overlay; 3D Model; Results with the 3D field of every rotor position) and the runs (3D NGSolve in a separate
process, :mod:`.worker`). The window stores :meth:`TfmWorkspace.settings` under the key ``"tfm"`` of the project inputs.
"""

from __future__ import annotations

import functools
import math

from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QPointF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui import theme
from torqueforge.gui.plot_toolbar import PlotCard
from torqueforge.gui.widgets import ElidedLabel, LazyCanvas, ParamForm
from torqueforge3d.afm.gui_afm import AfmResultsView
from torqueforge3d.evaluation3d import plain as _plain
from torqueforge3d.workspace3d import Extras3dMixin, apply_sections, form_sections

from .evaluation import (  # noqa: F401 – re-exported for the window
    CORE_SHORT,
    HIDDEN_ROWS,
    MATERIAL_GROUPS,
    NOT_RESULT_KEYS,
    PROJECT_KEY,
    ROTOR_FORM_PARAMS,
    ROTOR_NAME,
    RUN_KEYS,
    SIDE_SHORT,
    SOLVER_PARAMS,
    STATOR_FORM_PARAMS,
    STUDIES,
    TfmEvaluation,
    assemble,
    core_change,
    mean_turn_length,
    operating_defaults,
    reference_machine,
    shared_updates,
    studies,
)
from .geometry import COIL, MAGNET, RIRON, SIRON, build_tfm
from .params import (
    CORE_LABEL,
    CORES,
    MESH3D_KEYS,
    MESH3D_PRESETS,
    ROTORS,
    TEMPLATES,
    coil_box,
    coils_per_phase,
    default_params,
    mesh3d_values,
    pole_pitch,
    radii,
)

# the topologies: (core, stator side)
TOPOLOGIES = (("ui", "inner"), ("ui", "outer"), ("u", "inner"), ("u", "outer"), ("cp", "inner"), ("cp", "outer"),
              ("z", "inner"), ("z", "outer"), ("e", "inner"), ("e", "outer"), ("td", "inner"), ("td", "outer"))
CORE_BUTTON = {"ui": "UI-core", "u": "U-core", "cp": "Claw pole", "z": "Z-core", "e": "E-core", "td": "Toothed discs"}
# stage 1 of the Topology step, as the radial-flux machines: the runner (rotor inside / outside) – the stator side
ARRANGEMENTS = (  # stator side, button text, tooltip
    ("outer", "Inner Runner", "Rotor inside the stator ring: outer stator, inner rotor (OS)"),
    ("inner", "Outer Runner", "Rotor outside the stator ring: inner stator, outer rotor (IS)"),
)
ROTOR_BUTTON = {"sm": "Surface Magnets", "fc": "Flux Concentrating"}
ROTOR_TIPS = {
    "sm": "Radially magnetised surface magnets on a soft-magnetic back iron (SM)",
    "fc": "Collector rotor: tangentially magnetised magnets between soft-magnetic pole pieces, on a non-magnetic hub – "
          "two magnets feed every pole piece (FC; Kaiser and Parspour 2022, Fig. 3b)",
}
TOPOLOGY_TIPS = {
    "ui": "U-cores every 2τ with the hoop coil in their window, I-cores (magnetic shunts) offset by τ above the coil; "
          "two magnet rows of opposite polarity",
    "u": "U-cores only; the flux returns axially through the rotor back iron (one piece); two magnet rows",
    "cp": "Claw pole: two stator halves with interleaved trapezoidal claws around the hoop coil; one magnet row",
    "z": "Z-cores: the two legs one pole pitch apart (at −z over one pole, at +z over the next), joined by a diagonal "
         "back around the hoop coil; one magnet row (Kaiser and Parspour 2022, Fig. 4f)",
    "e": "E-cores: three legs, two hoop coils with opposite currents in series, three magnet rows (the middle one "
         "reversed; Kaiser and Parspour 2022, Fig. 4e)",
    "td": "Toothed discs: two discs like gear wheels around the hoop coil, the second turned by one pole pitch; the "
          "teeth stay in the discs (slots with a straight, trapezoidal or round bottom); one magnet row",
}
CAL_BOXES = ("Stator lamination", "Rotor lamination", "Magnets", "Windings")
VIEW_NAMES = ("Cross-Section", "3D Model", "Results")
ICON_SIZE = QSize(112, 76)
SMALL_ICON = QSize(56, 56)  # arrangement and rotor buttons (as the radial-flux machines)
MESH3D_PRESET_TIP = "Set by the 3D mesh preset – click to edit (the preset becomes Custom)."
COLORS = {SIRON: "#9aa5b1", RIRON: "#6b7785", COIL: "#c87533", "N": "#d64541", "S": "#2e9e5b"}


def _study_title(study: str) -> str:
    from torqueforge.gui.analysis_style import STYLE

    return STYLE[{s: st for s, _r, st, _n in STUDIES}[study]][2]


# ---------------------------------------------------------------------------------------------------- shared inputs
# ---------------------------------------------------------------------------------------------------- results
# ---------------------------------------------------------------------------------------------------- schematics
def _section_rects(m, u: float) -> list[tuple[tuple, str]]:
    """(((z, r), …), colour) of the faces on the r–z section at ``u`` (true flanks of the radial profiles)."""
    from .views import section_polys

    out = []
    for pts, f in section_polys(m, u):
        col = (COLORS["N"] if f.mag > 0 else COLORS["S"]) if f.kind == MAGNET else COLORS.get(f.kind, "#cccccc")
        out.append((tuple(map(tuple, pts)), col))
    return out


@functools.lru_cache(maxsize=32)
def _schematic(core: str, side: str, rotor: str = "sm") -> tuple:
    m = build_tfm(default_params(core, side) | {"rotor_type": rotor}, theta_el=0.0, half=False)
    r = radii(m.params)
    return (tuple(_section_rects(m, 0.0)), tuple(_section_rects(m, m.tau)), float(m.params["L_ph"]), r["r_i"],
            r["r_o"])


def topology_icon(core: str, side: str, size: QSize = ICON_SIZE, rotor: str = "sm") -> QIcon:
    """Schematic r–z sections of a topology (axis below, r upwards): left through the U-core / claw of the +z half,
    right through the I-core / claw of the −z half."""
    sec_a, sec_b, L, r_i, r_o = _schematic(core, side, rotor)
    w, h = 2 * size.width(), 2 * size.height()
    pm = QPixmap(w, h)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#334155"), 1.0))
    zw = 0.55 * L + 0.5
    half_w = 0.46 * w
    for i, sec in enumerate((sec_a, sec_b)):
        x0 = 0.03 * w + i * 0.5 * w
        for pts, col in sec:
            p.setBrush(QColor(col))
            p.drawPolygon(QPolygonF([QPointF(x0 + (z + zw) / (2 * zw) * half_w,
                                             h - 0.04 * h - (r - r_i) / (r_o - r_i) * 0.92 * h) for z, r in pts]))
    p.end()
    return QIcon(pm)


def _small_canvas(size: QSize = SMALL_ICON):
    pm = QPixmap(2 * size.width(), 2 * size.height())  # drawn at double resolution
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#334155"), 1.2))
    return pm, p


def arrangement_icon(side: str, size: QSize = SMALL_ICON) -> QIcon:
    """Section across the axis: the ring of cores (grey, the hoop coil copper inside it) and the rotor (magnets N / S on
    the side of the air gap) – inside the stator ring for the inner runner (``side`` = ``"outer"``), outside for the
    outer runner."""
    from PySide6.QtGui import QPainterPath

    pm, p = _small_canvas(size)
    c = QPointF(size.width(), size.height())
    big = 0.95 * min(size.width(), size.height())

    def sector(r0, r1, t0, t1, col):
        path = QPainterPath()
        n = max(4, round(72 * (t1 - t0) / (2 * math.pi)))
        pts = [(r1, t0 + (t1 - t0) * k / n) for k in range(n + 1)] + [(r0, t1 - (t1 - t0) * k / n) for k in range(n + 1)]
        path.moveTo(c.x() + pts[0][0] * math.cos(pts[0][1]), c.y() - pts[0][0] * math.sin(pts[0][1]))
        for r, t in pts[1:]:
            path.lineTo(c.x() + r * math.cos(t), c.y() - r * math.sin(t))
        path.closeSubpath()
        p.setBrush(QColor(col))
        p.drawPath(path)

    def ring(r0, r1, col):
        sector(r0, r1, 0.0, 2 * math.pi, col)

    poles = 12
    dt = 2 * math.pi / poles
    if side == "outer":  # inner runner
        core, rotor, mag, hub = (0.66, 0.98), (0.20, 0.58), (0.48, 0.58), 0.20
    else:  # outer runner
        core, rotor, mag, hub = (0.30, 0.62), (0.70, 0.98), (0.70, 0.80), None
    ring(rotor[0] * big, rotor[1] * big, "#2F6FB2")
    for k in range(poles):
        sector(mag[0] * big, mag[1] * big, k * dt + 0.06 * dt, (k + 1) * dt - 0.06 * dt,
               COLORS["N"] if k % 2 == 0 else COLORS["S"])
    if hub:
        ring(0.0, hub * big, "#E5E9EF")
    for k in range(poles // 2):  # one core every pole pair
        t = 2 * k * dt + 0.5 * dt
        sector(core[0] * big, core[1] * big, t - 0.38 * dt, t + 0.38 * dt, COLORS[SIRON])
    mid, w = 0.5 * (core[0] + core[1]) * big, 0.12 * (core[1] - core[0]) * big
    p.setPen(QPen(QColor(COLORS[COIL]), 2.4 * w))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(c, mid, mid)
    p.end()
    return QIcon(pm)


def rotor_icon(kind: str, size: QSize = SMALL_ICON) -> QIcon:
    """The rotor unrolled over two pole pitches (air gap at the top): surface magnets on a back iron with radial
    arrows, or the tangentially magnetised magnets between pole pieces (arrows towards the N pole pieces)."""
    pm, p = _small_canvas(size)
    w, h = 2 * size.width(), 2 * size.height()
    x0, x1, top, bot = 0.04 * w, 0.96 * w, 0.22 * h, 0.82 * h
    span = x1 - x0
    arrow = QPen(QColor("#ffffff"), 2.2)

    def box(xa, xb, ya, yb, col):
        p.setPen(QPen(QColor("#334155"), 1.2))
        p.setBrush(QColor(col))
        p.drawRect(int(xa), int(ya), int(xb - xa), int(yb - ya))

    def draw_arrow(xa, ya, xb, yb):
        p.setPen(arrow)
        p.drawLine(QPointF(xa, ya), QPointF(xb, yb))
        dx, dy = xb - xa, yb - ya
        n = math.hypot(dx, dy) or 1.0
        ux, uy, hd = dx / n, dy / n, 0.35 * n
        for s_ in (1, -1):
            p.drawLine(QPointF(xb, yb), QPointF(xb - hd * ux + s_ * 0.6 * hd * uy, yb - hd * uy - s_ * 0.6 * hd * ux))

    if kind == "fc":
        n = 4  # magnets
        piece = span / n
        tm = 0.42 * piece
        box(x0, x1, bot, 0.94 * h, "#E5E9EF")  # non-magnetic hub
        for k in range(n):
            xa = x0 + k * piece
            box(xa, xa + piece - tm, top, bot, "#6b7785")
            box(xa + piece - tm, xa + piece, top, bot, COLORS["N"] if k % 2 == 0 else COLORS["S"])
            xm, ym = xa + piece - tm / 2, 0.5 * (top + bot)
            d = 0.3 * tm * (1 if k % 2 == 0 else -1)
            draw_arrow(xm - d, ym, xm + d, ym)
    else:
        n = 4
        pitch = span / n
        tm = 0.2 * (bot - top)
        box(x0, x1, top + 1.6 * tm, bot, "#6b7785")  # back iron
        for k in range(n):
            xa = x0 + k * pitch + 0.08 * pitch
            xb = x0 + (k + 1) * pitch - 0.08 * pitch
            box(xa, xb, top, top + 1.6 * tm, COLORS["N"] if k % 2 == 0 else COLORS["S"])
            xm, d = 0.5 * (xa + xb), 0.5 * tm * (1 if k % 2 else -1)
            draw_arrow(xm, top + 0.8 * tm - d, xm, top + 0.8 * tm + d)
    p.end()
    return QIcon(pm)


def _button_grid(layout, items, icon_size: QSize, columns: int, on_click):
    """A row / grid of checkable icon buttons ``items`` = ((key, text, tooltip), …): (group, {key: button})."""
    grid = QGridLayout()
    grid.setSpacing(10)
    group = QButtonGroup(layout.parentWidget())
    group.setExclusive(True)
    buttons = {}
    for i, (key, text, tip) in enumerate(items):
        b = QToolButton()
        b.setObjectName("tile")
        b.setCheckable(True)
        b.setText(text)
        b.setToolTip(tip)
        b.setIconSize(icon_size)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)  # (never lower than its text)
        b.clicked.connect(lambda _c=False, k=key: on_click(k))
        group.addButton(b)
        buttons[key] = b
        grid.addWidget(b, i // columns, i % columns)
    layout.addLayout(grid)
    return group, buttons


# ---------------------------------------------------------------------------------------------------- topology step
class TfmTopologyPage(QWidget):
    """The TFM part of the Topology step, in stages as the radial-flux machines: 1 the arrangement (inner / outer
    runner), 2 the core topology (schematic r–z sections of the chosen arrangement and rotor), 3 the rotor (surface
    magnets / flux concentrating). ``changed(key)`` on a click (``"topology"``, ``"rotor_type"``)."""

    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._value = ("ui", "inner")
        self._rotor = "sm"
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        def heading(text: str) -> QLabel:
            lab = QLabel(text)
            lab.setObjectName("sectionHead")
            return lab

        about = heading("Arrangement")
        about.setToolTip("<p>" + ("Transverse-flux machine: one hoop coil per phase inside a ring of p soft-magnetic cores; "
                          "three phases are three rings along the axis, 120° el. apart. A new core starts from its "
                          "default stator and rotor (the main dimensions, the winding and the materials stay); a new "
                          "arrangement or rotor keeps the dimensions.") + "</p>")
        v.addWidget(about)
        self.side_group, self.side_buttons = _button_grid(v, ARRANGEMENTS, SMALL_ICON, 2, self.select_side)
        v.addSpacing(12)
        v.addWidget(heading("Core Topology"))
        cores = [(core, CORE_BUTTON[core], f"{CORE_LABEL[core]}: {TOPOLOGY_TIPS[core]}") for core, _l in CORES]
        self.core_group, self.core_buttons = _button_grid(v, cores, ICON_SIZE, 3, self.select_core)
        v.addSpacing(12)
        v.addWidget(heading("Rotor"))
        rotors = [(key, ROTOR_BUTTON[key], ROTOR_TIPS[key]) for key, _t in ROTORS]
        self.rotor_group, self.rotor_buttons = _button_grid(v, rotors, QSize(70, 46), 2, self.select_rotor)
        for side, b in self.side_buttons.items():
            b.setIcon(arrangement_icon(side))
        for key, b in self.rotor_buttons.items():
            b.setIcon(rotor_icon(key, QSize(70, 46)))
        self.designation = QLabel()
        self.designation.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.designation)
        self._sync()

    @property
    def topology(self) -> str:
        core, side = self._value
        return f"{SIDE_SHORT[side].lower()}_{core}"

    def values(self) -> dict:
        return {"core": self._value[0], "stator_side": self._value[1], "rotor_type": self._rotor}

    def set_values(self, p: dict) -> None:
        val = (p.get("core", self._value[0]), p.get("stator_side", self._value[1]))
        self._value = val if val in TOPOLOGIES else ("ui", "inner")
        if "rotor_type" in p:
            self._rotor = p.get("rotor_type") if p.get("rotor_type") in ROTOR_BUTTON else "sm"
        self._sync()

    def select(self, key: tuple) -> None:
        """Core and stator side at once: ``(core, side)``."""
        if key == self._value:
            self._sync()
            return
        self._value = key
        self._sync()
        self.changed.emit("topology")

    def select_side(self, side: str) -> None:
        self.select((self._value[0], side))

    def select_core(self, core: str) -> None:
        self.select((core, self._value[1]))

    def select_rotor(self, rotor: str) -> None:
        if rotor == self._rotor:
            self._sync()
            return
        self._rotor = rotor
        self._sync()
        self.changed.emit("rotor_type")

    def _sync(self) -> None:
        core, side = self._value
        for group, buttons, key in ((self.side_group, self.side_buttons, side),
                                    (self.core_group, self.core_buttons, core),
                                    (self.rotor_group, self.rotor_buttons, self._rotor)):
            with QSignalBlocker(group):
                buttons[key].setChecked(True)
        icons = (side, self._rotor)
        if getattr(self, "_icons", None) != icons:  # the core schematics of the chosen arrangement and rotor
            self._icons = icons
            for c, b in self.core_buttons.items():
                try:
                    b.setIcon(topology_icon(c, side, rotor=self._rotor))
                except Exception:  # noqa: BLE001 – a schematic is not worth an error
                    b.setIcon(QIcon())
        self.designation.setText(f"<b>{SIDE_SHORT[side]}-{CORE_SHORT[core]}-TFM</b> · {CORE_LABEL[core]}, "
                                 f"{ROTOR_NAME[self._rotor]}")


# ---------------------------------------------------------------------------------------------------- views
class TfmSectionView(QWidget):
    """Cross-Section view of the TFM: the r–z sections through both core positions, the stator surface at the air gap
    and the magnets (unrolled), with the dimension overlay of the hovered / edited input."""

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
        self.figure = Figure(layout="constrained")
        self.canvas = LazyCanvas(self.figure)
        v.addWidget(PlotCard(self.canvas, title=False), 1)
        self.model = None
        self.axes: dict = {}
        self._dim_artists: list = []

    def draw(self, m, error: str = "", *, grid: bool = False) -> None:
        from .views import section_rz, section_ur, surface_uz, wall_z

        fig = self.figure
        fig.clear()
        fig.set_layout_engine("constrained")
        self._dim_artists, self.axes, self.model = [], {}, m
        if m is None:
            ax = fig.add_subplot()
            ax.axis("off")
            ax.text(0.5, 0.5, f"Invalid inputs: {error}", ha="center", va="center", wrap=True, color="#B3201A",
                    transform=ax.transAxes)
            self.canvas.draw_idle()
            return
        # the r-z sections above, the views over the pole pair below (as the axial machine; five in a row were too small)
        rows = fig.add_gridspec(2, 1)
        top, below = rows[0].subgridspec(1, 2), rows[1].subgridspec(1, 3)
        ax = {k: fig.add_subplot(top[i]) for i, k in enumerate("AB")} | {
            k: fig.add_subplot(below[i]) for i, k in enumerate("WSM")}
        ucore = m.params["core"] in ("ui", "u", "z", "e")
        first, second = {"z": ("leg −z (u = 0)", "leg +z (u = τ)"), "cp": ("claw +z (u = 0)", "claw −z (u = τ)"),
                         "td": ("tooth +z (u = 0)", "tooth −z (u = τ)"), "e": ("E-core (u = 0)", "gap between the cores (u = τ)")}.get(
            m.params["core"], ("U-core (u = 0)", "I-core (u = τ)"))
        section_rz(m, 0.0, ax["A"], f"r-z: {first}")
        section_rz(m, m.tau, ax["B"], f"r-z: {second}")
        section_ur(m, wall_z(m), ax["W"], "θ-r section through the\n" + ("+z leg" if ucore else "+z disc" if m.params["core"] == "td" else "+z side wall"))
        gi = m.gap_layer()
        st = gi - 1 if m.stator_inner else gi + 1
        mg = gi + 1 if m.stator_inner else gi - 1
        surface_uz(m, st, ax["S"], "stator at the air gap\n(unrolled)")
        surface_uz(m, mg, ax["M"], f"magnets, θ = {m.theta_el:g}° el.\n(red: +r, green: −r)")
        for a in ax.values():
            if grid:
                a.grid(True, alpha=0.4)
        self.axes = dict(ax)
        self.canvas.draw_idle()

    def show_dimension(self, key: str, draw: bool = True) -> None:
        """Replace the overlay by the dimension (or the component) of ``key`` ("" – none)."""
        from torqueforge.dimensions import draw_dimensions

        from .dimensions import dims

        for a in self._dim_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass
        self._dim_artists = []
        m = self.model
        if key and m is not None:
            for view, ax in self.axes.items():
                xlim, ylim = ax.get_xlim(), ax.get_ylim()
                try:
                    self._dim_artists += draw_dimensions(ax, dims(m, view, key))
                except Exception:  # noqa: BLE001,S110 – an overlay is not worth an error
                    pass
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
        if draw:
            self.canvas.draw_idle()


class Tfm3dView(QWidget):
    """3D Model view: one pole pair, one phase ring or the three-phase machine (:mod:`.surface`) in the 3D viewer."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        from torqueforge3d.gui import View3D

        from .surface import EXTENTS

        super().__init__(parent)
        from torqueforge.gui.look import Segments
        from torqueforge3d.afm.component_menu import ComponentButton

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.view3d = View3D()
        self.view3d.field_check.setVisible(False)
        short = {"pole_pair": "Pole pair", "phase": "Phase ring", "machine": "Machine"}  # (the whole names: tooltips)
        extent = Segments([(k, short[k], text) for k, text in EXTENTS], stretch=True)
        self.extent_group = extent.group
        for key, b in extent.buttons.items():
            b.setProperty("extent", key)
        self.extent_group.idToggled.connect(lambda _i, on: on and self.changed.emit())
        self.view3d.menu_top.addWidget(extent)
        self.components = ComponentButton()
        self.components.setToolTip("Show or hide components of the machine: cores, coil, magnet rows, back iron – or "
                                   "all of a kind at once (in every phase ring)")
        self.components.changed.connect(self.changed.emit)
        self.view3d.add_components(self.components)
        self.view3d.explode_slider.setToolTip("Exploded view: the phase rings move apart and the rotor slides out "
                                              "along the axis, the magnets lift off, the cores move off the coil")
        v.addWidget(self.view3d, 1)

    def extent(self) -> str:
        return self.extent_group.checkedButton().property("extent")

    def hidden(self) -> set[str]:
        """Keys of the hidden components (:mod:`.components`)."""
        return set(self.components.hidden)

    def settings(self) -> dict:
        return {"extent": self.extent(), "view3d": self.view3d.settings(), "hidden": sorted(self.components.hidden)}

    def apply_settings(self, values: dict) -> None:
        from .surface import EXTENTS

        self.components.set_hidden(values.get("hidden") or ())
        keys = [k for k, _t in EXTENTS]
        i = keys.index(values.get("extent")) if values.get("extent") in keys else 0
        with QSignalBlocker(self.extent_group):
            self.extent_group.button(i).setChecked(True)
        v3 = dict(values.get("view3d") or {})
        self.view3d.apply_settings({"opacity": {c: 1.0 for c in self.view3d.opacity} | dict(v3.get("opacity") or {}),
                                    "explode": v3.get("explode", 0.0)})


class TfmResultsView(AfmResultsView):
    """The Results view of the AFM (status, analysis, Stop, tables and curves, field) with the 3D field of the TFM;
    the TFM has no 2.5D model (the demagnetisation check: the magnets of its 3D model, as the AFM)."""

    is_afm = False

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.tabs.setTabToolTip(self._field_index, "Flux density of the 3D model on the body surfaces and on cuts in three directions")

    def _make_field3d_view(self) -> QWidget:
        from .field3d_view import TfmField3dView

        return TfmField3dView()


def model_card() -> tuple[QFrame, ParamForm]:
    """The *Model* part above the analyses: the settings of the 3D model of the TFM (as the AFM's)."""
    card = QFrame()
    card.setObjectName("analysisCard")
    cv = QVBoxLayout(card)
    cv.setContentsMargins(0, 4, 0, 12)
    cv.setSpacing(8)
    head = QLabel("Transverse-flux model")
    head.setObjectName("sectionHead")
    head.setToolTip("3D (NGSolve), applies to every analysis below: one phase and one pole pair (prisms extruded along "
                    "the radius, a half model for UI and U by the mirror symmetry), the three phases by superposition")
    cv.addWidget(head)
    form = ParamForm(SOLVER_PARAMS)
    cv.addWidget(form)
    return card, form


def static_card():
    """The *Single position* card of the Analyses step (as the AFM's: TorqueForge has none any more)."""
    from dataclasses import replace

    from torqueforge.femm.settings import ANALYSIS_PARAMS as TF_ANALYSIS_PARAMS
    param = replace(next(q for q in TF_ANALYSIS_PARAMS if q.key == "run_static"),
                    help="The three-phase machine at the rotor position (Solver tab) with the currents of the operating "
                         "point: three 3D solutions of one phase (at θ, θ − 120°, θ − 240° el.) – torque, flux "
                         "linkages, air-gap field and the 3D field of phase A; the quickest look at a 3D model.")
    from torqueforge.gui.analysis_cards import AnalysisCard

    form = ParamForm([param], show_help=lambda _p: False)  # (what it does: in the open card)
    form.layout().setContentsMargins(0, 0, 0, 0)
    form.set_values({"run_static": param.default})
    card = AnalysisCard("static", form, runnable=True)  # the card of every analysis: ring, summary, Run
    card.set_about(param.help or "")
    return card, form


# ---------------------------------------------------------------------------------------------------- workspace
class TfmWorkspace(QObject, TfmEvaluation, Extras3dMixin):
    """The transverse-flux workflow of the main window ``win`` – the same interface as
    :class:`torqueforge3d.afm.gui_afm.AfmWorkspace` (forms, views, model of the current inputs, runs)."""

    model_changed = Signal()
    running_changed = Signal(bool)

    RUN_KEYS = RUN_KEYS
    MATERIAL_GROUPS = MATERIAL_GROUPS
    CAL_BOXES = CAL_BOXES
    HIDDEN_ROWS = HIDDEN_ROWS
    PROJECT_KEY = PROJECT_KEY

    def __init__(self, win, parent: QObject | None = None):
        super().__init__(parent)
        self.win = win
        self.topology_page = TfmTopologyPage()
        self.stator_form = ParamForm(STATOR_FORM_PARAMS)
        self.rotor_form = ParamForm(ROTOR_FORM_PARAMS)
        self.model_card, self.solver_form = model_card()
        self.static_card, self.static_form = static_card()
        self.winding_panel = None  # (no slot/pole matrix: one hoop coil per phase)
        self.section_view = TfmSectionView()
        self.view3d = Tfm3dView()
        self.results_view = TfmResultsView()
        self.views = ((self.section_view, "Cross-Section"), (self.view3d, "3D Model"),
                      (self.results_view, "Results"))
        d = default_params("ui", "inner")
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(d)
            form.changed.connect(self._on_changed)
        self.topology_page.changed.connect(self._on_topology)
        self.solver_form.drive_requested.connect(self._on_mesh_customise)
        self.active = False
        self.model = None
        self.errors: list[str] = []
        self._init_results()
        self._template: str | None = None
        self._core = "ui"  # the core of the stator / rotor forms
        self._init_runs()
        self._dirty = {"section": True, "3d": True}
        self._camera_key = None
        self._dim_key = ""
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.refresh)
        self.view3d.changed.connect(self._on_model3d_changed)
        self.results_view.shown_changed.connect(self.results_view.show_field)
        self.results_view.stop_requested.connect(self.stop)
        self._update_visibility()

    # ---------------------------------------------------------------- inputs
    def own_values(self) -> dict:
        """The inputs of the TFM forms (topology, stator, rotor, model)."""
        return (self.topology_page.values() | self.stator_form.values() | self.rotor_form.values()
                | self.solver_form.values() | self.static_form.values())

    def params(self) -> dict:
        """All TFM parameters: the TFM forms and the TorqueForge tabs (:func:`.evaluation.assemble`)."""
        return assemble(self.own_values(), form_sections(self.win), self._template)

    def set_params(self, values: dict, template: str | None = None) -> None:
        """Change inputs programmatically (reference machines, scripts, tests): TFM forms and TorqueForge tabs."""
        values = dict(values)
        self.topology_page.set_values(values)
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(values)
        self._core = self.topology_page.values()["core"]
        apply_sections(self.win, shared_updates(values))
        if "run_static" in values:
            self.static_form.set_values({"run_static": bool(values["run_static"])})
        self._template = template
        self._update_visibility()
        self.win.extension.afm_inputs_changed()
        self.refresh()

    def load_template(self, key: str, fitted: bool = True) -> None:
        """A reference machine of Kaiser et al. (2023): all inputs (Table II comparison in the results)."""
        self.set_params(reference_machine(key, fitted), template=key)

    def reset(self) -> None:
        """Default dimensions and model settings of the topology, and the operating point and winding of a TFM
        (:meth:`apply_operating_defaults`; the materials and the other TorqueForge tabs stay)."""
        tp = self.topology_page.values()
        d = default_params(tp["core"], tp["stator_side"])
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(d)
        self._template = None
        self.apply_operating_defaults()
        self._update_visibility()
        self.refresh()

    def apply_operating_defaults(self) -> None:
        """The operating point and winding of a slow direct drive (:func:`.evaluation.operating_defaults`) in the shared
        TorqueForge tabs."""
        apply_sections(self.win, operating_defaults())

    def _update_visibility(self) -> None:
        p = self.own_values()
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.update_visibility(p)
        preset = p.get("mesh3d_quality", "custom") in MESH3D_PRESETS
        for key in MESH3D_KEYS:
            self.solver_form.set_derived(key, preset, MESH3D_PRESET_TIP)

    def _on_mesh_customise(self, key: str) -> None:
        if key not in MESH3D_KEYS:
            return
        self.solver_form.set_values({"mesh3d_quality": "custom"})
        self._update_visibility()
        w = self.solver_form._widgets.get(key)
        if w is not None:
            w.setFocus()
            w.selectAll()

    def _on_topology(self, _key: str) -> None:
        """A new core: its stator and rotor defaults (main dimensions kept); a new arrangement: everything kept."""
        tp = self.topology_page.values()
        if tp["core"] != self._core:
            d = core_change(tp["core"], tp["stator_side"], self.stator_form.values() | self.rotor_form.values())
            for form in (self.stator_form, self.rotor_form):
                form.set_values(d)
            self._core = tp["core"]
        self._template = None
        self._update_visibility()
        self.schedule_refresh()

    def activate(self, on: bool = True) -> None:
        self.active = on
        if on:
            self.refresh()

    def _on_changed(self, key: str) -> None:
        if key == "mesh3d_quality":
            preset = MESH3D_PRESETS.get(self.solver_form.values().get("mesh3d_quality"))
            if preset:
                self.solver_form.set_values(preset)
        self._update_visibility()
        if key == "p":
            self.win.extension.afm_inputs_changed()
        self.win.show_view_of_edit(None if key in self.solver_form._params else "Cross-Section")
        self.schedule_refresh()

    def schedule_refresh(self) -> None:
        self._timer.start()

    # ---------------------------------------------------------------- model → views
    def refresh(self) -> None:
        self._timer.stop()
        self.win.extension.couple_currents(self)
        p = self.params()
        m, self.errors = self.build(p)
        self.model = m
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

    def _on_model3d_changed(self) -> None:
        self._dirty["3d"] = True
        self.redraw()

    def draw_section(self) -> None:
        checks = getattr(self.win, "checks", {})
        grid = checks["grid"].isChecked() if "grid" in checks else False
        self.section_view.draw(self.model, " ".join(self.errors), grid=grid)
        self.show_dimension(self._dim_key, draw=False)
        self.section_view.canvas.draw_idle()

    def show_dimension(self, key: str, draw: bool = True) -> None:
        self._dim_key = key
        checks = getattr(self.win, "checks", {})
        shown = key if "dims" not in checks or checks["dims"].isChecked() else ""
        self.section_view.show_dimension(shown, draw)

    def update_3d(self) -> None:
        from .surface import tfm_surface_mesh

        view = self.view3d.view3d
        m = self.model
        if m is None:
            view.set_message(f"{' '.join(self.errors)}")
            return
        from .components import components

        ext = self.view3d.extent()
        self.view3d.components.set_components(components(m))
        try:
            mesh = tfm_surface_mesh(m, ext, hidden=self.view3d.hidden())
        except Exception as e:  # noqa: BLE001
            view.set_message(f"3D model: {e}")
            return
        p = m.params
        shown = {"pole_pair": "one pole pair (the modelled part)", "phase": f"one phase ring ({m.pole_pairs} pole pairs)",
                 "machine": "the three-phase machine (three rings, 120° el. apart)"}[ext]
        n_hidden = len(self.view3d.components.shown_hidden())
        hid = f"{n_hidden} component(s) hidden. " if n_hidden else ""
        info = (f"{self._label(p)} – 3D model, {shown}. Rotor at θ = {m.theta_el:g}° el. {hid}"
                f"Left drag: rotate · wheel: zoom · middle drag: pan")
        key = (p["core"], p["stator_side"], ext)
        view.set_mesh(mesh, info, reset_camera=key != self._camera_key)
        self._camera_key = key

    def _update_infos(self, p: dict, m) -> None:
        view = self.section_view
        if m is None:
            view.info.setText(" ".join(self.errors))
            theme.set_kind(view.info, "error")
            view.metrics.setText("")
            return
        r = radii(p)
        theme.set_kind(view.info, "valid")
        ref = f" · reference machine {dict(TEMPLATES)[self._template].split('– ')[-1]}" if self._template else ""
        stepped = (m.info or {}).get("stepped") or []
        note = (f" · stepped (radial steps, too steep for exact flanks next to the neighbouring core): "
                f"{', '.join(stepped)}") if stepped else ""
        rotor = "FC rotor" if p.get("rotor_type", "sm") == "fc" else "SM rotor"
        view.info.setText(f"✓  Valid geometry{note}")
        h, w = coil_box(p)
        l3 = 3 * float(p["L_ph"]) + 2 * float(p["phase_gap"])
        view.metrics.setText(f"Radii {r['r_i']:.1f} … {r['r_o']:.1f} mm (D_o = {2 * r['r_o']:.1f} mm) | Air gap "
                             f"{float(p['g']):.2f} mm at D_δ = {float(p['D_g']):.1f} mm | Coil {w:.2f} × {h:.2f} mm | "
                             f"Phase {float(p['L_ph']):.1f} mm, 3 phases {l3:.1f} mm")
        view.info.setToolTip(f"<p>{self._label(p)} ({CORE_LABEL[p['core']]}, {rotor}), p = {int(p['p'])}, "
                             f"τ = {pole_pitch(p):.2f} mm{ref}{note}</p><p>{view.metrics.text().replace(' | ', '<br>')}</p>")

    # ---------------------------------------------------------------- tables for the TorqueForge tabs
    def tables(self) -> dict:
        """Texts of the TorqueForge tabs (as :meth:`AfmWorkspace.tables`)."""
        from torqueforge.gui.tables import info_table
        from torqueforge.winding import CONNECTIONS, line_current_factor

        p, m = self.params(), self.model
        out = {"warnings": list(self.errors), "conductor_area": 0.0}
        if m is None:
            msg = " ".join(self.errors)
            return out | {"winding": msg, "currents": msg, "summary": msg, "femm": msg, "analyses": msg,
                          "resistance": ""}
        n_c, k_cu = int(p["turns"]), float(p["fill_factor"])
        h, w = coil_box(p)
        side = h * w
        a_cu = k_cu * side / n_c
        out["conductor_area"] = a_cu
        out["winding"] = info_table([("Stator winding (hoop coils)", [
            ("Coils", ("two hoop coils (rings) in series per phase (E-core)" if coils_per_phase(p) == 2 else
                       "one hoop coil (ring) per phase") + ", three phases side by side along the axis", ""),
            ("<b>Turns per coil N</b>", f"<b>{n_c}</b>", ""),
            *([("<b>Series turns per phase</b>", f"<b>{coils_per_phase(p) * n_c}</b>", "")]
              if coils_per_phase(p) > 1 else []),
            ("Coil cross-section (width × height)", f"{w:.2f} × {h:.2f} = {side:.1f}", "mm²"),
            ("Conductor per turn A<sub>Cu</sub> = k<sub>Cu</sub>·A/N", f"{a_cu:.3f}", "mm²"),
            ("Equivalent wire diameter", f"{2 * (a_cu / math.pi) ** 0.5:.2f}", "mm"),
            ("Mean turn length", f"{mean_turn_length(p):.0f}", "mm"),
            ("Cores per phase (pole pairs)", f"{int(p['p'])}", ""),
        ])])
        i_pk = float(p["current"])
        conn = p.get("connection", "star")
        k_line = line_current_factor(conn)
        j_cu = i_pk / a_cu
        g = math.radians(float(p["gamma"]))
        f_el = int(p["p"]) * float(p["speed"]) / 60
        out["currents"] = info_table([("Stator currents (peak values) and current density", [
            ("Connection of the phase windings", dict(CONNECTIONS)[conn], ""),
            ("Phase (winding) current Î (peak) / rms", f"{i_pk:g} / {i_pk / 2 ** 0.5:.4g}", "A"),
            ("Line current (peak / rms)" + (" = √3 · phase current" if conn == "delta" else " = phase current"),
             f"{k_line * i_pk:.4g} / {k_line * i_pk / 2 ** 0.5:.4g}", "A"),
            ("Current density in the conductor Ĵ<sub>Cu</sub> (peak / rms)", f"{j_cu:.2f} / {j_cu / 2 ** 0.5:.2f}",
             "A/mm²"),
            ("Ampere-turns of the hoop coil (peak)", f"{n_c * i_pk:.0f}", "A"),
            ("i<sub>d</sub> / i<sub>q</sub> (γ = " + f"{float(p['gamma']):.1f}°)",
             f"{-i_pk * math.sin(g):.2f} / {i_pk * math.cos(g):.2f}", "A"),
            ("Electrical frequency at the speed", f"{f_el:.1f}", "Hz"),
        ])])
        out["summary"] = (f"Î = {i_pk:g} A peak = <b>{i_pk / 2 ** 0.5:.4g} A rms</b> · Ĵ<sub>Cu</sub> = {j_cu:.2f} "
                          f"A/mm² peak ({j_cu / 2 ** 0.5:.2f} rms) · γ = {float(p['gamma']):.1f}°")
        cu = self.copper(p)
        out["resistance"] = cu["info"] if not cu["error"] else (
            f"<span style='color:{theme.current().status['error'][1]}'>Phase resistance: {cu['error']}</span>")
        mv = mesh3d_values(p)
        from .geometry import symmetric

        sym = ""
        if symmetric(p):
            sym = ", half model (glide symmetry)" if p["core"] in ("cp", "td") else ", half model (mirror symmetry)"
        out["femm"] = "<br>".join([
            (f"<b>Model:</b> 3D (NGSolve) – one phase and one pole pair of the {self._label(p)}{sym}; FEMM is not "
             "used."),
            (f"Mesh: element size {mv['mesh3d']:g} mm on the cylinder surface, {int(mv['mesh3d_gap_layers'])} prism "
             f"layers across the air gap, radial prisms ≤ {mv['mesh3d_dr']:g} mm. The rotor position of the views: "
             f"θ = {float(p['theta_el']):g}° el. (rotor angle of this tab × p)."),
        ])
        out["analyses"] = self._analysis_text(p)
        return out

    def _analysis_text(self, p: dict) -> str:
        todo = studies(p)
        more = self.extras_text(p)
        if not todo and not more:
            return f"<span style='color:{theme.current().status['error'][1]}'>Select at least one analysis.</span>"
        parts, done = [], []
        for study, n in todo:
            if self.is_done(study, "fem3d", p):
                done.append(_study_title(study))
                continue
            if n is None:
                parts.append(f"{_study_title(study)}: θ = {float(p['theta_el']):g}° el. – the three phases, 3 "
                             f"solutions of 2 … 10 s")
                continue
            extra = " (+1 no-load position)" if study == "rotation" else ""
            parts.append(f"{_study_title(study)}: {n} rotor positions over ½ electrical period{extra} – 3D, about "
                         f"2 … 10 s each")
        txt = "<br>".join(parts) if parts else ("<b>Everything selected is already done</b> for the current inputs."
                                                if todo else "")
        if done:
            txt += f"<br>Already done, not solved again: {', '.join(done)}"
        if more:
            txt += ("<br>" if txt else "") + "<br>".join(more)
        return txt

    # ---------------------------------------------------------------- runs (Extras3dMixin)
    def study_title(self, study: str) -> str:
        return _study_title(study)

    def study_line(self, study: str, solver: str, summary: dict) -> str:
        val = (f"cogging {summary.get('cogging_pp', 0.0):.3f} Nm pk-pk" if study == "no_load"
               else f"T = {summary['torque_mean']:.2f} Nm")
        return f"{_study_title(study)}: {val}"

    # ---------------------------------------------------------------- project file
    def settings(self) -> dict:
        """TFM inputs, the reference machine and view settings (plain data); the inputs of the TorqueForge tabs are
        stored with the radial-flux project data, the results as :meth:`stored_results`."""
        return {"params": _plain(self.own_values()), "template": self._template,
                "view": _plain(self.view3d.settings())}

    def apply_settings(self, values: dict) -> None:
        values = dict(values or {})
        self.end_run("Stopped – a project was opened.")
        stored = dict(values.get("params") or {})
        d = default_params(stored.get("core") or "ui", stored.get("stator_side") or "inner")
        self.topology_page.set_values(d | stored)
        for form in (self.stator_form, self.rotor_form, self.solver_form):
            form.set_values(d | stored)
        self.static_form.set_values({"run_static": bool(stored.get("run_static", False))})
        self._core = self.topology_page.values()["core"]
        self._template = values.get("template")
        self.view3d.apply_settings(values.get("view") or {})
        self._update_visibility()
        self.show_results_view()
        self._show_stale()
