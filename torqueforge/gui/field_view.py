"""Interactive field plot of a mesh solution: one ``tripcolor`` that is updated in place (fast rotor-position
animation), a click read-out of the element under the cursor and a colour range bar (minimum left, maximum
right; drag the handles or type the limits)."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.tri import Triangulation
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..text import title_case
from . import look, theme
from .results_look import PlotArea
from .widgets import NumberSpin, ThreadedCanvas

# FEMM block-label groups of the magnetic model (femm.model): names for the read-out
GROUP_NAMES = {1: "Rotor (Air / Shaft)", 2: "Stator (Air Gap / Slot Opening / Wedge)",
               3: "Stator Iron", 4: "Rotor Iron", 5: "Magnet", 6: "Field Winding +", 7: "Field Winding −",
               8: "Outer Field Winding +", 9: "Outer Field Winding −"}
for _ph, _name in enumerate("ABC"):
    for _off, _sign in ((0, "+"), (1, "−")):
        GROUP_NAMES[10 + 2 * _ph + _off] = f"Coil {_name}{_sign}"
        GROUP_NAMES[20 + 2 * _ph + _off] = f"Coil {_name}{_sign} (outer slots)"


@dataclass
class FieldData:
    """One field to show. ``values`` per element; ``extra`` further per-element arrays for the read-out
    (name -> (values, unit)); ``regions`` a region name per element (or ``groups`` + ``group_names``)."""

    key: str  # identifies the quantity: colour limits are remembered per key
    nodes: np.ndarray  # (N, 2) [mm]
    elements: np.ndarray  # (M, 3)
    values: np.ndarray  # (M,)
    label: str  # e.g. "|B|"
    unit: str  # e.g. "T"
    title: str = ""
    cmap: str = "turbo"
    auto_range: tuple[float, float] | None = None  # default colour limits (else min/max of the values)
    regions: np.ndarray | None = None  # (M,) names
    groups: np.ndarray | None = None  # (M,) FEMM group numbers
    extra: dict = field(default_factory=dict)  # name -> ((M,) values, unit)
    outlines: object = None  # (rotor polylines, stator polylines) – rotor turned by rotor_angle_deg
    rotor_angle_deg: float = 0.0
    outline_color: str = "black"
    decorate: object = None  # callable(ax) for extra artists (markers, legends), on rebuild only
    clip_deg: float | None = None  # sector model: show only the polar range [0, clip_deg]
    extent: tuple | None = None  # fixed view ((x0, x1), (y0, y1)), e.g. for a rotor moving out of the sector
    data_range: tuple[float, float] | None = None  # extent of the colour bar (e.g. over all rotor positions)
    a_nodes: np.ndarray | None = None  # (N,) vector potential per node: flux lines are its contours
    a_max: float | None = None  # |A| that the flux-line levels span (fixed over the rotor positions)
    # elements without a value (NaN): a fixed colour outside the colour map (e.g. only the magnets coloured), else
    # the colour of the lower limit
    nan_color: str | None = None
    over_color: str | None = None  # values above the upper limit (default OVER_COLOR)


OVER_COLOR = "#ffd9d2"  # values above the upper colour limit: bright reddish white


def _settled(method):
    """A method that changes the figure: the frame being rendered in the background is finished first."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        self.canvas.finish_render()
        return method(self, *args, **kwargs)

    return wrapper


def color_map(name, over: str | None = None, bad: str | None = None):
    """Colour map whose values above the upper limit show in ``over`` (default :data:`OVER_COLOR`) and elements
    without a value in ``bad``."""
    extremes = {"over": over or OVER_COLOR} | ({"bad": bad} if bad else {})
    return matplotlib.colormaps[name].with_extremes(**extremes)


def _face_values(d: FieldData, lo: float):
    """Values per element for the colour map: NaN masked (shown in ``nan_color``) or at the lower limit."""
    if d.nan_color:
        return np.ma.masked_invalid(np.asarray(d.values, dtype=float))
    return np.nan_to_num(d.values, nan=lo)


class RangeBar(QWidget):
    """Colour bar with two handles: the colour range [lo, hi] within the data range [v0, v1]."""

    changed = Signal(float, float)
    released = Signal()  # a handle was let go

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.v0, self.v1, self.lo, self.hi = 0.0, 1.0, 0.0, 1.0
        self.cmap = color_map("turbo")
        self.over = OVER_COLOR
        self._drag: str | None = None
        self._hover = False
        self.setToolTip("Drag the handles to set the colour range; values outside are shown in the end colours.")

    def set_state(self, v0: float, v1: float, lo: float, hi: float, cmap: str, over: str | None = None) -> None:
        self.v0, self.v1 = v0, v1 if v1 > v0 else v0 + 1e-12
        self.over = over or OVER_COLOR
        self.lo, self.hi, self.cmap = lo, hi, color_map(cmap, self.over)
        self.update()

    def _bar(self) -> QRectF:
        return QRectF(4, (self.height() - 14) / 2, max(1.0, self.width() - 8), 14)

    def _x(self, v: float) -> float:
        b = self._bar()
        return b.left() + (v - self.v0) / (self.v1 - self.v0) * b.width()

    def _v(self, x: float) -> float:
        b = self._bar()
        return self.v0 + (x - b.left()) / b.width() * (self.v1 - self.v0)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        b = self._bar()
        xl, xh = self._x(self.lo), self._x(self.hi)
        if not (self._hover or self._drag):  # at rest a plain colour bar from limit to limit; the mouse shows the range of
            xl, xh = b.left(), b.right()  # the data with the handles of the limits
        grad = QLinearGradient(xl, 0, max(xh, xl + 1e-6), 0)
        for t in np.linspace(0, 1, 17):
            r, g, bb, _ = self.cmap(float(t))
            grad.setColorAt(float(t), QColor.fromRgbF(r, g, bb))
        p.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath()
        path.addRoundedRect(b, 3, 3)
        p.setClipPath(path)
        p.fillRect(b, grad)  # below lo the gradient pads with its first colour
        if xh < b.right():  # above hi: the over-range colour
            p.fillRect(QRectF(xh, b.top(), b.right() - xh, b.height()), QColor(self.over))
        p.setClipping(False)
        t = theme.current()
        for x, edge in ((xl, b.left()), (xh, b.right())):  # the handles: at the ends only while the mouse is over the bar
            if self._hover or self._drag or abs(x - edge) > 2:
                p.setBrush(QColor(t.surface))
                p.setPen(QPen(QColor(t.text), 1.3))
                p.drawRoundedRect(QRectF(x - 3, b.top() - 4, 6, b.height() + 8), 3, 3)
        p.end()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, e) -> None:
        x = e.position().x()
        self._drag = "lo" if abs(x - self._x(self.lo)) <= abs(x - self._x(self.hi)) else "hi"
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e) -> None:
        if self._drag is None:
            return
        v = min(max(self._v(e.position().x()), self.v0), self.v1)
        span = (self.v1 - self.v0) * 1e-3
        if self._drag == "lo":
            self.lo = min(v, self.hi - span)
        else:
            self.hi = max(v, self.lo + span)
        self.update()
        self.changed.emit(self.lo, self.hi)

    def mouseReleaseEvent(self, _e) -> None:
        if self._drag is not None:
            self._drag = None
            self.released.emit()


class FieldView(QWidget):
    """Field plot with read-out and colour range bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.fig = Figure(layout="constrained")
        self.canvas = ThreadedCanvas(self.fig)  # (big meshes: rendered in a worker, the window stays responsive)
        self.area = PlotArea(self.canvas, self, margins=(14, 4, 14, 4))
        self.toolbar = self.area.toolbar
        v.addWidget(self.area, 1)
        self.readout = QLabel("Click into the field to read the value of an element.")
        self.readout.setObjectName("hint")
        self.readout.setWordWrap(True)  # (a narrow window: wraps instead of widening the panel)
        self.readout.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.readout.setContentsMargins(16, 0, 16, 6)
        self.canvas.setToolTip(self.readout.text())  # (the line itself: once an element was clicked)
        self.readout.hide()
        v.addWidget(self.readout)

        self.bar_row = QWidget(self)
        rows = QVBoxLayout(self.bar_row)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        rows.addWidget(look.hairline())
        bar = QHBoxLayout()
        rows.addLayout(bar)  # (before its widgets: else PySide can crash when the view is destroyed)
        self.min_spin, self.max_spin = NumberSpin(), NumberSpin()
        for s in (self.min_spin, self.max_spin):
            s.setDecimals(3)
            s.setRange(-1e12, 1e12)
            s.setKeyboardTracking(False)
            s.setFixedWidth(82)
            s.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            s.valueChanged.connect(self._spin_changed)
        self.min_spin.setToolTip("Lower colour limit (values below: first colour)")
        self.max_spin.setToolTip("Upper colour limit (values above: last colour)")
        self.range_bar = RangeBar()
        self.range_bar.changed.connect(self._bar_changed)
        # dragging a handle: bar and limits follow at once, the field (slow for big models) once the handle rests
        # or is released
        self._redraw_timer = QTimer(self, singleShot=True, interval=250)
        self._redraw_timer.timeout.connect(self._redraw_limits)
        self.range_bar.released.connect(self._redraw_limits)
        self.unit_label = QLabel()
        self.auto_btn = QPushButton("Auto")
        self.auto_btn.setToolTip("Reset the colour range to the automatic limits")
        self.auto_btn.clicked.connect(self._auto)
        self.lines_check = QCheckBox("Flux Lines")
        self.lines_check.setToolTip("Contours of the magnetic vector potential A_z: flux lines with equal flux "
                                    "between neighbouring lines")
        self.lines_check.setChecked(True)  # flux lines shown by default
        self.lines_check.toggled.connect(lambda _on: self._redraw_lines(draw=True))
        self.lines_spin = QSpinBox()
        self.lines_spin.setRange(2, 200)
        self.lines_spin.setValue(20)
        self.lines_spin.setKeyboardTracking(False)
        self.lines_spin.setToolTip("Number of flux lines over the range of A_z")
        self.lines_spin.valueChanged.connect(lambda _n: self._redraw_lines(draw=True))
        self.unit_label.setObjectName("hint")
        self.lines_spin.setFixedWidth(62)
        self.lines_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for w in (self.unit_label, self.min_spin, self.range_bar, self.max_spin, self.auto_btn, self.lines_check,
                  self.lines_spin):
            bar.addWidget(w, 1 if w is self.range_bar else 0)
        bar.setContentsMargins(14, 10, 14, 4)
        bar.setSpacing(10)
        v.addWidget(self.bar_row)

        self.ax = None
        self.coll = None
        self._vbuf = None  # vertices of the triangles, shared by their paths (moved in place)
        self.data: FieldData | None = None
        self._limits: dict[str, tuple[float, float]] = {}  # user colour limits per quantity
        self._outline_artists: tuple = ()
        self._contours = None
        self._clip = None
        self._marker = None
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.show_empty()

    # ------------------------------------------------------------------ drawing
    @_settled
    def show_empty(self, message: str = "") -> None:
        self.fig.clear()
        self.readout.hide()
        self.ax = self.coll = self.data = self._vbuf = None
        self.bar_row.setVisible(False)
        if message:
            ax = self.fig.add_subplot()
            ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        self.canvas.draw_idle()

    def _auto_range(self, d: FieldData) -> tuple[float, float]:
        if d.auto_range is not None:
            return d.auto_range
        finite = d.values[np.isfinite(d.values)]
        if not len(finite):
            return 0.0, 1.0
        return float(finite.min()), float(finite.max())

    def _data_range(self, d: FieldData, lo: float, hi: float) -> tuple[float, float]:
        if d.data_range is not None:
            return float(min(d.data_range[0], lo)), float(max(d.data_range[1], hi))
        finite = d.values[np.isfinite(d.values)]
        v0 = float(min(finite.min(), lo)) if len(finite) else lo
        v1 = float(max(finite.max(), hi)) if len(finite) else hi
        return v0, v1

    @_settled
    def show(self, d: FieldData) -> None:
        """Draw ``d``; a field with the same key and mesh as the shown one is updated in place."""
        old = self.data
        same = (old is not None and self.coll is not None and old.key == d.key and old.cmap == d.cmap
                and (old.outlines is None) == (d.outlines is None)  # (outlines switched: new artists)
                and (old.elements is d.elements or np.array_equal(old.elements, d.elements)))
        if same:
            self._update(d)
        else:
            self._rebuild(d)

    def _rebuild(self, d: FieldData) -> None:
        self.fig.clear()
        self.ax = self.fig.add_subplot()
        lo, hi = self._limits.get(d.key, self._auto_range(d))
        tri = Triangulation(d.nodes[:, 0], d.nodes[:, 1], d.elements)
        self.coll = self.ax.tripcolor(tri, facecolors=_face_values(d, lo), cmap=color_map(d.cmap, d.over_color, d.nan_color),
                                      norm=Normalize(lo, hi), shading="flat")
        self._share_vertices(d.nodes[d.elements])
        self._contours, self._clip = None, None
        self._outline_artists = ()
        if d.outlines is not None:
            rotor, stator = d.outlines
            self._outline_artists = (
                self.ax.add_collection(LineCollection(stator, colors=d.outline_color, linewidths=0.55, alpha=0.75,
                                                      zorder=3)),
                self.ax.add_collection(LineCollection(self._turn(rotor, d.rotor_angle_deg), colors=d.outline_color,
                                                      linewidths=0.55, alpha=0.75, zorder=3)))
        if d.decorate is not None:
            d.decorate(self.ax)
        if d.clip_deg is not None:  # sector: everything outside the modelled sector is cut away
            r_max = 1.5 * float(np.hypot(d.nodes[:, 0], d.nodes[:, 1]).max())
            th = np.radians(np.linspace(0.0, d.clip_deg, 181))
            wedge = MplPolygon(np.vstack([[0.0, 0.0], np.column_stack([r_max * np.cos(th), r_max * np.sin(th)])]),
                               closed=True, transform=self.ax.transData)
            for a in (self.coll, *self._outline_artists):
                a.set_clip_path(wedge)
            self._clip = wedge
            ang = np.degrees(np.arctan2(d.nodes[:, 1], d.nodes[:, 0]))
            inside = (ang >= -1e-6) & (ang <= d.clip_deg + 1e-6)
            pts = d.nodes[inside] if inside.any() else d.nodes
            (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
            m = 0.03 * max(x1 - x0, y1 - y0)
            self.ax.set_xlim(x0 - m, x1 + m)
            self.ax.set_ylim(y0 - m, y1 + m)
        if d.extent is not None:
            self.ax.set_xlim(*d.extent[0])
            self.ax.set_ylim(*d.extent[1])
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x [mm]")
        self.ax.set_ylabel("y [mm]")
        self.ax.set_title(title_case(d.title), fontsize=10)
        self._marker = None
        self.data = d
        self._redraw_lines()
        self._sync_bar()
        self.canvas.draw_idle()

    def _update(self, d: FieldData) -> None:
        """Same mesh: new node positions (rotor turned) and values only – no new artists."""
        old = self.data
        if old.nodes.shape != d.nodes.shape or not np.array_equal(old.nodes, d.nodes):
            self._move_vertices(d.nodes[d.elements])
        lo, hi = self._limits.get(d.key, self._auto_range(d))
        self.coll.set_array(_face_values(d, lo))
        if len(self._outline_artists) == 2 and d.outlines is not None:
            self._outline_artists[1].set_segments(self._turn(d.outlines[0], d.rotor_angle_deg))
        self.ax.set_title(title_case(d.title), fontsize=10)
        self.data = d
        self._redraw_lines()
        self._apply_limits(lo, hi)
        self._sync_bar()
        if self._marker is not None:
            self._readout_at(*self._marker.get_offsets()[0])
        self.canvas.draw_idle()

    def _share_vertices(self, tris: np.ndarray) -> None:
        """The triangle paths of the collection as views into one vertex buffer (closed: the first corner again), as
        ``PolyCollection.set_verts`` builds them – a new rotor position moves the vertices in place instead of
        building every path again."""
        from matplotlib.path import Path

        paths = self.coll.get_paths()
        base = paths[0].vertices.base if len(paths) else None
        if (isinstance(base, np.ndarray) and base.shape == (len(tris), 4, 2) and base.flags.writeable
                and paths[-1].vertices.base is base and np.array_equal(base[:, :3], tris)):
            self._vbuf = base  # (the buffer the collection was built with: tripcolor's own)
            return
        buf = np.empty((len(tris), 4, 2))
        buf[:, :3] = tris
        buf[:, 3] = tris[:, 0]
        template = Path(buf[0], closed=True)
        make = Path._fast_from_codes_and_verts
        paths = [make(xy, template.codes, internals_from=template) for xy in buf]
        # (set_verts would build a buffer of its own)
        self.coll._paths = paths
        self.coll.stale = True
        self._vbuf = buf

    def _move_vertices(self, tris: np.ndarray) -> None:
        """New corner positions of the same triangles (another rotor position)."""
        buf = self._vbuf
        if buf is None or buf.shape[0] != len(tris):
            self.coll.set_verts(tris)
            self._vbuf = None
            return
        buf[:, :3] = tris
        buf[:, 3] = tris[:, 0]
        self.coll.stale = True

    @_settled
    def _redraw_lines(self, draw: bool = False) -> None:
        """Flux lines: contours of A_z at levels spread evenly over [-a_max, a_max] (symmetric, so the
        sign flip of an anti-periodic sector copy maps the levels onto themselves)."""
        if self._contours is not None:
            self._contours.remove()
            self._contours = None
        d = self.data
        has_a = d is not None and d.a_nodes is not None and len(d.a_nodes) == len(d.nodes)
        self.lines_check.setVisible(has_a)
        self.lines_spin.setVisible(has_a)
        if has_a and self.lines_check.isChecked() and self.ax is not None:
            a_max = d.a_max or float(np.nanmax(np.abs(d.a_nodes)))
            if a_max > 0:
                n = self.lines_spin.value()
                levels = np.linspace(-a_max, a_max, n + 2)[1:-1]
                tri = Triangulation(d.nodes[:, 0], d.nodes[:, 1], d.elements)
                self._contours = self.ax.tricontour(tri, d.a_nodes, levels=levels, colors="black",
                                                    linewidths=0.6, alpha=0.85, zorder=4, linestyles="solid",
                                                    negative_linestyles="solid")
                if self._clip is not None:
                    self._contours.set_clip_path(self._clip)
        if draw:
            self.canvas.draw_idle()

    @staticmethod
    def _turn(lines, angle_deg: float):
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        rot = np.array([[c, s], [-s, c]])
        return [ln @ rot for ln in lines]

    # ------------------------------------------------------------------ colour range
    def _apply_limits(self, lo: float, hi: float) -> None:
        if self.coll is not None:
            self.coll.set_clim(lo, hi)

    def _sync_bar(self) -> None:
        d = self.data
        if d is None:
            self.bar_row.setVisible(False)
            return
        lo, hi = self._limits.get(d.key, self._auto_range(d))
        v0, v1 = self._data_range(d, lo, hi)
        self.bar_row.setVisible(True)
        self.range_bar.set_state(v0, v1, lo, hi, d.cmap, d.over_color)
        span = max(abs(v1 - v0), 1e-12)
        decimals = max(0, min(6, 3 - math.floor(math.log10(span))))
        for s, val in ((self.min_spin, lo), (self.max_spin, hi)):
            s.blockSignals(True)
            s.setDecimals(decimals)
            s.setSingleStep(10 ** -decimals * 10 if decimals else max(1.0, round(span / 100)))
            s.setValue(val)
            s.blockSignals(False)
        self.unit_label.setText(d.label)
        for s in (self.min_spin, self.max_spin):
            s.setSuffix(f" {d.unit}" if d.unit else "")

    @_settled
    def _set_limits(self, lo: float, hi: float) -> None:
        d = self.data
        if d is None or hi <= lo:
            return
        self._limits[d.key] = (lo, hi)
        self._apply_limits(lo, hi)
        self._sync_bar()
        self.canvas.draw_idle()

    def _bar_changed(self, lo: float, hi: float) -> None:
        d = self.data
        if d is None or hi <= lo:
            return
        self._limits[d.key] = (lo, hi)
        self._sync_bar()  # cheap: the bar and the number fields
        self._redraw_timer.start()

    @_settled
    def _redraw_limits(self) -> None:
        self._redraw_timer.stop()
        d = self.data
        if d is not None and d.key in self._limits:
            self._apply_limits(*self._limits[d.key])
            self.canvas.draw_idle()

    def _spin_changed(self, *_):
        lo, hi = self.min_spin.value(), self.max_spin.value()
        if hi <= lo:  # keep the order: push the other limit
            if self.sender() is self.min_spin:
                hi = lo + max(abs(lo) * 1e-3, 1e-9)
            else:
                lo = hi - max(abs(hi) * 1e-3, 1e-9)
        self._set_limits(lo, hi)

    @_settled
    def _auto(self) -> None:
        d = self.data
        if d is None:
            return
        self._limits.pop(d.key, None)
        self._apply_limits(*self._auto_range(d))
        self._sync_bar()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ read-out
    @_settled
    def _on_click(self, event) -> None:
        if self.data is None or event.inaxes is not self.ax or self.toolbar.mode or event.button != 1:
            return
        self._readout_at(event.xdata, event.ydata)
        if self._marker is None:
            self._marker = self.ax.scatter([event.xdata], [event.ydata], s=70, marker="+", c="white",
                                           linewidths=2.2, zorder=6)
            self._marker_shadow = self.ax.scatter([event.xdata], [event.ydata], s=90, marker="+", c="black",
                                                  linewidths=3.5, zorder=5)
        else:
            self._marker.set_offsets([[event.xdata, event.ydata]])
            self._marker_shadow.set_offsets([[event.xdata, event.ydata]])
        self.canvas.draw_idle()

    def _element_at(self, x: float, y: float) -> int:
        """Element containing (x, y) (barycentric test over all elements, vectorised: a few ms); with a sector
        clip only elements inside the shown sector count. -1 if none."""
        d = self.data
        p = d.nodes[d.elements]  # (M, 3, 2)
        a, b, c = p[:, 0], p[:, 1], p[:, 2]
        v0, v1 = c - a, b - a
        v2 = np.array([x, y]) - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (d11 * d20 - d01 * d21) / den
            v = (d00 * d21 - d01 * d20) / den
        hit = np.flatnonzero((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9))
        if d.clip_deg is not None and len(hit):
            ang = math.degrees(math.atan2(y, x))
            if not -1e-6 <= ang <= d.clip_deg + 1e-6:
                return -1
        return int(hit[0]) if len(hit) else -1

    def _readout_at(self, x: float, y: float) -> None:
        d = self.data
        self.readout.show()
        k = self._element_at(x, y)
        pos = f"x = {x:.2f}, y = {y:.2f} mm (r = {math.hypot(x, y):.2f} mm, θ = {math.degrees(math.atan2(y, x)):.2f}°)"
        if k < 0:
            self.readout.setText(f"{pos} – outside the mesh")
            return
        region = ""
        if d.regions is not None:
            region = str(d.regions[k])
        elif d.groups is not None:
            region = GROUP_NAMES.get(int(d.groups[k]), f"group {int(d.groups[k])}")
        parts = [f"<b>{d.label} = {_fmt(d.values[k])} {d.unit}</b>"]
        for name, (vals, unit) in d.extra.items():
            parts.append(f"{name} = {_fmt(vals[k])} {unit}")
        self.readout.setText(f"{pos} · {region + ' · ' if region else ''}" + " · ".join(parts))


def _fmt(v) -> str:
    v = float(v)
    if not math.isfinite(v):
        return "–"
    a = abs(v)
    if a == 0 or 1e-3 <= a < 1e5:
        return f"{v:.4g}"
    return f"{v:.3e}"
