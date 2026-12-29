"""Field pictures of the 2.5D (FEMM slice) runs of an axial-flux machine.

Every solved slice keeps B and A on a common grid (:func:`.slices.field_grid`: the fraction ``u`` of the sector
length and the axial coordinate ``z``), so a section at any radius between the slices is the linear interpolation of
the two neighbouring slices (outside the outer slices: the nearest one). :class:`AfmFieldView` shows it unrolled
(x = r·θ, z up) – |B|, B_z or B_θ in colour, flux lines (contours of A), the outlines of the layers at that radius and
rotor position – with a radius slider that marks the solved slices, a rotor-position slider (animation) and the colour
range bar of the TorqueForge field plots (:class:`ColorRangeRow`).
"""

from __future__ import annotations

import math

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui import look
from torqueforge.gui.field_view import RangeBar, color_map
from torqueforge.gui.results_look import PlotArea, TipLabel
from torqueforge.gui.view_menu import ViewCard
from torqueforge.gui.widgets import Combo, DoubleSpin, LazyCanvas, NumberSpin

from .views import draw_radius, plot_layer

QUANTITIES = (("bmag", "|B| [T]"), ("bz", "B_z – axial [T]"), ("bt", "B_θ – circumferential [T]"),
              ("bmean", "Mean |B| over one electrical period [T]"), ("bmax", "Max |B| over one electrical period [T]"))
MEAN_KEY = "bmean"  # |B| averaged over one electrical period (rotor parts in the rotor frame): iron utilisation
MAX_KEY = "bmax"  # the largest |B| over one electrical period (rotor parts in the rotor frame): saturation
PERIOD_KEYS = {MEAN_KEY: 0, MAX_KEY: 1}  # -> index in the result of :func:`period_b_stats`
RADIUS_STEPS = 1000  # slider resolution between R_i and R_o
MARK_COLOR = "#E08A2E"
FLUX_LINES = 24  # flux lines over the range of A


def interpolate(fields: dict, position: int, r: float) -> tuple[np.ndarray, str]:
    """B_θ, B_z, A (3, nz, nu) at radius ``r`` and rotor position ``position``: linear between the neighbouring
    slices, the nearest slice outside them; and a description (solved slice / interpolated between …)."""
    return at_radius(fields["radii"], fields["data"][position], r)


def at_radius(radii, data, r: float) -> tuple[np.ndarray, str]:
    """``data`` (per slice, …) at radius ``r``: linear between the neighbouring slices, the nearest slice outside
    them (see :func:`interpolate`)."""
    radii = np.asarray(radii, dtype=float)
    if r <= radii[0] or len(radii) == 1:
        k = 0 if r <= radii[0] else len(radii) - 1
        exact = abs(r - radii[k]) < 1e-6
        return data[k].astype(np.float32), ("solved slice" if exact else f"slice at r = {radii[k]:.1f} mm (nearest)")
    if r >= radii[-1]:
        exact = abs(r - radii[-1]) < 1e-6
        return data[-1].astype(np.float32), ("solved slice" if exact else f"slice at r = {radii[-1]:.1f} mm (nearest)")
    k = int(np.searchsorted(radii, r) - 1)
    w = (r - radii[k]) / (radii[k + 1] - radii[k])
    if w < 1e-6 or w > 1 - 1e-6:
        return data[k + (w > 0.5)].astype(np.float32), "solved slice"
    out = (1 - w) * data[k].astype(np.float32) + w * data[k + 1].astype(np.float32)
    return out, f"interpolated between the slices at r = {radii[k]:.1f} and {radii[k + 1]:.1f} mm"


def full_half_period(angles, zp: int) -> bool:
    """Whether the rotor positions cover half an electrical period (180° el. = 180°/Zp mech.), equally spaced with
    the end point excluded – the stored range of a rotation (a stopped run is shorter)."""
    a = np.asarray(angles, dtype=float)
    if len(a) < 2:
        return False
    step = np.diff(a)
    return bool(np.allclose(step, step[0], atol=1e-6) and abs(len(a) * step[0] - 180.0 / zp) < 1e-4)


def period_b_stats(fields: dict, m, zp: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(mean, largest) |B| over one electrical period, per slice on the field grid: two (slices, nz, nu) float32, or
    None if the positions do not cover half a period (:func:`full_half_period`).

    Half a period on, the field reverses (B → −B at every point of the stator frame, rotor one pole pitch on), so |B|
    over the stored half period is that of the whole period. The air and the stator layers are averaged at their
    fixed grid points. The rotor layers (``m``: the model at the first position) are averaged in the rotor frame: the
    rotor point at u₀ at the first position is at u₀ + Δ_i at position i, and in the second half period it sees the
    field of position i at u₀ + Δ_i + one pole pitch – so each picture is turned back by Δ_i and by Δ_i + τ_p
    (:func:`.study.turn_picture`, linear between the grid points); the mean of the two, the larger of the two for the
    maximum."""
    from .study import turn_picture

    angles = np.asarray(fields["angles"], dtype=float)
    if not full_half_period(angles, zp):
        return None
    d = fields["data"]  # (P, S, 3, nz, nu)
    sector, anti = float(fields["sector_deg"]), bool(fields.get("antiperiodic"))
    z = np.asarray(fields["z"], dtype=float)
    rotor = np.zeros(len(z), dtype=bool)
    for la in m.layers:
        if la.element >= 0 and m.elements[la.element].kind == "rotor":
            rotor |= (z >= la.z0) & (z <= la.z1)
    pitch = 180.0 / zp  # one pole pitch [deg mech.]
    total = np.zeros(d.shape[1:2] + d.shape[3:], dtype=np.float64)
    peak = np.zeros(total.shape, dtype=np.float32)
    for i, ang in enumerate(angles):
        b = d[i, :, :2].astype(np.float32)  # (S, 2, nz, nu)
        mag = np.hypot(b[:, 0], b[:, 1])
        top = mag.copy()
        if rotor.any():
            delta = ang - angles[0]
            br = b[:, :, rotor]
            turned = [turn_picture(br, -(delta + extra) / sector, 1, anti) for extra in (0.0, pitch)]
            m1, m2 = (np.hypot(t[:, 0], t[:, 1]) for t in turned)
            mag[:, rotor] = 0.5 * (m1 + m2)
            top[:, rotor] = np.maximum(m1, m2)
        total += mag
        peak = np.fmax(peak, top)
    return (total / len(angles)).astype(np.float32), peak


class MarkedSlider(QSlider):
    """A horizontal slider with marks (small triangles below the groove) at given values."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.marks: list[int] = []
        self.setMinimumHeight(30)

    def set_marks(self, values) -> None:
        self.marks = [int(v) for v in values]
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.marks:
            return
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove,
                                             self)
        handle = self.style().subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle,
                                             self)
        span = groove.width() - handle.width()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(MARK_COLOR), 1))
        p.setBrush(QColor(MARK_COLOR))
        y = self.height() - 2
        for v in self.marks:
            x = groove.x() + handle.width() / 2 + QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), v,
                                                                                 span)
            p.drawPolygon(QPolygonF([_pt(x, y - 6), _pt(x - 4, y), _pt(x + 4, y)]))
        p.end()


class ColorRangeRow(QWidget):
    """The colour range of a field plot as in the TorqueForge 2D results: lower limit, the colour bar with two handles
    (data range), upper limit, the quantity and *Auto*. The limits are remembered per quantity (``key``); ``changed``
    is emitted with the new limits (while a handle is dragged at most every 120 ms, and when it is let go)."""

    changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        rows = QVBoxLayout(self)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        rows.addWidget(look.hairline())
        row = QHBoxLayout()
        row.setContentsMargins(14, 10, 14, 4)
        row.setSpacing(10)
        rows.addLayout(row)
        self.min_spin, self.max_spin = NumberSpin(), NumberSpin()
        for sp, tip in ((self.min_spin, "Lower colour limit (values below: first colour)"),
                        (self.max_spin, "Upper colour limit (values above: last colour)")):
            sp.setDecimals(3)
            sp.setRange(-1e12, 1e12)
            sp.setKeyboardTracking(False)
            sp.setFixedWidth(82)
            sp.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            sp.setToolTip(tip)
            sp.valueChanged.connect(self._spin_changed)
        self.bar = RangeBar()
        self.bar.changed.connect(self._bar_changed)
        self.bar.released.connect(self._emit)
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self._emit)
        self.unit_label = QLabel()
        self.auto_btn = QPushButton("Auto")
        self.auto_btn.setToolTip("Reset the colour range to the automatic limits")
        self.auto_btn.clicked.connect(self.auto)
        self.unit_label.setObjectName("hint")
        for w in (self.unit_label, self.min_spin, self.bar, self.max_spin, self.auto_btn):
            row.addWidget(w, 1 if w is self.bar else 0)
        self.row = row  # (further widgets at its end)
        self.key = ""
        self._auto: tuple[float, float] = (0.0, 1.0)
        self._data: tuple[float, float] = (0.0, 1.0)
        self.color_map = "turbo"
        self.limits_by_key: dict[str, tuple[float, float]] = {}

    def limits(self) -> tuple[float, float]:
        return self.limits_by_key.get(self.key, self._auto)

    def set_state(self, key: str, auto: tuple[float, float], data: tuple[float, float], cmap: str,
                  label: str) -> tuple[float, float]:
        """Quantity ``key`` with its automatic limits and data range; returns the limits to use."""
        self.key, self._auto, self.color_map = key, (float(auto[0]), float(auto[1])), cmap
        lo, hi = self.limits()
        self._data = (min(float(data[0]), lo), max(float(data[1]), hi))
        name, _, unit = label.partition(" [")
        self.unit_label.setText(name)
        for sp in (self.min_spin, self.max_spin):
            sp.setSuffix(f" {unit.rstrip(']')}" if unit else "")
        self._sync()
        return lo, hi

    def _sync(self) -> None:
        lo, hi = self.limits()
        v0, v1 = self._data
        self.bar.set_state(v0, v1, lo, hi, self.color_map)
        span = max(abs(v1 - v0), 1e-12)
        decimals = max(0, min(6, 3 - math.floor(math.log10(span))))
        for sp, val in ((self.min_spin, lo), (self.max_spin, hi)):
            with QSignalBlocker(sp):
                sp.setDecimals(decimals)
                sp.setSingleStep(10 ** -decimals * 10 if decimals else max(1.0, round(span / 100)))
                sp.setValue(val)

    def _set(self, lo: float, hi: float, emit: bool) -> None:
        if hi <= lo:
            return
        self.limits_by_key[self.key] = (lo, hi)
        self._data = (min(self._data[0], lo), max(self._data[1], hi))
        self._sync()
        if emit:
            self._emit()

    def _bar_changed(self, lo: float, hi: float) -> None:
        self._set(lo, hi, emit=False)
        if not self._timer.isActive():
            self._timer.start()

    def _spin_changed(self, *_):
        lo, hi = self.min_spin.value(), self.max_spin.value()
        if hi <= lo:  # keep the order: push the other limit
            if self.sender() is self.min_spin:
                hi = lo + max(abs(lo) * 1e-3, 1e-9)
            else:
                lo = hi - max(abs(hi) * 1e-3, 1e-9)
        self._set(lo, hi, emit=True)

    def auto(self) -> None:
        self.limits_by_key.pop(self.key, None)
        self._sync()
        self._emit()

    def _emit(self) -> None:
        self._timer.stop()
        self.changed.emit(*self.limits())


def _pt(x: float, y: float):
    from PySide6.QtCore import QPointF

    return QPointF(x, y)


class AfmFieldView(QWidget):
    """Field picture of a 2.5D run (see the module docstring). :meth:`set_result` with an
    :class:`.study.AfmStudyResult` (``fields`` from a run with ``field=True``) or None."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.result = None
        self.colors: dict | None = None  # TorqueForge colour scheme of the front views (Display › Colors)
        self._models: dict = {}
        self._mesh_lines: dict = {}  # (position, slice) -> edge segments of the FEMM mesh  # rotor position index -> AfmModel (outlines)
        self._ranges: dict = {}
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.quantity = Combo(self)
        self.quantity.setFixedWidth(168)
        for key, text in QUANTITIES:
            self.quantity.addItem(text, key)
        self.quantity.currentIndexChanged.connect(lambda _i: self.redraw())
        self.outline_check = QCheckBox("Outlines")
        self.outline_check.setChecked(True)
        self.outline_check.setToolTip("Edges of magnets, teeth, coils and irons at this radius and rotor position")
        self.outline_check.toggled.connect(lambda _on: self.redraw())
        self.front_check = QCheckBox("Front views")
        self.front_check.setChecked(True)
        self.front_check.setToolTip("Front views of a magnet and a coil layer with the radius of the section (bold) and "
                                    "the solved slices (dotted), as in the Geometry step")
        self.front_check.toggled.connect(lambda _on: self.redraw())
        self.whole_check = QCheckBox("Whole circumference")
        self.whole_check.setToolTip("The section around the whole machine (360°): copies of the modelled sector – the "
                                    "field repeats exactly (anti-periodic: reversed in every other sector)")
        self.whole_check.toggled.connect(lambda _on: self.redraw())
        self.mesh_check = QCheckBox("Mesh")
        self.mesh_check.setToolTip("The FEMM mesh of the slice – on the solved slices (▲ on the radius slider); zoom in "
                                   "with the toolbar for the air gap")
        self.mesh_check.toggled.connect(lambda _on: self.redraw())
        rows = QVBoxLayout()
        rows.setContentsMargins(14, 8, 14, 0)
        rows.setSpacing(6)
        v.addLayout(rows)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(QLabel("Radius"))
        self.radius_slider = MarkedSlider()
        self.radius_slider.setRange(0, RADIUS_STEPS)
        self.radius_slider.setToolTip("Radius of the section (R_i … R_o); ▲ the slices FEMM solved – between them the "
                                      "field is interpolated linearly")
        self.radius_slider.valueChanged.connect(self._on_radius_slider)
        row.addWidget(self.radius_slider, 1)
        self.radius_spin = DoubleSpin()
        self.radius_spin.setDecimals(1)
        self.radius_spin.setSuffix(" mm")
        self.radius_spin.setFixedWidth(92)
        self.radius_spin.setKeyboardTracking(False)
        self.radius_spin.valueChanged.connect(self._on_radius_spin)
        row.addWidget(self.radius_spin)
        rows.addLayout(row)
        self.position_row = QWidget()  # only for a rotation (several rotor positions)
        row = QHBoxLayout(self.position_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        self.play_button = QPushButton("Animate")
        look.set_icon(self.play_button, "play")
        self.play_button.setCheckable(True)
        self.play_button.setFixedWidth(96)
        self.play_button.setToolTip("Animate the rotation")
        self.play_button.toggled.connect(self._on_play)
        row.addWidget(self.play_button)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.valueChanged.connect(lambda _v: self.redraw())
        row.addWidget(self.position_slider, 1)
        self.position_label = QLabel()
        self.position_label.setMinimumWidth(130)
        self.position_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.position_label)
        rows.addWidget(self.position_row)
        self.figure = Figure(layout="constrained")
        self.canvas = LazyCanvas(self.figure)
        self.card = ViewCard(frame=False)
        self.card.layout().setContentsMargins(14, 4, 14, 4)
        self.card.set_view(PlotArea(self.canvas, margins=(0, 0, 0, 0)))
        for c in (self.outline_check, self.front_check, self.whole_check, self.mesh_check):
            self.card.menu.addWidget(c)
        self.view_button = self.card.button  # (the results put it into the row of their choices)
        self.info = TipLabel(self.view_button)
        v.addWidget(self.card, 1)
        self.range_row = ColorRangeRow()
        self.range_row.changed.connect(self._on_limits)
        self.lines_check = QCheckBox("Flux Lines")
        self.lines_check.setChecked(True)
        self.lines_check.setToolTip("Contours of the vector potential A (the same levels at every radius and position)")
        self.lines_check.toggled.connect(lambda _on: self.redraw())
        self.lines_spin = QSpinBox()
        self.lines_spin.setRange(2, 200)
        self.lines_spin.setValue(FLUX_LINES)
        self.lines_spin.setFixedWidth(62)
        self.lines_spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lines_spin.setKeyboardTracking(False)
        self.lines_spin.setToolTip("Number of flux lines over the range of A")
        self.lines_spin.valueChanged.connect(lambda _n: self.redraw())
        self.range_row.row.addWidget(self.lines_check)
        self.range_row.row.addWidget(self.lines_spin)
        v.addWidget(self.range_row)
        self._image = None
        self._drag_timer = QTimer(self, singleShot=True, interval=0)
        self._drag_timer.timeout.connect(self.redraw)
        self._timer = QTimer(self, interval=150)
        self._timer.timeout.connect(self._step)
        self._radii = (0.0, 1.0)
        self.set_result(None)

    # ---------------------------------------------------------------- inputs
    def set_result(self, result, message: str = "") -> None:
        """Show the field of ``result`` (keeps radius and position where possible)."""
        self.result = result if result is not None and getattr(result, "fields", None) else None
        self._models, self._ranges, self._mesh_lines = {}, {}, {}
        self.play_button.setChecked(False)
        f = self.result.fields if self.result is not None else None
        for w in (self.radius_slider, self.radius_spin, self.position_slider, self.play_button, self.quantity):
            w.setEnabled(f is not None)
        self.range_row.setVisible(f is not None)
        self.position_row.setVisible(False)  # shown again for a rotation
        if f is None:
            self.radius_slider.set_marks([])
            self.figure.clear()
            ax = self.figure.add_subplot()
            ax.axis("off")
            ax.text(0.5, 0.5, message or "No field pictures – run an analysis with the 2.5D model.", ha="center", va="center", wrap=True, transform=ax.transAxes)
            self.canvas.draw_idle()
            self.info.setText("")
            return
        p = self.result.params
        self._radii = (float(p["R_i"]), float(p["R_o"]))
        with QSignalBlocker(self.radius_spin):
            self.radius_spin.setRange(*self._radii)
        self.radius_slider.set_marks([self._slider_value(r) for r in f["radii"]])
        n = len(f["angles"])
        with QSignalBlocker(self.position_slider):
            self.position_slider.setRange(0, max(n - 1, 0))
            self.position_slider.setValue(min(self.position_slider.value(), n - 1))
        self.position_slider.setEnabled(n > 1)
        self.position_row.setVisible(n > 1)
        self.play_button.setEnabled(n > 1)
        if not self._radii[0] <= self.radius() <= self._radii[1] or self.radius_slider.value() == 0:
            self.set_radius(float(f["radii"][len(f["radii"]) // 2]))
        else:
            with QSignalBlocker(self.radius_spin):
                self.radius_spin.setValue(self.radius())
        self.redraw()

    def _slider_value(self, r: float) -> int:
        r_i, r_o = self._radii
        return round(RADIUS_STEPS * (r - r_i) / (r_o - r_i)) if r_o > r_i else 0

    def radius(self) -> float:
        r_i, r_o = self._radii
        return r_i + (r_o - r_i) * self.radius_slider.value() / RADIUS_STEPS

    def set_radius(self, r: float) -> None:
        """Section radius [mm]: a solved slice exactly, else the nearest slider step."""
        with QSignalBlocker(self.radius_slider), QSignalBlocker(self.radius_spin):
            self.radius_slider.setValue(self._slider_value(r))
            self.radius_spin.setValue(r)
        self._exact_r = r
        self.redraw()

    def _on_radius_slider(self, value: int) -> None:
        f = self.result.fields if self.result is not None else None
        r = self.radius()
        if f is not None:  # snap onto a solved slice when the handle is on its mark
            for rk in f["radii"]:
                if self._slider_value(rk) == value:
                    r = float(rk)
        with QSignalBlocker(self.radius_spin):
            self.radius_spin.setValue(r)
        self._exact_r = r
        if not self._drag_timer.isActive():  # once the queued slider events are through (smooth dragging)
            self._drag_timer.start()

    def _on_radius_spin(self, r: float) -> None:
        self.set_radius(r)

    def _on_play(self, on: bool) -> None:
        self.play_button.setText("Pause" if on else "Animate")
        look.set_icon(self.play_button, "pause" if on else "play")
        (self._timer.start if on and self.isVisible() else self._timer.stop)()

    def _step(self) -> None:
        if not self.isVisible():  # hidden (another tab): no frame – resumed by the show event
            self._timer.stop()
            return
        s = self.position_slider
        s.setValue(s.minimum() if s.value() >= s.maximum() else s.value() + 1)

    def hideEvent(self, event) -> None:
        """Another tab or view: the animation pauses (no redraws in the background)."""
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        """Shown again: a playing animation goes on."""
        super().showEvent(event)
        if self.play_button.isChecked():
            self._timer.start()

    # ---------------------------------------------------------------- drawing
    def _model(self, i: int):
        if i not in self._models:
            from .geometry import build_afm

            self._models[i] = build_afm(self.result.params, rotor_angle=float(self.result.fields["angles"][i]))
        return self._models[i]

    def _range(self, key: str) -> float:
        """Colour range of a quantity over all positions and slices (fixed during the animation)."""
        return max(self._stats(key)[0], 1e-9)

    def _stats(self, key: str) -> tuple[float, float]:
        """(99.5th percentile, maximum) of |value| over all positions and slices."""
        if key not in self._ranges:
            d = self.result.fields["data"]
            if key in PERIOD_KEYS:
                v = self._period(key)
                if v is None:
                    self._ranges[key] = (1.0, 1.0)
                    return self._ranges[key]
            elif key == "bmag":
                v = np.hypot(d[:, :, 0].astype(np.float32), d[:, :, 1].astype(np.float32))
            elif key == "a":
                v = np.abs(d[:, :, 2].astype(np.float32))
            else:
                v = np.abs(d[:, :, 1 if key == "bz" else 0].astype(np.float32))
            fin = np.isfinite(v).any()
            self._ranges[key] = (float(np.nanpercentile(v, 99.5)), float(np.nanmax(v))) if fin else (1.0, 1.0)
        return self._ranges[key]

    def _period(self, key: str) -> np.ndarray | None:
        """Mean (``bmean``) or largest (``bmax``) |B| over one electrical period per slice (:func:`period_b_stats`;
        cached per result)."""
        if "_period" not in self._ranges:
            self._ranges["_period"] = period_b_stats(self.result.fields, self._model(0), int(self.result.params["Zp"]))
        stats = self._ranges["_period"]
        return None if stats is None else stats[PERIOD_KEYS[key]]

    def _solved_slice(self, r: float) -> int | None:
        """Index of the solved slice at radius ``r`` (None between the slices)."""
        radii = np.asarray(self.result.fields["radii"], dtype=float)
        k = int(np.argmin(np.abs(radii - r)))
        return k if abs(radii[k] - r) < 1e-6 else None

    def _mesh_segments(self, i: int, k: int):
        meshes = self.result.fields.get("meshes")
        if not meshes or meshes[i][k] is None:
            return None
        if (i, k) not in self._mesh_lines:
            segs = _mesh_edges(*meshes[i][k])
            turn = (self.result.fields.get("turns") or [(0.0, 1)] * (i + 1))[i][0]
            if turn:  # a position from the winding symmetry: the mesh of its source, turned with the field
                length = self.result.fields["sector_deg"] * math.pi / 180 * float(self.result.fields["radii"][k])
                segs = _turned_segments(segs, turn * math.pi / 180 * float(self.result.fields["radii"][k]), length)
            self._mesh_lines[(i, k)] = segs
        return self._mesh_lines[(i, k)]

    def _message(self, text: str) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot()
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True, transform=ax.transAxes)
        self._image = None
        self.range_row.setVisible(False)
        self.canvas.draw_idle()
        self.info.setText("")
        self.changed.emit()

    def _on_limits(self, lo: float, hi: float) -> None:
        if self._image is not None:
            self._image.set_clim(lo, hi)
            self.canvas.draw_idle()

    def redraw(self) -> None:
        if self.result is None:
            return
        f = self.result.fields
        key = self.quantity.currentData()
        mean = key in PERIOD_KEYS  # a statistic over the period (mean or largest |B|)
        n_pos = len(f["angles"])
        # the mean over the period: no rotor position to choose (drawn with the outlines of the first one)
        self.position_row.setVisible(n_pos > 1 and not mean)
        if mean:
            self.play_button.setChecked(False)
            if self._period(key) is None:
                self._message(f"The {'mean' if key == MEAN_KEY else 'largest'} |B| over one electrical period needs a "
                              "rotation over the full range "
                              "(half an electrical period is stored, the other half follows by symmetry).")
                return
        self.range_row.setVisible(True)
        i = 0 if mean else self.position_slider.value()
        r = getattr(self, "_exact_r", None)
        r = r if r is not None and abs(r - self.radius()) < (self._radii[1] - self._radii[0]) / RADIUS_STEPS else \
            self.radius()
        vals, how = interpolate(f, i, r)
        label = dict(QUANTITIES)[key]
        top = self._stats(key)[1]
        if key == "bmag" or mean:
            c = at_radius(f["radii"], self._period(key), r)[0] if mean else np.hypot(vals[0], vals[1])
            cmap = "turbo"
            lo, hi = self.range_row.set_state(key, (0.0, self._range(key)), (0.0, top), cmap, label)
        else:
            m = self._range(key)
            c, cmap = vals[1 if key == "bz" else 0], "RdBu_r"
            lo, hi = self.range_row.set_state(key, (-m, m), (-top, top), cmap, label)
        length = f["sector_deg"] * math.pi / 180 * r
        z = f["z"]
        dz = (z[-1] - z[0]) / max(len(z) - 1, 1)
        m = self._model(i)
        # the whole circumference: copies of the sector (anti-periodic: B and A reversed in every other one)
        copies = m.symmetry.repeats if self.whole_check.isChecked() and not m.full else 1
        signs = [(-1.0) ** k if m.antiperiodic else 1.0 for k in range(copies)]
        if copies > 1:
            c = np.concatenate([c if key == "bmag" or mean else sk * c for sk in signs], axis=1)
            vals = np.concatenate([sk * vals for sk in signs], axis=2)
        extent = (0.0, length * copies, z[0] - dz / 2, z[-1] + dz / 2)
        fig = self.figure
        fig.clear()
        fronts = [j for j in (next((k for k, la in enumerate(m.layers) if la.kind == kind), None)
                              for kind in ("magnet", "coil")) if j is not None] if self.front_check.isChecked() else []
        if fronts:
            gs = fig.add_gridspec(len(fronts), 2, width_ratios=(3.2, 1.0))
            ax = fig.add_subplot(gs[:, 0])
            for row_, j in enumerate(fronts):
                fa = fig.add_subplot(gs[row_, 1])
                plot_layer(m, fa, j, colors=self.colors)
                draw_radius(m, fa, r, solved=f["radii"])
                fa.set_title(fa.get_title().split(" (")[0], fontsize=8)
                fa.tick_params(labelsize=7)
        else:
            ax = fig.add_subplot()
        self._image = ax.imshow(c, origin="lower", extent=extent, cmap=color_map(cmap), vmin=lo, vmax=hi,
                                interpolation="bilinear", interpolation_stage="rgba", aspect="equal")
        self.lines_spin.setEnabled(self.lines_check.isChecked())
        if self.lines_check.isChecked() and not mean and np.isfinite(vals[2]).any():
            a_max = self._range("a")
            levels = np.linspace(-a_max, a_max, self.lines_spin.value() + 2)[1:-1]
            xs = np.concatenate([(f["u"] + k) * length for k in range(copies)])
            ax.contour(xs, z, vals[2], levels=levels, colors="black", linewidths=0.6, alpha=0.8,
                       negative_linestyles="solid")
        mesh_note = ""
        if self.mesh_check.isChecked():
            k = self._solved_slice(r)
            segs = self._mesh_segments(i, k) if k is not None else None
            if segs is not None:
                segs = np.concatenate([segs + np.array([k * length, 0.0], dtype=np.float32) for k in range(copies)])
                ax.add_collection(LineCollection(segs, colors="#1a1a1a", linewidths=0.25, alpha=0.55, zorder=3),
                                  autolim=False)
                mesh_note = f" Mesh: {len(f['meshes'][i][k][1])} FEMM elements."
            elif k is None:
                mesh_note = " Mesh: only on the solved slices (▲) – move the radius onto a mark."
            else:
                mesh_note = " Mesh: not kept for this run – run the analysis again."
        if self.outline_check.isChecked():
            lines = _outlines(self._model(i), r)
            lines = [[(x + k * length, y) for x, y in seg] for k in range(copies) for seg in lines]
            ax.add_collection(LineCollection(lines, colors="#202020", linewidths=0.6, alpha=0.7))
            for k in range(1, copies):  # the sector boundaries
                ax.axvline(k * length, color="#808080", lw=0.8, ls=(0, (4, 3)), zorder=4)
        z_lo, z_hi = m.layers[1].z0, m.layers[-2].z1
        pad = 0.08 * (z_hi - z_lo)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(max(extent[2], z_lo - pad), min(extent[3], z_hi + pad))
        ax.set_xlabel("r·θ [mm]")
        ax.set_ylabel("z [mm]")
        ang = float(f["angles"][i])
        p = self.result.params
        el = int(p["Zp"]) * (ang - float(f["angles"][0]))
        if mean:
            ax.set_title(f"{'Mean' if key == MEAN_KEY else 'Max'} |B| over one electrical period at r = {r:.1f} mm",
                         fontsize=10)
        else:
            ax.set_title(f"{dict(QUANTITIES)[key].split(' [')[0]} at r = {r:.1f} mm, rotor {ang:.2f}° mech. "
                         f"({el:.0f}° el.)", fontsize=10)
        self.position_label.setText(f"{ang:.2f}° mech. · {i + 1}/{len(f['angles'])}")
        solved = ", ".join(f"{x:.1f}" for x in f["radii"])
        self.info.setText(f"Section at r = {r:.1f} mm: {how}. Solved slices (▲): r = {solved} mm. "
                          f"{self.result.study.replace('_', ' ')} – {len(f['angles'])} rotor position(s).{mesh_note}"
                          + (" Over one electrical period from the positions over half a period (the field "
                             "reverses after half a period); the rotor layers in their own frame, drawn at the first "
                             "position." if mean else ""))
        self.canvas.draw_idle()
        self.changed.emit()


def _mesh_edges(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The edges of a triangle mesh as line segments (k, 2, 2), every edge once."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    e = np.unique(np.sort(e, axis=1), axis=0)
    return np.asarray(nodes, dtype=np.float32)[e]


def _turned_segments(segs: np.ndarray, shift: float, length: float) -> np.ndarray:
    """Segments (k, 2, 2) of a picture of one sector (0 ≤ x ≤ ``length``) moved by ``shift`` along x, continued
    periodically over the sector boundaries and cut back to the sector."""
    shift = shift % length
    parts = [segs + np.array([shift + d, 0.0], dtype=np.float32) for d in (0.0, -length)]
    s = np.concatenate(parts).astype(np.float64)
    x0, x1 = s[:, 0, 0], s[:, 1, 0]
    keep = (np.maximum(x0, x1) > 0.0) & (np.minimum(x0, x1) < length)
    s = s[keep]
    p0, d = s[:, 0], s[:, 1] - s[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = np.where(d[:, 0] != 0, (0.0 - p0[:, 0]) / d[:, 0], -np.inf)
        tb = np.where(d[:, 0] != 0, (length - p0[:, 0]) / d[:, 0], np.inf)
    t0 = np.clip(np.minimum(ta, tb), 0.0, 1.0)
    t1 = np.clip(np.maximum(ta, tb), 0.0, 1.0)
    out = np.stack([p0 + t0[:, None] * d, p0 + t1[:, None] * d], axis=1)
    return out.astype(np.float32)


def _outlines(m, r: float) -> list:
    """Line segments (unrolled, x = r·θ) of the face edges of every layer at radius ``r``: layer interfaces where a
    face meets another, and the sides of the faces."""
    from .section import model_section

    k = math.pi / 180 * r
    segs = []
    sec = model_section(m, r)
    for la, ivs in zip(m.layers, sec, strict=True):
        for iv in ivs:
            if iv.face is None:
                continue
            x0, x1 = iv.a0 * k, iv.a1 * k
            segs += [[(x0, la.z0), (x1, la.z0)], [(x0, la.z1), (x1, la.z1)], [(x0, la.z0), (x0, la.z1)],
                     [(x1, la.z0), (x1, la.z1)]]
    return segs
