"""3D field view of an axial-flux machine: the 3D model coloured by the flux density of the 3D (NGSolve) solution.

The surfaces of the solid bodies (irons, magnets, coils) are coloured by |B|, B_z, B_r or B_θ just inside each body
(:meth:`.field3d.Field3d.surface`; colour range bar as in the TorqueForge field plots). *Cut* opens three cuts, each
switched on and moved with its own slider and with a button that chooses the half of the model that is kept
(:mod:`.field3d`): **axial** (the plane z = const), **circumferential** (the r–z half-plane θ = const) and **radial**
(the cylinder r = const, the unrolled 2.5D slice). The model is cut away beyond every active cut, the cut faces show
the field inside the bodies and in the air gaps (the surrounding air on request), optionally with arrows of the
in-plane flux density (the flux paths). A rotation shows every rotor position (slider, animation).

:meth:`AfmField3dView.set_demag` shows the demagnetisation check instead (:mod:`.demag_field`): the magnets coloured
by the utilisation H_d/H_k or the field H_d of a load case, the other bodies grey – with the same cuts, hidden
components and whole machine.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui import theme
from torqueforge.gui.field_view import color_map
from torqueforge.gui.widgets import Combo, DoubleSpin

from .demag_field import OVER_COLOR as DEMAG_OVER
from .demag_field import QUANTITIES as DEMAG_QUANTITIES
from .field3d import AIR_KIND, Field3d, Machine, clip, components, kept
from .field_view import ColorRangeRow

QUANTITIES = (("bmag", "|B| [T]"), ("bz", "B_z – axial [T]"), ("br", "B_r – radial [T]"),
              ("bt", "B_θ – circumferential [T]"), ("bmean", "Mean |B| over one electrical period [T]"),
              ("bmax", "Max |B| over one electrical period [T]"))
MEAN_KEY = "bmean"  # |B| averaged over one electrical period (rotor parts in the rotor frame): iron utilisation
MAX_KEY = "bmax"  # the largest |B| over one electrical period (rotor parts in the rotor frame): saturation
MEAN, MAX = -1, -2  # "position" indices of the fields of these statistics
PERIOD = {MEAN_KEY: MEAN, MAX_KEY: MAX}
CUTS = (  # key, label, unit, tooltip, kept side (normal, inverted)
    ("z", "Axial cut z", " mm", "The plane z = const (perpendicular to the axis), e.g. through an air gap",
     ("keep below", "keep above")),
    ("theta", "Circumferential cut θ", " °", "The half-plane θ = const: an r–z section through the discs",
     ("keep θ below", "keep θ above")),
    ("r", "Radial cut r", " mm", "The cylinder r = const: the unrolled section at that radius (as a 2.5D slice)",
     ("keep inside", "keep outside")),
)
STEPS = 1000  # slider resolution
NAN_RGBA = (0.6, 0.6, 0.6, 1.0)
NO_VALUE_COLOR = "#d4d4d8"  # the bodies without a demagnetisation value (as the radial-flux view)
DEMAG_KEYS = frozenset(k for k, _ in DEMAG_QUANTITIES)
ARROWS = 18  # arrows along each direction of a cut
SURFACE_STEPS = 60  # triangles crossed by a cut are refined to (R_o − R_i) / this (clean cut edges)


class AfmField3dView(QWidget):
    """The 3D model coloured by the field of a 3D run, with cuts (see the module docstring). :meth:`set_result` with
    an :class:`.study.AfmStudyResult` of the 3D model (``fields3d`` from a run with ``field=True``) or None."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.result = None
        self._fields: dict[int, Field3d] = {}
        self._bases: dict[int, Field3d] = {}  # the solved fields (positions from the winding symmetry share them)
        self._surfaces: dict[int, tuple] = {}
        self._edges: dict[int, np.ndarray] = {}
        self._stats_cache: dict[str, tuple[float, float]] = {}
        self._vis_cache: dict = {}
        self._model0 = None
        self._ranges: dict[str, tuple[float, float]] = {}
        self._items: list = []
        self._framed = False
        self._demag: dict | None = None  # the demagnetisation check shown (set_demag), else None
        from torqueforge.gui.look import set_icon
        from torqueforge.gui.results_look import TipLabel
        from torqueforge.gui.view_menu import ViewCard
        from torqueforge3d.gui import cut_rows

        from .component_menu import ComponentButton

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.quantity = Combo(self)
        self.quantity.setFixedWidth(168)
        for key, text in QUANTITIES:
            self.quantity.addItem(text, key)
        self.quantity.currentIndexChanged.connect(lambda _i: self._on_quantity())
        # the load case of the demagnetisation check: chosen in the analysis menu of the Results (one entry per case,
        # set_demag) – kept here, not shown
        self.case_combo = Combo(self)
        self.case_combo.currentIndexChanged.connect(lambda _i: self._update_demag())
        self.case_combo.setVisible(False)
        self.card = ViewCard(frame=False)
        self.card.layout().setContentsMargins(14, 4, 14, 4)
        self.view_button = self.card.button  # (the results put it into the row of their choices)
        self.info = TipLabel(self.view_button)
        menu = self.card.menu
        self.whole_check = QCheckBox("Whole machine")
        self.whole_check.setToolTip("All sectors around the axis (and both halves of an axially symmetric machine): "
                                    "copies of the solved part – the field repeats exactly from sector to sector "
                                    "(anti-periodic: reversed in every other one)")
        self.whole_check.toggled.connect(self._on_whole)
        self.edges_check = QCheckBox("Model edges")
        self.edges_check.setChecked(True)
        self.edges_check.setToolTip("Edges of the magnets, irons and coils")
        self.edges_check.toggled.connect(lambda _on: self.redraw())
        self.mesh_check = QCheckBox("Mesh")
        self.mesh_check.setToolTip("The prism mesh of the 3D solution on the surfaces and the cut faces")
        self.mesh_check.toggled.connect(lambda _on: self.redraw())
        for c in (self.whole_check, self.edges_check, self.mesh_check):
            menu.addWidget(c)
        self.card.line()
        self.cut_check = QCheckBox("Cut")
        self.cut_check.setToolTip("Cut the model in the three directions (axial, circumferential, radial) and show the "
                                  "field on the cut faces")
        self.cut_check.toggled.connect(self._on_cut)
        menu.addWidget(self.cut_check)
        self.cut_panel = QWidget()
        rows = QVBoxLayout(self.cut_panel)
        rows.setContentsMargins(24, 0, 0, 0)
        rows.setSpacing(8)
        self.cut_checks: dict[str, QCheckBox] = {}
        self.cut_sliders: dict[str, QSlider] = {}
        self.cut_spins: dict[str, DoubleSpin] = {}
        self.invert_buttons: dict[str, QPushButton] = {}
        for key, label, unit, tip, sides in CUTS:
            c, s, sp, b = cut_rows(rows, label, unit, tip, sides, STEPS, 2, key == "z")
            c.toggled.connect(lambda _on: self.redraw())
            s.valueChanged.connect(lambda val, k=key: self._on_slider(k, val))
            s.sliderReleased.connect(self._flush_redraw)
            sp.valueChanged.connect(lambda val, k=key: self._on_spin(k, val))
            b.toggled.connect(lambda on, btn=b, sd=sides: self._on_invert(btn, sd, on))
            self.cut_checks[key], self.cut_sliders[key], self.cut_spins[key] = c, s, sp
            self.invert_buttons[key] = b
        self.arrows_check = QCheckBox("Arrows")
        self.arrows_check.setChecked(True)
        self.arrows_check.setToolTip("Arrows of the flux density in the plane of each cut (the flux paths); length ∝ "
                                     "|B| up to the upper colour limit")
        self.air_check = QCheckBox("Surrounding air")
        self.air_check.setToolTip("The cut faces also in the air around the discs, in the slots and beyond the radii "
                                  "(the air gaps are always shown)")
        for w in (self.arrows_check, self.air_check):
            w.toggled.connect(lambda _on: self.redraw())
            rows.addWidget(w)
        self.cut_panel.setVisible(False)
        menu.addWidget(self.cut_panel)
        self.card.line()
        self.components = ComponentButton()
        self.components.changed.connect(self.redraw)
        self.components.setObjectName("menuRow")
        self.components.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        menu.addWidget(self.components)
        self.message = QLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        self.card.message.addWidget(self.message)
        v.addWidget(self.card, 1)
        self.position_row = QWidget()  # only for a rotation (several rotor positions)
        row = QHBoxLayout(self.position_row)
        row.setContentsMargins(14, 4, 14, 8)
        row.setSpacing(12)
        self.play_button = QPushButton()
        self.play_button.setObjectName("playRound")
        set_icon(self.play_button, "play", "accent_text")
        self.play_button.setCheckable(True)
        self.play_button.setFixedWidth(32)
        self.play_button.setToolTip("Animate the rotation")
        self.play_button.toggled.connect(self._on_play)
        row.addWidget(self.play_button)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.valueChanged.connect(lambda _v: self._redraw_soon(self.position_slider))
        self.position_slider.sliderReleased.connect(self._flush_redraw)
        row.addWidget(self.position_slider, 1)
        self.position_label = QLabel()
        self.position_label.setMinimumWidth(130)
        self.position_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.position_label)
        v.addWidget(self.position_row)
        self.gl = None
        try:
            import pyqtgraph.opengl as gl

            from torqueforge3d.gui import _mesh_item_class

            self._glmod = gl
            self._mesh_item = _mesh_item_class(gl)
            self.gl = gl.GLViewWidget()
            self.gl.setBackgroundColor(theme.current().plot_bg)
            self.card.set_view(self.gl)
        except Exception as e:  # noqa: BLE001 – no pyqtgraph / OpenGL
            msg = QLabel(f"The 3D field view needs pyqtgraph and PyOpenGL (uv sync --group 3d):\n{e}")
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg.setWordWrap(True)
            self.card.set_view(msg)
        self.range_row = ColorRangeRow()
        self.range_row.changed.connect(lambda _lo, _hi: self.redraw())
        v.addWidget(self.range_row)
        self._timer = QTimer(self, interval=300)
        self._timer.timeout.connect(self._step)
        self.set_result(None)

    # ---------------------------------------------------------------- inputs
    def set_result(self, result, message: str = "") -> None:
        """Show the 3D field of ``result`` (keeps the cuts where possible)."""
        if self._demag is not None:  # back from the demagnetisation check: the field quantities
            self._demag = None
            self._fill_quantities(QUANTITIES)
            self._show_case(False)
        self._show(result, message)

    def _fill_quantities(self, items) -> None:
        current = self.quantity.currentData()
        with QSignalBlocker(self.quantity):
            self.quantity.clear()
            for key, text in items:
                self.quantity.addItem(text, key)
            self.quantity.setCurrentIndex(max(self.quantity.findData(current), 0))

    def _show_case(self, on: bool) -> None:
        self.case_on = on

    def set_demag(self, res, ev, params: dict | None, message: str = "", case: str | None = None) -> None:
        """Show the load case ``case`` (its name; None: the most critical) of the demagnetisation check ``res``
        (:class:`torqueforge.femm.demag.DemagResult` of the 3D classes) with its live evaluation ``ev`` on the 3D
        model of ``params`` (the inputs it was solved with) – see :mod:`.demag_field`. None: a message."""
        if res is None or ev is None or not ev.cases or not params:
            self._demag = None
            self._show_case(False)
            self._fill_quantities(QUANTITIES)
            self._show(None, message or "No demagnetisation check – tick it in the Analyses step and run it.")
            return
        import json

        key = (id(res), json.dumps(params, sort_keys=True, default=str))
        if self._demag is None or self._demag["key"] != key:
            from PySide6.QtWidgets import QApplication

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                geom = self._demag_geometry(params, res)
            except Exception as e:  # noqa: BLE001 – shown instead of the view
                self._demag = None
                self._show(None, f"The 3D model of the demagnetisation check could not be built: {e}")
                return
            finally:
                QApplication.restoreOverrideCursor()
            xyz = np.asarray(res.base.element_centroids, dtype=float)[np.asarray(res.elements, dtype=int)]
            self._demag = {"key": key, "geom": geom, "xyz": xyz, "params": dict(params), "framed": False}
            new = True
        else:
            new = False
        self._demag |= {"res": res, "ev": ev}
        self._fill_quantities(DEMAG_QUANTITIES)
        current = case if case is not None else self.case_combo.currentData()
        with QSignalBlocker(self.case_combo):
            self.case_combo.clear()
            for c in ev.cases:
                self.case_combo.addItem(c.label, c.name)
            i = self.case_combo.findData(current)
            if i < 0:  # the most critical case first
                i = self.case_combo.findData(ev.worst.name) if ev.worst is not None else 0
            self.case_combo.setCurrentIndex(max(i, 0))
        self._show_case(False)
        self._update_demag(keep_view=not new)

    def _demag_geometry(self, params: dict, res) -> dict:
        """The prism mesh of the 3D model the sample points of the check ``res`` are drawn on (a field dict, B = 0):
        the AFM at the rotor position of the check."""
        from .demag_field import geometry_field
        from .geometry import build_afm

        angle = float(res.rotor_angles[0]) if len(res.rotor_angles) else float(params.get("rotor_angle", 0.0))
        return geometry_field(build_afm(params, rotor_angle=angle))

    def _demag_prisms(self, geom: dict, xyz: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Per prism of ``geom`` the value of its nearest sample point (magnets only, NaN elsewhere)."""
        from .demag_field import prism_values

        return prism_values(geom, xyz, values)

    def _on_quantity(self) -> None:
        if self._demag is not None:
            self._update_demag()
        else:
            self.redraw()

    def _update_demag(self, keep_view: bool = True) -> None:
        """The values of the chosen load case and quantity on the prisms of the magnets (a field dict whose B_z
        carries them), then drawn."""
        d = self._demag
        if d is None:
            return
        from types import SimpleNamespace

        from .demag_field import demag_field, sample_values

        key = self.quantity.currentData()
        vals = sample_values(d["res"], d["ev"], self.case_combo.currentData(), key)
        prism = self._demag_prisms(d["geom"], d["xyz"], vals)
        fin = vals[np.isfinite(vals)]
        d["stats"] = (float(fin.min()), float(fin.max())) if len(fin) else (0.0, 1.0)
        pseudo = SimpleNamespace(fields3d=[demag_field(d["geom"], prism)], params=d["params"],
                                 study="demagnetisation check")
        self._show(pseudo, keep_view=keep_view)

    def _show(self, result, message: str = "", keep_view: bool = False) -> None:
        self.result = result if result is not None and getattr(result, "fields3d", None) else None
        self._fields, self._surfaces, self._edges, self._stats_cache = {}, {}, {}, {}
        self._bases, self._vis_cache = {}, {}
        if not keep_view:
            self._model0 = None
        self.play_button.setChecked(False)
        ok = self.result is not None
        for w in (self.quantity, self.position_slider, self.play_button, self.edges_check, self.cut_check,
                  self.cut_panel, self.whole_check, self.components):
            w.setEnabled(ok)
        if ok:
            from .components import components

            self.components.set_components(components(self._model(0)))
        self.range_row.setVisible(ok)
        self.position_row.setVisible(False)  # shown again for a rotation
        if not ok:
            self._clear()
            self.message.setText(message or "No 3D field – run an analysis with the 3D model.")
            self.message.setVisible(True)
            self.info.setText("")
            return
        self.message.setVisible(False)
        n = len(self.result.fields3d)
        with QSignalBlocker(self.position_slider):
            self.position_slider.setRange(0, max(n - 1, 0))
            self.position_slider.setValue(min(self.position_slider.value(), n - 1))
        self.position_slider.setEnabled(n > 1)
        self.position_row.setVisible(n > 1)
        self.play_button.setEnabled(n > 1)
        f = self._field(0)
        self.whole_check.setEnabled(not f.full)
        self._set_ranges()
        if not keep_view:
            self._framed = False
        self.redraw()

    def whole(self) -> bool:
        """Show the whole machine (all sectors), not only the modelled sector."""
        return self.whole_check.isChecked() and self.result is not None and not self._field(0).full

    def _set_ranges(self) -> None:
        """Ranges of the cut sliders (θ: the sector or the whole circumference); keeps the cuts where possible."""
        f = self._field(0)
        m = self._model(0)
        z_lo, z_hi = float(m.layers[1].z0), float(m.layers[-2].z1)
        old = dict(self._ranges)
        theta = f.whole_theta if self.whole() else f.theta_range
        self._ranges = {"z": (z_lo, z_hi), "theta": theta, "r": f.r_range}
        gap = m.layers[m.gap_layers()[0]] if m.gap_layers() else None
        defaults = {"z": 0.5 * (gap.z0 + gap.z1) if gap else 0.5 * (z_lo + z_hi),
                    "theta": f.theta_range[0] + 0.5 * (f.theta_range[1] - f.theta_range[0]),
                    "r": 0.5 * (float(m.params["R_i"]) + float(m.params["R_o"]))}
        for key, *_ in CUTS:
            lo, hi = self._ranges[key]
            sp = self.cut_spins[key]
            keep = old.get(key) is not None and old[key][0] <= self._cut_value(key) <= old[key][1]
            value = self._cut_value(key) if keep and lo <= self._cut_value(key) <= hi else defaults[key]
            with QSignalBlocker(sp):
                sp.setRange(lo, hi)
            self.set_cut(key, value, redraw=False)

    def _on_whole(self, _on: bool) -> None:
        if self.result is None:
            return
        self._set_ranges()
        self._framed = False
        self.redraw()

    def _slider_value(self, key: str, value: float) -> int:
        lo, hi = self._ranges.get(key, (0.0, 1.0))
        return round(STEPS * (value - lo) / (hi - lo)) if hi > lo else 0

    def _cut_value(self, key: str) -> float:
        return float(self.cut_spins[key].value())

    def set_cut(self, key: str, value: float, redraw: bool = True) -> None:
        """Position of a cut: z [mm], θ [deg] or r [mm]."""
        lo, hi = self._ranges.get(key, (value, value))
        value = min(max(float(value), lo), hi)
        with QSignalBlocker(self.cut_sliders[key]), QSignalBlocker(self.cut_spins[key]):
            self.cut_sliders[key].setValue(self._slider_value(key, value))
            self.cut_spins[key].setValue(value)
        if redraw:
            self.redraw()

    def _on_cut(self, on: bool) -> None:
        self.cut_panel.setVisible(on)
        self.redraw()

    def _on_invert(self, button: QPushButton, sides: tuple, on: bool) -> None:
        button.setText(f"{sides[1] if on else sides[0]}")
        self.redraw()

    def _on_slider(self, key: str, val: int) -> None:
        lo, hi = self._ranges.get(key, (0.0, 1.0))
        with QSignalBlocker(self.cut_spins[key]):
            self.cut_spins[key].setValue(lo + (hi - lo) * val / STEPS)
        self._redraw_soon(self.cut_sliders[key])

    def _redraw_soon(self, slider: QSlider) -> None:
        """A slider being dragged: redrawn once it rests or is let go, not at every step (every GL item is
        rebuilt); a step by key or program: at once."""
        if not slider.isSliderDown():
            self.redraw()
            return
        timer = getattr(self, "_drag_timer", None)
        if timer is None:
            timer = self._drag_timer = QTimer(self, singleShot=True, interval=120)
            timer.timeout.connect(self.redraw)
        timer.start()

    def _flush_redraw(self) -> None:
        timer = getattr(self, "_drag_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            self.redraw()

    def _on_spin(self, key: str, value: float) -> None:
        self.set_cut(key, value)

    def _on_play(self, on: bool) -> None:
        from torqueforge.gui.look import set_icon

        set_icon(self.play_button, "pause" if on else "play", "accent_text")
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

    # ---------------------------------------------------------------- data
    def _index(self) -> int:
        """The position shown: the slider, or :data:`MEAN` / :data:`MAX` for a statistic over the period."""
        return PERIOD.get(self.quantity.currentData(), self.position_slider.value())

    def _pole_pairs(self) -> int:
        return int(self.result.params["Zp"])

    def _rotor_domains(self, f) -> np.ndarray:
        """Bool per domain number of ``f`` (0 … len(domains)): moves with the rotor (the layers of the rotor discs;
        air gaps and stators stay)."""
        m = self._model(0)
        out = np.zeros(len(f.domains) + 1, dtype=bool)
        for d, name in enumerate(f.domains, start=1):
            parts = name.split("/")
            if len(parts) > 1 and parts[1][:1] == "L" and parts[1][1:].isdigit():
                li = int(parts[1][1:])
                if 0 <= li < len(m.layers) and m.layers[li].element >= 0:
                    out[d] = m.elements[m.layers[li].element].kind == "rotor"
        return out

    def _period_field(self, i: int):
        """The field of the first position with the mean (``i`` = :data:`MEAN`) or largest (:data:`MAX`) |B| over one
        electrical period per prism (:func:`.field3d.period_magnitude_stats` at the prism centres; the rotor bodies
        followed in the rotor frame), or None if the positions do not cover half a period (a single position, a
        stopped run, a hybrid run)."""
        if MEAN not in self._fields:
            from .field3d import period_magnitude_stats
            from .field_view import full_half_period

            n = len(self.result.fields3d)
            fields = [self._field(k) for k in range(n)]
            zp = self._pole_pairs()
            self._fields[MEAN] = self._fields[MAX] = None
            if full_half_period([f.rotor_angle for f in fields], zp):
                f0 = fields[0]
                rotor = self._rotor_domains(f0)[np.asarray(f0.groups).ravel()]
                stats = period_magnitude_stats(fields, f0.prism_centres(), rotor, 180.0 / zp)
                for idx, values in zip((MEAN, MAX), stats, strict=True):
                    out = f0.with_prism_magnitude(values)
                    out.period_values = values.reshape(f0.nl, f0.nt)
                    self._fields[idx] = out
        return self._fields[i]

    def _period_stats(self, key: str) -> tuple[float, float]:
        f = self._period_field(PERIOD[key])
        v = np.zeros(0) if f is None else f.period_values[1:-1].ravel()  # without the outermost prism layers
        v = v[np.isfinite(v)]
        return (float(np.percentile(v, 99.5)), float(v.max())) if len(v) else (1.0, 1.0)

    def _field(self, i: int) -> Field3d:
        if i in (MEAN, MAX):
            return self._period_field(i)
        if i not in self._fields:
            f = dict(self.result.fields3d[i])
            turn, sign = float(f.pop("turn_deg", 0.0) or 0.0), int(f.pop("field_sign", 1) or 1)
            key = id(f["B"])  # positions from the winding symmetry share the arrays of their solved position
            base = self._bases.get(key)
            if base is None:
                base = self._bases[key] = Field3d(f)
            self._fields[i] = base.with_turn(turn, sign, f.get("rotor_angle"))
        return self._fields[i]

    def _model(self, i: int):
        from .geometry import build_afm

        i = 0 if i in (MEAN, MAX) else i
        if i == 0 and self._model0 is not None:
            return self._model0
        m = build_afm(self.result.params, rotor_angle=float(self.result.fields3d[i].get("rotor_angle", 0.0)))
        if i == 0:
            self._model0 = m
        return m

    # ---------------------------------------------------------------- hidden components
    def hidden(self) -> frozenset:
        """Keys of the hidden components of this machine (:mod:`.components`)."""
        return frozenset(self.components.shown_hidden())

    def _visibility(self, f: Field3d) -> tuple[np.ndarray, np.ndarray] | None:
        """(solved part, mirrored half): visible per domain number of ``f`` (None: nothing hidden)."""
        hidden = self.hidden()
        if not hidden:
            return None
        key = (id(f.domains), hidden)
        if key not in self._vis_cache:
            from .components import domain_visibility

            self._vis_cache[key] = domain_visibility(self._model(0), f.domains, hidden)
        return self._vis_cache[key]

    def _visible(self, f: Field3d, dom: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Whether points / triangles in the domains ``dom`` at heights ``z`` [mm] lie in a shown component (below the
        mid-plane of a mirror-symmetric model: the mirror image of the solved domain)."""
        vis = self._visibility(f)
        dom = np.asarray(dom, dtype=np.int64)
        if vis is None or not len(dom):
            return np.ones(len(dom), bool)
        up, low = vis
        dom = np.clip(dom, 0, len(up) - 1)
        lower = (np.asarray(z) < 0.0) if f.mirror else np.zeros(len(dom), bool)
        return np.where(lower, low[dom], up[dom])

    def _h(self) -> float:
        p = self.result.params
        return max(0.4, (float(p["R_o"]) - float(p["R_i"])) / SURFACE_STEPS)

    def _surface(self, i: int) -> tuple:
        """(triangles, B at the corners, mesh segments) of the body surfaces at rotor position ``i`` – the modelled
        sector (both halves of a mirror-symmetric machine) or the whole machine – and the model edges."""
        hidden = self.hidden()
        key = (i, self.whole(), hidden)
        if key not in self._surfaces:
            from .surface import afm_surface_mesh

            f = self._field(i)
            vis = self._visibility(f)
            shown = None if vis is None else (vis[0] & f.solid_domains(), vis[1] & f.solid_domains())
            self._surfaces[key] = Machine(f).surface(self.whole(), shown=shown)
            try:
                lines = afm_surface_mesh(self._model(i), sectors="all" if self.whole() else 1, hidden=hidden,
                                         whole=False).lines  # (the edges of the FEM pieces)
            except Exception:  # noqa: BLE001 – orientation only
                lines = np.zeros((0, 3))
            self._edges[key] = np.asarray(lines, dtype=np.float64).reshape(-1, 3)
        return self._surfaces[key]

    def _wrap(self) -> bool:
        """θ of the cuts over 0 … 360° (the whole machine or a full model)."""
        return self.whole() or self._field(0).full

    def _stats(self, key: str) -> tuple[float, float]:
        """(99.5th percentile, maximum) of |value| over the prisms of all rotor positions (outside the end air)."""
        if key in DEMAG_KEYS:  # (the demagnetisation check: lowest and highest value of the sample points)
            return self._demag["stats"] if self._demag is not None else (0.0, 1.0)
        if key in PERIOD:
            if key not in self._stats_cache:
                self._stats_cache[key] = self._period_stats(key)
            return self._stats_cache[key]
        if key not in self._stats_cache:
            vals = []
            for f in self.result.fields3d:
                b = np.asarray(f["B"], dtype=np.float32)
                p = np.asarray(f["pts"], dtype=np.float64)[np.asarray(f["tris"])].mean(axis=1)
                xyz = np.concatenate([np.broadcast_to(p, b.shape[:2] + (2,)), np.zeros(b.shape[:2] + (1,))], axis=2)
                c = components(b, xyz)[key]
                vals.append(np.abs(c[1:-1]).ravel())  # without the outermost prism layers (end air)
            v = np.concatenate(vals) if vals else np.ones(1)
            v = v[np.isfinite(v)]
            self._stats_cache[key] = ((float(np.percentile(v, 99.5)), float(v.max())) if len(v) else (1.0, 1.0))
        return self._stats_cache[key]

    def active_cuts(self) -> dict:
        """key -> (value, inverted) of the cuts that cut the model (none while *Cut* is off)."""
        if not self.cut_check.isChecked():
            return {}
        return {k: (self._cut_value(k), self.invert_buttons[k].isChecked()) for k, *_ in CUTS
                if self.cut_checks[k].isChecked()}

    def cuts(self) -> dict:
        """The cut faces of the shown rotor position: key -> :class:`.field3d.Cut` (only the shown regions, refined,
        on the kept side of the other cuts)."""
        if self.result is None:
            return {}
        f = self._field(self._index())
        active = self.active_cuts()
        out = {}
        for key, (value, _inv) in active.items():
            cut = Machine(f).cut(key, value, self.whole())
            keep = self._shown_kinds(cut.kind) & self._visible(f, cut.dom, cut.xyz[:, :, 2].mean(axis=1))
            if key != "z":  # the end air beyond the discs only with the surrounding air
                z_lo, z_hi = self._ranges["z"]
                zc = cut.xyz[:, :, 2].mean(axis=1)
                keep &= self.air_check.isChecked() | ((zc > z_lo - 1e-6) & (zc < z_hi + 1e-6))
            mk = self._shown_kinds(cut.mesh_kind) & self._visible(f, cut.mesh_dom, cut.mesh[:, :, 2].mean(axis=1))
            if key != "z":
                zm = cut.mesh[:, :, 2].mean(axis=1)
                mk &= self.air_check.isChecked() | ((zm > z_lo - 1e-6) & (zm < z_hi + 1e-6))
            mesh = cut.mesh[mk]
            cut.mesh = mesh[kept(mesh.mean(axis=1), active, self._wrap(), skip=key)]
            cut.xyz, cut.b = clip(cut.xyz[keep], cut.b[keep], active, self._wrap(), self._h(), skip=key)
            cut.kind = np.zeros(len(cut.xyz), dtype=np.int8)  # (regions only needed for the filter above)
            out[key] = cut
        return out

    def _shown_kinds(self, kind: np.ndarray) -> np.ndarray:
        return np.ones(len(kind), bool) if self.air_check.isChecked() else kind != AIR_KIND

    def surface(self) -> tuple[np.ndarray, np.ndarray]:
        """Triangles (n, 3, 3) and B at their corners of the model surface that is shown (on the kept sides)."""
        i = self._index()
        tri, b, _seg = self._surface(i)
        return clip(tri, b, self.active_cuts(), self._wrap(), self._h())

    # ---------------------------------------------------------------- drawing
    def _clear(self) -> None:
        if self.gl is None:
            return
        for it in self._items:
            self.gl.removeItem(it)
        self._items = []

    @staticmethod
    def _colors(values: np.ndarray, cmap: str, lo: float, hi: float, over: str | None = None,
                nan_rgba=NAN_RGBA) -> np.ndarray:
        rgba = color_map(cmap, over)((values - lo) / max(hi - lo, 1e-12))
        rgba[~np.isfinite(values)] = nan_rgba
        return rgba.astype(np.float32)

    def redraw(self) -> None:
        if self.result is None:
            return
        i = self._index()
        key = self.quantity.currentData()
        if key in DEMAG_KEYS and self._demag is None:  # (the combo is refilled with the mode)
            return
        demag = key in DEMAG_KEYS
        mean = key in PERIOD  # a statistic over the period (mean or largest |B|)
        n = len(self.result.fields3d)
        self.position_row.setVisible(n > 1 and not mean)  # the mean: no rotor position to choose
        if mean:
            self.play_button.setChecked(False)
            if self._period_field(i) is None:
                self._clear()
                self.message.setText(f"The {'mean' if key == MEAN_KEY else 'largest'} |B| over one electrical period "
                                     "needs a rotation over the full range "
                                     "with the 3D model (half an electrical period is stored, the other half follows "
                                     "by symmetry).")
                self.message.setVisible(True)
                self.range_row.setVisible(False)
                self.info.setText("")
                if self.gl is not None:
                    self.gl.update()
                return
        self.message.setVisible(False)
        self.range_row.setVisible(True)
        label = dict(QUANTITIES + DEMAG_QUANTITIES)[key]
        p99, top = self._stats(key)
        over, nan_rgba, comp = None, NAN_RGBA, "bmag" if mean else key
        if demag:  # as the radial-flux views: the utilisation blue, red above the upper limit (1 = the knee)
            from matplotlib.colors import to_rgba

            nan_rgba, comp = to_rgba(NO_VALUE_COLOR), "bz"
            bottom = p99  # (the stats of the check: lowest and highest value)
            if key == "demag_ratio":
                cmap, over = "Blues", DEMAG_OVER
                lo, hi = self.range_row.set_state(key, (0.0, 1.0), (0.0, max(1.5, top)), cmap, "H_d/H_k")
            else:
                cmap = "viridis"
                lo, hi = self.range_row.set_state(key, (min(0.0, bottom), top), (min(0.0, bottom), top), cmap,
                                                  "H_d [kA/m]")
        elif key == "bmag" or mean:
            cmap = "turbo"
            lo, hi = self.range_row.set_state(key, (0.0, p99), (0.0, top), cmap, label)
        else:
            cmap = "RdBu_r"
            lo, hi = self.range_row.set_state(key, (-p99, p99), (-top, top), cmap, label)
        f = self._field(i)
        tri, b_tri, surf_mesh = self._surface(i)
        active = self.active_cuts()
        cuts = self.cuts()
        ang = float(f.rotor_angle)
        a0 = float(self.result.fields3d[0].get("rotor_angle", 0.0))
        el = self._pole_pairs() * (ang - a0)
        if not mean:
            self.position_label.setText(f"{ang:.2f}° mech. · {i + 1}/{n}")
        names = {k: lab.split(" cut")[0].lower() for k, lab, *_ in CUTS}
        shown = ", ".join(f"{names[k]} at {self._cut_value(k):.2f}{'°' if k == 'theta' else ' mm'}"
                          for k in active) or "none"
        n_hidden = len(self.hidden())
        hid = f"{n_hidden} component(s) hidden. " if n_hidden else ""
        stat = "|B| averaged" if key == MEAN_KEY else "the largest |B|"
        where = (f"{stat} over one electrical period ({n} positions over half a period; the rotor bodies in "
                 f"their own frame, drawn at {ang:.2f}° mech.)" if mean else
                 f"rotor {ang:.2f}° mech. ({el:.0f}° el.), {n} position(s)")
        if demag:
            d = self._demag
            case = next((c for c in d["ev"].cases if c.name == self.case_combo.currentData()), d["ev"].cases[0])
            state = (f"{100 * case.demag_share:.2f} % of the magnet volume above the knee" if case.demag_share > 0
                     else "nowhere above the knee")
            what = ("utilisation H_d/H_k – red above the upper limit (1 = knee)" if key == "demag_ratio" else
                    "H_d = −H_∥")
            self.info.setText(f"Demagnetisation check, {case.label}, magnets at {d['res'].temp:g} °C (H_k = "
                              f"{d['ev'].hk / 1e3:.0f} kA/m): {state}. The magnets coloured by the {what}, the "
                              f"strongest over {len(d['res'].rotor_angles)} rotor position(s), each prism by its "
                              f"nearest of {len(d['xyz'])} sample points ({d['res'].base.description}); the other "
                              f"bodies grey. Cuts: {shown}. {hid}Left drag: rotate · wheel: zoom · middle drag: pan")
        else:
            self.info.setText(f"3D model, {self.result.study.replace('_', ' ')}: {where}; surfaces coloured by the "
                              f"field just inside each body. Cuts: {shown}. {hid}Left drag: rotate · wheel: zoom · "
                              "middle drag: pan")
        if self.gl is None:
            return
        self._clear()
        surf, b_surf = clip(tri, b_tri, active, self._wrap(), self._h())
        if len(surf):
            from torqueforge3d.surface import _shade

            vals = components(b_surf, surf)[comp]
            cols = self._colors(vals.reshape(-1), cmap, lo, hi, over, nan_rgba).reshape(-1, 3, 4)
            cols[..., :3] *= _shade(surf)[:, None, None]  # the light of the material view
            self._mesh(surf, cols)
        for cut in cuts.values():
            if len(cut.xyz):
                vals = components(cut.b, cut.xyz)[comp]
                self._mesh(cut.xyz, self._colors(vals.reshape(-1), cmap, lo, hi, over, nan_rgba))
        dark = theme.current().dark
        if self.edges_check.isChecked():
            seg = self._edges[(i, self.whole(), self.hidden())].reshape(-1, 2, 3)
            seg = seg[kept(seg.mean(axis=1), active, self._wrap())]
            if len(seg):
                self._lines(seg.reshape(-1, 3), (0.9, 0.9, 0.9, 0.35) if dark else (0.1, 0.1, 0.1, 0.4), 1.0, 5)
        if self.mesh_check.isChecked():
            segs = [surf_mesh[kept(surf_mesh.mean(axis=1), active, self._wrap())]]
            segs += [c.mesh for c in cuts.values()]
            segs = np.concatenate(segs).reshape(-1, 3)
            if len(segs):
                self._lines(segs, (0.85, 0.85, 0.85, 0.45) if dark else (0.08, 0.08, 0.08, 0.45), 0.7, 4)
        if self.arrows_check.isChecked() and cuts and not mean and not demag:  # (no direction)
            segs = self._arrow_segments(f, active, hi)
            if len(segs):
                self._lines(segs, (1.0, 1.0, 1.0, 0.95) if dark else (0.0, 0.0, 0.0, 0.9), 1.6, 6)
        if not self._framed:
            self._frame(f)
        self.gl.update()
        self.changed.emit()

    def _mesh(self, xyz: np.ndarray, cols: np.ndarray) -> None:
        pts = xyz.reshape(-1, 3).astype(np.float32)
        md = self._glmod.MeshData(vertexes=pts, faces=np.arange(len(pts)).reshape(-1, 3),
                                  vertexColors=np.ascontiguousarray(cols.reshape(-1, 4), dtype=np.float32))
        item = self._mesh_item(meshdata=md, smooth=False, computeNormals=False)
        from OpenGL import GL

        # opaque, the faces pushed back a little: edges, mesh lines and arrows on them stay visible
        item.setGLOptions({GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: False,
                           GL.GL_POLYGON_OFFSET_FILL: True, "glPolygonOffset": (1.0, 1.0)})
        self._add(item)

    def _lines(self, pos: np.ndarray, color: tuple, width: float, depth: int) -> None:
        line = self._glmod.GLLinePlotItem(pos=np.asarray(pos, dtype=np.float32), mode="lines", width=width,
                                          antialias=True, color=color, glOptions="translucent")
        line.setDepthValue(depth)
        self._add(line)

    def _add(self, item) -> None:
        self.gl.addItem(item)
        self._items.append(item)

    def _frame(self, f: Field3d) -> None:
        from pyqtgraph import Vector

        r0, r1 = f.r_range
        whole = self.whole() or f.full
        a0, a1 = (math.radians(a) for a in (f.whole_theta if whole else f.theta_range))
        am = 0.5 * (a0 + a1)
        rm = 0.5 * (r0 + r1) if not whole else 0.0
        z_lo, z_hi = self._ranges["z"]
        size = max(r1 - r0 if not whole else 2 * r1, z_hi - z_lo, r1 * min(a1 - a0, math.pi))
        self.gl.opts["fov"] = 40
        self.gl.setCameraPosition(pos=Vector(rm * math.cos(am), rm * math.sin(am), 0.5 * (z_lo + z_hi)),
                                  distance=1.8 * size, elevation=25, azimuth=math.degrees(am) - 70)
        self._framed = True

    def _arrow_segments(self, f: Field3d, active: dict, b_ref: float) -> np.ndarray:
        """Line segments (shaft and two head strokes) of the in-plane flux density on every cut face, just in front
        of it on the side that is cut away."""
        out = []
        z_rng = self._ranges["z"] if not self.air_check.isChecked() else None
        r0, r1 = f.r_range
        n = ARROWS
        for key, (value, inv) in active.items():
            xyz, b, kind, dom = f.arrows(key, value, n=n, z_range=z_rng, whole=self.whole(), with_domain=True)
            if key == "z":
                step = (r1 - r0) / (n + 1)
                normal = np.array([[0.0, 0.0, 1.0]])
            elif key == "theta":
                lo, hi = z_rng or f.z_range
                step = min((r1 - r0), hi - lo) / (n + 1)
                th = math.radians(value)
                normal = np.array([[-math.sin(th), math.cos(th), 0.0]])
            else:
                lo, hi = z_rng or f.z_range
                th_rng = f.whole_theta if self.whole() else f.theta_range
                step = min(value * math.radians(th_rng[1] - th_rng[0]) / 1.5, hi - lo) / (n + 1)
                th = np.arctan2(xyz[:, 1], xyz[:, 0])
                normal = np.column_stack([np.cos(th), np.sin(th), np.zeros(len(th))])
            mag = np.linalg.norm(b, axis=1)
            ok = (np.isfinite(mag) & (mag > 0.02 * b_ref) & self._shown_kinds(kind) & (kind >= 0)
                  & kept(xyz, active, self._wrap(), skip=key) & self._visible(f, dom, xyz[:, 2]))
            if not ok.any():
                continue
            normal = np.broadcast_to(normal, xyz.shape)[ok]
            xyz, b, mag = xyz[ok], b[ok], mag[ok]
            d = b / mag[:, None]
            length = step * (0.3 + 0.65 * np.minimum(mag / max(b_ref, 1e-12), 1.0))[:, None]
            start = xyz - 0.5 * length * d
            tip = xyz + 0.5 * length * d
            side = np.cross(normal, d)
            h1 = tip - 0.35 * length * d + 0.2 * length * side
            h2 = tip - 0.35 * length * d - 0.2 * length * side
            seg = np.stack([start, tip, tip, h1, tip, h2], axis=1).reshape(-1, 3)
            out.append(seg + 0.05 * (-1.0 if inv else 1.0) * normal.repeat(6, axis=0))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), dtype=np.float32)

    def refresh_theme(self) -> None:
        if self.gl is not None:
            self.gl.setBackgroundColor(theme.current().plot_bg)
            self.redraw()
