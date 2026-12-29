"""DXF import dialog: choose the part (rotor, stator or both), mark the regions by clicking into the drawing, see what
was detected (poles / slots, the pole and slot axis, the regions found by symmetry) and import it.

Clicking adds a point of the chosen role at the cursor (zoom / pan of the toolbar first switched off); right-click
removes the nearest point. The regions are coloured by role as detected; everything of a part that is not marked is
air. The detection itself is :mod:`torqueforge.dxf_import`.
"""

from __future__ import annotations

import html
import math
import os
from collections.abc import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from torqueforge.gui.plot_toolbar import PlotToolbar

from ..dxf_import import MAGNETISATIONS, ROTOR_ROLES, STATOR_ROLES, RegionPoint, dxf_layers, import_drawing, read_dxf
from .widgets import Combo, IntSpin

ROLE_COLORS = {("rotor", "iron"): "#9AA5B8", ("rotor", "magnet"): "#D64545", ("rotor", "coil"): "#C2703A",
               ("rotor", "shaft"): "#D9DEE7", ("rotor", "wedge"): "#3E8E5A", ("rotor", "air"): "#EEF3FA",
               ("stator", "iron"): "#7C8AA0", ("stator", "coil"): "#E39B2D", ("stator", "wedge"): "#3E8E5A",
               ("stator", "air"): "#F4F7FB"}
SHORT = {"iron": "Fe", "magnet": "M", "coil": "C", "shaft": "S", "wedge": "W"}


def _number(text: str) -> float:
    """A number typed into the point table: decimal point or comma ("12.5", "12,5", "-3,0e2"); ValueError else
    (also for thousands separators such as "1,000.5" – ambiguous)."""
    t = text.strip().replace(" ", "")
    if t.count(",") == 1 and "." not in t:
        t = t.replace(",", ".")
    value = float(t)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _path(poly) -> Path:
    verts, codes = [], []
    for ring in (poly.exterior, *poly.interiors):
        c = list(ring.coords)
        verts += c
        codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
    return Path(verts, codes)


class DxfImportDialog(QDialog):
    """``result`` (after OK): the import of :func:`torqueforge.dxf_import.import_drawing`; ``points`` and
    ``settings`` what it was made from."""

    def __init__(self, path: str, parent: QWidget | None = None, part: str = "both", points=(), settings=None,
                 layers: list[str] | None = None, tolerance: float = 1e-3, confirm: Callable[[], bool] | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Import DXF – {os.path.basename(path)}")
        self.path = path
        # asked on Import, before the dialog closes (e.g. "discard the results?"): No keeps the dialog and its points
        if confirm is None and callable(getattr(parent, "_ask_discard", None)):
            confirm = lambda: parent._ask_discard(
                "Import DXF", "importing a drawing",
                "There are results for the current machine.\n\nThe imported geometry discards them.\n\nImport anyway?")
        self._confirm = confirm
        self.result = None
        self._detections: dict = {}  # what was detected (also when the import is refused): the colours of the preview
        self._given_layers = list(layers) if layers else None  # (Edit Import…: the layers of the import)
        self.tolerance = float(tolerance)
        self.points: list[RegionPoint] = list(points)
        self.drawing = None
        self._timer = QTimer(self, singleShot=True, interval=250, timeout=self._detect)

        split = QSplitter()
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        hint = QLabel("Mark every kind of region with a point: choose its role, then click into it. Rotated and "
                      "mirrored copies (the other poles and slots) are found by themselves; everything of a part that "
                      "is not marked is air. Right-click removes the nearest point.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lv.addWidget(hint)

        box = QGroupBox("Import")
        bl = QHBoxLayout(box)
        self.part_group = QButtonGroup(self)
        self.part_buttons = {}
        for key, text in (("rotor", "Rotor only"), ("stator", "Stator only"), ("both", "Rotor and stator")):
            b = QRadioButton(text)
            b.setChecked(key == part)
            self.part_group.addButton(b)
            self.part_buttons[key] = b
            b.toggled.connect(lambda on: on and self._changed())
            bl.addWidget(b)
        lv.addWidget(box)

        self.role_group = QButtonGroup(self)
        self.role_buttons: dict[tuple[str, str], QRadioButton] = {}
        roles_box = QGroupBox("Role of the next click")
        grid = QGridLayout(roles_box)
        for col, (prt, roles) in enumerate((("rotor", ROTOR_ROLES), ("stator", STATOR_ROLES))):
            grid.addWidget(QLabel(f"<b>{prt.capitalize()}</b>"), 0, col)
            for row, (role, label) in enumerate(roles.items(), start=1):
                b = QRadioButton(label)
                b.setStyleSheet(f"QRadioButton {{ border-left: 6px solid {ROLE_COLORS[(prt, role)]}; "
                                "padding-left: 4px; }")
                self.role_group.addButton(b)
                self.role_buttons[(prt, role)] = b
                grid.addWidget(b, row, col)
        lv.addWidget(roles_box)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Part", "Role", "x [mm]", "y [mm]", "Magnetisation [°]"])
        head = self.table.horizontalHeader()  # columns as wide as their heading at least (no cut-off titles)
        head.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        head.setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setToolTip("Coordinates in mm (also for a drawing in other units), decimal point or comma.\n"
                              "Magnetisation of a magnet point: empty = automatic (perpendicular to the long side of "
                              "the magnet, into its pole). A direction set by hand passes on to the copies of the "
                              "magnet – give it for every magnet of one pole (e.g. Halbach segments).")
        self.table.itemChanged.connect(self._table_edited)
        self.table.setMinimumHeight(160)
        lv.addWidget(self.table, 1)
        rm = QPushButton("Remove Selected Points")
        rm.clicked.connect(self._remove_selected)
        lv.addWidget(rm)

        over = QGroupBox("Detected – change if needed")
        og = QGridLayout(over)
        self.poles = IntSpin()
        self.poles.setRange(0, 200)
        self.poles.setSpecialValueText("auto")
        self.poles.setSingleStep(2)
        self.slots = IntSpin()
        self.slots.setRange(0, 400)
        self.slots.setSpecialValueText("auto")
        self.consequent = QCheckBox("Consequent pole (magnet and iron poles alternate)")
        self.swap_rotor = QCheckBox("Swap the rotor's d- and q-axis")
        self.swap_stator = QCheckBox("Swap the slot and tooth axis")
        self.outer = Combo()
        for text, value in (("Rotor position: from the drawing", None), ("Rotor inside the stator", False),
                            ("Rotor outside the stator (outer runner)", True)):
            self.outer.addItem(text, value)
        self.magnetisation = Combo()
        for key, text in MAGNETISATIONS.items():
            self.magnetisation.addItem(f"Magnets: {text}", key)
        self.magnetisation.setToolTip("Magnetisation of the magnets without a direction of their own (table): "
                                      "parallel, perpendicular to the long side of each magnet (bar, V, spoke "
                                      "magnets), parallel to the pole axis (e.g. magnets in curved barriers) or "
                                      "radial. North poles drive their flux outwards through the air gap.")
        og.addWidget(QLabel("Poles:"), 0, 0)
        og.addWidget(self.poles, 0, 1)
        og.addWidget(QLabel("Slots:"), 0, 2)
        og.addWidget(self.slots, 0, 3)
        og.addWidget(self.consequent, 1, 0, 1, 4)
        og.addWidget(self.swap_rotor, 2, 0, 1, 2)
        og.addWidget(self.swap_stator, 2, 2, 1, 2)
        og.addWidget(self.outer, 3, 0, 1, 4)
        og.addWidget(self.magnetisation, 4, 0, 1, 4)
        for w in (self.poles, self.slots):
            w.valueChanged.connect(self._changed)
        for w in (self.consequent, self.swap_rotor, self.swap_stator):
            w.toggled.connect(self._changed)
        self.outer.currentIndexChanged.connect(self._changed)
        self.magnetisation.currentIndexChanged.connect(self._changed)
        lv.addWidget(over)

        self.layers = QListWidget()
        self.layers.setMaximumHeight(110)
        self.layers.setToolTip("DXF layers whose lines are read (construction lines – centre and hidden linetypes – "
                               "are off by default)")
        lv.addWidget(QLabel("Layers:"))
        lv.addWidget(self.layers)

        # what was detected, warnings and why Import is off: under the drawing (always in view), not at the end of the
        # scrolling left column
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setObjectName("infoBox")
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info_scroll = QScrollArea()
        self.info_scroll.setWidgetResizable(True)
        self.info_scroll.setWidget(self.info)
        self.info_scroll.setMinimumHeight(90)
        scroll = QScrollArea()  # the left column scrolls when the dialog is small
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(left)
        split.addWidget(scroll)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(layout="constrained")
        self.ax = self.figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, right)
        rv.addWidget(self.toolbar)
        rv.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self._clicked)
        right_split = QSplitter(Qt.Orientation.Vertical)
        right_split.addWidget(right)
        right_split.addWidget(self.info_scroll)
        right_split.setStretchFactor(0, 1)
        right_split.setSizes([620, 160])
        split.addWidget(right_split)
        split.setSizes([430, 820])

        v = QVBoxLayout(self)
        v.addWidget(split, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)

        settings = settings or {}
        self.poles.setValue(int(settings.get("poles") or 0))
        self.slots.setValue(int(settings.get("slots") or 0))
        self.consequent.setChecked(bool(settings.get("consequent_pole")))
        self.swap_rotor.setChecked(bool(settings.get("rotor_swap_axis")))
        self.swap_stator.setChecked(bool(settings.get("stator_swap_axis")))
        self.outer.setCurrentIndex({False: 1, True: 2}.get(settings.get("rotor_outer"), 0))
        self.magnetisation.setCurrentIndex(max(0, self.magnetisation.findData(settings.get("magnetisation",
                                                                                           "normal"))))
        self._load_layers()
        self._first_role()
        self._fill_table()
        self._read()
        self._fit_to_screen(1250, 820)

    def _fit_to_screen(self, width: int, height: int) -> None:
        """Start size ``width`` × ``height``, at most the free area of the screen (without the taskbar, the title bar
        kept on it), centred there: Import and Cancel stay in view at any scaling."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(width, height)
            return
        avail = screen.availableGeometry()
        frame = 40  # title bar and frame of the window
        width = min(width, max(avail.width() - 16, 320))
        height = min(height, max(avail.height() - frame, 240))
        self.resize(width, height)
        self.move(avail.x() + (avail.width() - width) // 2, avail.y() + max(0, (avail.height() - height - frame) // 2))

    def accept(self) -> None:
        """Import: only a plausible detection of the current points and settings (a pending one runs first), and
        only if ``confirm`` agrees – else the dialog stays open with its points."""
        if self._timer.isActive():
            self._timer.stop()
            self._detect()
        if self.result is None:
            return
        if self._confirm is not None and not self._confirm():
            return
        super().accept()

    # ------------------------------------------------------------------------------------------ state
    @property
    def part(self) -> str:
        return next(k for k, b in self.part_buttons.items() if b.isChecked())

    def settings(self) -> dict:
        s = {"poles": self.poles.value() or None, "slots": self.slots.value() or None,
             "consequent_pole": self.consequent.isChecked(), "rotor_swap_axis": self.swap_rotor.isChecked(),
             "stator_swap_axis": self.swap_stator.isChecked(), "rotor_outer": self.outer.currentData(),
             "magnetisation": self.magnetisation.currentData()}
        out = {k: v for k, v in s.items() if v not in (None, False, "normal")}
        if s["rotor_outer"] is False:  # "inside the stator" is a choice (None: from the drawing)
            out["rotor_outer"] = False
        return out

    def _parts(self) -> tuple[str, ...]:
        return ("rotor", "stator") if self.part == "both" else (self.part,)

    def _first_role(self) -> None:
        for (prt, role), b in self.role_buttons.items():
            b.setEnabled(prt in self._parts())
        checked = next(((k, b) for k, b in self.role_buttons.items() if b.isChecked()), None)
        if checked is None or not checked[1].isEnabled():
            self.role_buttons[(self._parts()[0], "iron")].setChecked(True)

    def _role(self) -> tuple[str, str]:
        return next(k for k, b in self.role_buttons.items() if b.isChecked())

    # ------------------------------------------------------------------------------------------ reading
    def _load_layers(self) -> None:
        try:
            layers = dxf_layers(self.path)
        except Exception as e:  # noqa: BLE001 – shown in the dialog
            self.info.setText(f"<b>The file could not be read:</b> {e}")
            return
        self.layers.blockSignals(True)
        for ly in layers:
            item = QListWidgetItem(f"{ly['name']}  ({ly['curves']} curves{', construction' if ly['construction'] else ''})")
            item.setData(Qt.ItemDataRole.UserRole, ly["name"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = ly["name"] in self._given_layers if self._given_layers is not None else not ly["construction"]
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.layers.addItem(item)
        self.layers.blockSignals(False)
        self.layers.itemChanged.connect(lambda _i: self._read())

    def layer_names(self) -> list[str]:
        return [self.layers.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.layers.count())
                if self.layers.item(i).checkState() == Qt.CheckState.Checked]

    def _read(self) -> None:
        self._read_error = ""
        try:
            self.drawing = read_dxf(self.path, layers=self.layer_names(), tolerance=self.tolerance)
        except Exception as e:  # noqa: BLE001
            self.drawing = None
            self._read_error = str(e)
        self._detect()

    # ------------------------------------------------------------------------------------------ points
    def _clicked(self, event) -> None:
        if event.inaxes is not self.ax or self.toolbar.mode or self.drawing is None or event.xdata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        if event.button == 3:  # right: remove the nearest point
            if self.points:
                k = min(range(len(self.points)), key=lambda i: math.hypot(self.points[i].x - x, self.points[i].y - y))
                del self.points[k]
                self._fill_table()
                self._changed()
            return
        if event.button != 1:
            return
        if self.drawing.face_at(x, y) is None:
            self.info.setText("This point lies in no closed region of the drawing."
                              + "".join(f"<br><span style='color:#C0392B'>{html.escape(oc['message'])}</span>"
                                        for oc in self.drawing.open_contours))
            return
        prt, role = self._role()
        self.points.append(RegionPoint(prt, role, round(x, 4), round(y, 4)))
        self._fill_table()
        self._changed()

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.points))
        for r, p in enumerate(self.points):
            for c, text in enumerate((p.part, p.role, f"{p.x:g}", f"{p.y:g}",
                                      "" if p.direction is None else f"{p.direction:g}")):
                item = QTableWidgetItem(text)
                editable = c in (2, 3) or (c == 4 and p.role == "magnet")
                if not editable:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)

    def _table_edited(self, item: QTableWidgetItem) -> None:
        p, col = self.points[item.row()], item.column()
        if col not in (2, 3, 4):
            return
        text = item.text().strip()
        try:
            value = _number(text) if text or col != 4 else None
        except ValueError:
            value = None
            what = "a direction in degrees (empty: automatic)" if col == 4 else "a coordinate in mm"
            self.info.setText(f"<span style='color:#C0392B'>“{html.escape(text)}” is no number – enter {what}, "
                              "e.g. 12.5 or 12,5.</span>")
        else:
            if col == 2:
                p.x = value
            elif col == 3:
                p.y = value
            else:
                p.direction = value % 360.0 if value is not None else None
            self._changed()
        old = {2: p.x, 3: p.y, 4: p.direction}[col]
        self.table.blockSignals(True)  # the value as taken ("12,5" -> "12.5"), the old one for a wrong entry
        item.setText("" if old is None else f"{old:g}")
        self.table.blockSignals(False)

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.points[r]
        self._fill_table()
        self._changed()

    # ------------------------------------------------------------------------------------------ detection
    def _changed(self, *_args) -> None:
        self._first_role()
        self.consequent.setEnabled("rotor" in self._parts())
        self.magnetisation.setEnabled("rotor" in self._parts())
        self.swap_rotor.setEnabled("rotor" in self._parts())
        self.poles.setEnabled("rotor" in self._parts())
        self.swap_stator.setEnabled("stator" in self._parts())
        self.slots.setEnabled("stator" in self._parts())
        self._timer.start()

    def _detect(self) -> None:
        """Detection with the current points and settings; Import only with a plausible result (else the reason)."""
        self.result = None
        self._detections = {}
        msg, ok, why = [], False, ""
        red = lambda text: f"<span style='color:#C0392B'>{html.escape(str(text)).replace(chr(10), '<br>')}</span>"
        if self.drawing is None:
            why = "The file could not be read."
            if getattr(self, "_read_error", ""):
                msg.append(f"<b>The file could not be read:</b> {html.escape(self._read_error)}")
        else:
            pts = [p for p in self.points if p.part in self._parts()]
            missing = [prt for prt in self._parts() if not any(p.part == prt and p.role == "iron" for p in pts)]
            if missing:
                why = f"Mark the iron of the {' and the '.join(missing)} (choose the role, click into it)."
                msg.append(why)
                msg += [red(oc["message"]) for oc in self.drawing.open_contours]  # visible before the first click
            else:
                try:
                    self.result = import_drawing(self.drawing, self.part, pts, **self.settings())
                    self._detections = self.result["detections"]
                    ok = True
                except Exception as e:  # noqa: BLE001 – the user's input: shown
                    self._detections = dict(getattr(e, "detections", {}) or {})
                    why = str(e)
                    msg.append("<b>Import is not possible:</b>")
                    msg.append(red(e))
                    msg += self._summary(heads_only=True)
        if ok:
            msg = self._summary()
        self.info.setText("<br>".join(msg) or "")
        ok_button = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_button.setEnabled(ok)
        ok_button.setToolTip("" if ok else why)
        self._draw()

    def _summary(self, heads_only: bool = False) -> list[str]:
        """What was detected; ``heads_only``: the import was refused – the detection without the built parts."""
        out = []
        d = self.drawing
        for prt, det in self._detections.items():
            counts: dict[str, int] = {}
            for role in det.faces.values():
                counts[role] = counts.get(role, 0) + 1
            found = ", ".join(f"{n} × {role}" for role, n in counts.items())
            kind = "drawing: full circle" if det.full else f"drawing: sector {det.sector[1] - det.sector[0]:.4g}°"
            if heads_only:
                n, what = (det.poles, "pole") if prt == "rotor" else (det.slots, "slot")
                count = f"{n} {what}{'' if n == 1 else 's'}"
                out.append(f"Detected – {prt}: {count}; {found}; {len(det.air)} regions of air ({kind})")
                continue
            if prt == "rotor":
                rot = self.result["rotor"]
                head = (f"<b>Rotor</b>: {det.poles} poles{' (consequent pole)' if det.poles != det.repeats else ''}, "
                        f"{'outside' if det.outer else 'inside'} the stator, d-axis at {det.axis:.3f}°, "
                        f"radius at the air gap {rot.r_gap:.3f} mm")
            else:
                st = self.result["stator"]
                head = (f"<b>Stator</b>: {det.slots} slots, slots open {'outwards' if det.outer else 'at the bore'}, "
                        f"slot axis at {det.axis:.3f}°, radius at the air gap {st.r_gap:.3f} mm")
            out.append(f"{head}<br>&nbsp;&nbsp;{found}; {len(det.air)} regions of air ({kind})")
        if heads_only:
            return out
        if self.result["rotor"] is not None and self.result["stator"] is not None:
            r, s = self.result["rotor"], self.result["stator"]
            out.append(f"Air gap {abs(s.r_gap - r.r_gap):.3f} mm")
        out += [f"{html.escape(w)}" for w in self.result["warnings"]]
        if d is not None and not d.faces:
            out.append("No closed regions in the drawing.")
        return out

    # ------------------------------------------------------------------------------------------ drawing
    def _draw(self) -> None:
        ax = self.ax
        lim = (ax.get_xlim(), ax.get_ylim()) if ax.has_data() else None
        ax.clear()
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        d = self.drawing
        if d is None or not d.faces:
            self.canvas.draw_idle()
            return
        colors = ["none"] * len(d.faces)
        for prt, det in self._detections.items():
            for i, role in det.faces.items():
                colors[i] = ROLE_COLORS[(prt, role)]
            for i in det.air:
                colors[i] = ROLE_COLORS[(prt, "air")]
        ax.add_collection(PathCollection([_path(f) for f in d.faces], facecolors=colors, edgecolors="#334155",
                                         linewidths=0.4))
        for oc in d.open_contours:  # where an outline does not close
            ax.plot([oc["x"]], [oc["y"]], "o", ms=14, mfc="none", mec="#C0392B", mew=2, zorder=7)
            ax.annotate(f"open: gap {oc['gap']:.3g} mm", (oc["x"], oc["y"]), xytext=(9, -12),
                        textcoords="offset points", fontsize=8, color="#C0392B", zorder=7)
        for p in self.points:
            ax.plot([p.x], [p.y], "o", ms=7, mfc=ROLE_COLORS[(p.part, p.role)], mec="black", zorder=5)
            ax.annotate(SHORT[p.role], (p.x, p.y), xytext=(5, 5), textcoords="offset points", fontsize=8, zorder=6)
            if p.direction is not None:
                L = 0.05 * max(d.bounds[2] - d.bounds[0], 1.0)
                ax.annotate("", xy=(p.x + L * math.cos(math.radians(p.direction)),
                                    p.y + L * math.sin(math.radians(p.direction))), xytext=(p.x, p.y),
                            arrowprops={"arrowstyle": "-|>", "color": "black"}, zorder=6)
        if self.result is not None:  # the detected d-axis / slot axis (every period)
            for prt, det in self.result["detections"].items():
                obj = self.result[prt]
                r = obj.r_gap * 1.08 if prt == "rotor" else obj.r_gap
                n = det.repeats if det.full else max(1, round((det.sector[1] - det.sector[0]) / det.period))
                start = det.axis if det.full else det.sector[0] + ((det.axis - det.sector[0]) % det.period)
                for k in range(n):
                    a = math.radians(start + k * det.period)
                    ax.plot([0, r * math.cos(a)], [0, r * math.sin(a)], color="#2563EB" if prt == "rotor" else
                            "#F59E0B", lw=0.8, ls="--", zorder=4)
        x0, y0, x1, y1 = d.bounds
        pad = 0.03 * max(x1 - x0, y1 - y0)
        if lim is not None:
            ax.set_xlim(*lim[0])
            ax.set_ylim(*lim[1])
        else:
            ax.set_xlim(x0 - pad, x1 + pad)
            ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_title("Regions by role (blue dashed: d-axes, orange dashed: slot axes)", fontsize=9)
        self.canvas.draw_idle()
