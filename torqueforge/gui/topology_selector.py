"""Three-stage machine topology selection: the stator/rotor arrangement (inner runner, outer runner, double rotor)
and the rotor family (EESM, PMSM, SynRM, PMa-SynRM) as buttons with schematic cross-sections, then the exact
rotor design of that family in a drop-down list."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from ..geometry.catalog import MACHINE_TYPES, _family_tree, topology_path
from .widgets import TopologyCombo

ARRANGEMENTS = (  # key, type-id prefix, button text, tooltip
    ("inner", "", "Inner Runner", "Rotor inside the stator (slots at the bore)"),
    ("outer", "outer_", "Outer Runner", "Rotor outside the stator (slots at the stator outside)"),
    ("double", "double_", "Double Rotor", "Stator between an inner and an outer rotor (two air gaps)"),
)
_PREFIX = {key: prefix for key, prefix, _, _ in ARRANGEMENTS}
DEFAULT_TYPE = "ipmsm_v"  # shown at startup and for a new model: IPMSM with a single V
# design shown when a family is first chosen (else its first design): salient-pole EESM, U-barrier PMa-SynRM
_FAMILY_DEFAULT = {"eesm": "eesm", "pmasynrm": "pmasynrm_u"}
# outer runner and double rotor: surface magnets when first chosen with a PMSM
_ARRANGEMENT_DEFAULT = {"outer": "spmsm", "double": "spmsm"}
# design of a family when first shown in an arrangement (over the family default): the isotropic outer-runner EESM
_PAIR_DEFAULT = {("outer", "eesm"): "eesm_non_salient"}
FAMILIES = (  # key, button text, tooltip
    ("eesm", "EESM", "Electrically excited synchronous machine: field winding on the rotor"),
    ("hesm", "HESM", "Hybrid-excited synchronous machine: field winding and magnets on the rotor (inner runner)"),
    ("pmsm", "PMSM", "Permanent magnet synchronous machine: surface (SPM) or interior (IPM) magnets"),
    ("synrm", "SynRM", "Synchronous reluctance machine: flux barriers, no magnets"),
    ("pmasynrm", "PMa-SynRM", "PM-assisted synchronous reluctance machine: magnets in the flux barriers"),
)

STATOR_COLOR, ROTOR_COLOR, SHAFT_COLOR = "#9AA7B8", "#2F6FB2", "#E5E9EF"
NORTH, SOUTH, COPPER, BARRIER = "#DC2626", "#16A34A", "#E08A2E", "#FFFFFF"
_EDGE = "#334155"


def base_type(type_id: str) -> str:
    """Rotor design without the arrangement prefix (``outer_ipmsm_v`` -> ``ipmsm_v``)."""
    for prefix in ("outer_", "double_"):
        if type_id.startswith(prefix):
            return type_id[len(prefix):]
    return type_id


def _leaves(nodes) -> list[str]:
    out = []
    for key, rest in nodes:
        out += _leaves(rest) if isinstance(rest, tuple) else [key]
    return out


# family key -> subtree of the inner-runner tree; base type -> family key
_FAMILY_TREES = dict(zip((k for k, _, _ in FAMILIES), (sub for _, sub in _family_tree("")), strict=True))
FAMILY_OF = {t: fam for fam, sub in _FAMILY_TREES.items() for t in _leaves(sub)}


def _available(arrangement: str, family: str) -> bool:
    """Whether the family has designs in the arrangement (hybrid excitation: inner runners only)."""
    return any(_PREFIX[arrangement] + t in MACHINE_TYPES for t in _leaves(_FAMILY_TREES[family]))


def _prefixed(nodes, prefix: str):
    return tuple((k, _prefixed(rest, prefix)) if isinstance(rest, tuple) else (prefix + k, rest) for k, rest in nodes)


# ---------------------------------------------------------------------- icons
def _ring(p: QPainter, c: QPointF, r0: float, r1: float, color: str, slots: int = 0, slots_inside=True):
    """Ring r0..r1 (r0 = 0: disk); ``slots``: slot notches on the inner edge (``slots_inside`` True), the
    outer edge (False) or both ("both"), like a stator."""
    path = QPainterPath()
    path.addEllipse(c, r1, r1)
    if r0 > 0:
        hole = QPainterPath()
        hole.addEllipse(c, r0, r0)
        path = path.subtracted(hole)
    if slots:
        depth, width = 0.32 * (r1 - r0), 0.55 * math.pi / slots
        sides = {"both": ((r0 - 1, r0 + depth), (r1 - depth, r1 + 1)), True: ((r0 - 1, r0 + depth),),
                 False: ((r1 - depth, r1 + 1),)}[slots_inside]
        for k in range(slots):
            t = 2 * math.pi * (k + 0.5) / slots
            for r_a, r_b in sides:
                path = path.subtracted(_polar_poly(c, [(r_a, t - width), (r_b, t - width), (r_b, t + width),
                                                       (r_a, t + width)]))
    p.setBrush(QBrush(QColor(color)))
    p.setPen(QPen(QColor(_EDGE), 0.8))
    p.drawPath(path)


def _path(pts) -> QPainterPath:
    path = QPainterPath()
    path.moveTo(pts[0])
    for q in pts[1:]:
        path.lineTo(q)
    path.closeSubpath()
    return path


def _polar_poly(c: QPointF, polar) -> QPainterPath:
    """Closed polygon from (r, θ) points (θ counter-clockwise, screen y downwards)."""
    return _path([QPointF(c.x() + r * math.cos(t), c.y() - r * math.sin(t)) for r, t in polar])


def _xy(c: QPointF, x: float, y: float, theta: float) -> QPointF:
    """Pole-frame point (x along the pole axis at angle ``theta``) on screen."""
    ct, st = math.cos(theta), math.sin(theta)
    return QPointF(c.x() + x * ct - y * st, c.y() - (x * st + y * ct))


def _rect(c: QPointF, theta: float, x0: float, x1: float, h: float, y0: float = 0.0, tilt: float = 0.0,
          pivot: float = 0.0) -> QPainterPath:
    """Rectangle x0..x1 × (y0 ± h/2) in the pole frame of the pole at ``theta``, optionally tilted by ``tilt``
    [rad] about the point (``pivot``, y0)."""
    ct, st = math.cos(tilt), math.sin(tilt)
    pts = []
    for x, y in ((x0, -h / 2), (x1, -h / 2), (x1, h / 2), (x0, h / 2)):
        dx = x - pivot
        pts.append(_xy(c, pivot + dx * ct - y * st, y0 + dx * st + y * ct, theta))
    return _path(pts)


def _magnets(p: QPainter, c: QPointF, r0: float, r1: float, poles: int = 4):
    """Pole arcs (alternating N/S) between r0 and r1."""
    span = 360 / poles
    for k in range(poles):
        path = QPainterPath()
        start = k * span + 0.12 * span
        sweep = 0.76 * span
        path.arcMoveTo(QRectF(c.x() - r1, c.y() - r1, 2 * r1, 2 * r1), start)
        path.arcTo(QRectF(c.x() - r1, c.y() - r1, 2 * r1, 2 * r1), start, sweep)
        path.arcTo(QRectF(c.x() - r0, c.y() - r0, 2 * r0, 2 * r0), start + sweep, -sweep)
        path.closeSubpath()
        p.setBrush(QBrush(QColor(NORTH if k % 2 == 0 else SOUTH)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(path)


def _canvas(size: int):
    pm = QPixmap(size * 2, size * 2)  # drawn at double resolution
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    return pm, p, QPointF(size, size), size * 0.95


def arrangement_icon(key: str, size: int = 56) -> QIcon:
    """Schematic cross-section: stator grey with slots, rotor blue with magnets."""
    pm, p, c, R = _canvas(size)
    if key == "inner":
        _ring(p, c, 0.62 * R, R, STATOR_COLOR, slots=12, slots_inside=True)
        _ring(p, c, 0.0, 0.56 * R, ROTOR_COLOR)
        _magnets(p, c, 0.47 * R, 0.56 * R)
        _ring(p, c, 0.0, 0.16 * R, SHAFT_COLOR)
    elif key == "outer":
        _ring(p, c, 0.76 * R, R, ROTOR_COLOR)
        _magnets(p, c, 0.76 * R, 0.85 * R)
        _ring(p, c, 0.25 * R, 0.70 * R, STATOR_COLOR, slots=12, slots_inside=False)
    else:  # double rotor
        _ring(p, c, 0.82 * R, R, ROTOR_COLOR)
        _magnets(p, c, 0.82 * R, 0.89 * R)
        _ring(p, c, 0.44 * R, 0.77 * R, STATOR_COLOR, slots=12, slots_inside="both")
        _ring(p, c, 0.0, 0.39 * R, ROTOR_COLOR)
        _magnets(p, c, 0.31 * R, 0.39 * R)
        _ring(p, c, 0.0, 0.12 * R, SHAFT_COLOR)
    p.end()
    return QIcon(pm)


def _barriers(c: QPointF, R: float, theta: float, layers=(0.20, 0.44), thick: float = 0.11, poles: int = 4):
    """Circular-arc flux barriers of the pole at ``theta`` (centred where the tangents at the pole boundaries
    meet), cut a thin bridge below the rotor surface. Returns ``(barrier paths, radial position of each)``."""
    x_c = R / math.cos(math.pi / poles)
    inside = QPainterPath()
    inside.addEllipse(c, 0.90 * R, 0.90 * R)
    out, mids = [], []
    for d in layers:
        r_o = x_c - (R - d * R)
        centre = _xy(c, x_c, 0.0, theta)
        ring = QPainterPath()
        ring.addEllipse(centre, r_o + thick * R, r_o + thick * R)
        hole = QPainterPath()
        hole.addEllipse(centre, r_o, r_o)
        out.append(ring.subtracted(hole).intersected(inside))
        mids.append(x_c - r_o - thick * R / 2)
    return out, mids


def family_icon(key: str, size: int = 56) -> QIcon:
    """Schematic rotor of a family: EESM salient poles with field coils, PMSM interior V magnets, SynRM flux
    barriers, PMa-SynRM barriers with magnets."""
    pm, p, c, R = _canvas(size)
    poles = 4
    thetas = [math.pi / 4 + k * 2 * math.pi / poles for k in range(poles)]  # pole axes
    p.setPen(QPen(QColor(_EDGE), 0.8))
    if key in ("eesm", "hesm"):
        core = QPainterPath()
        core.addEllipse(c, 0.45 * R, 0.45 * R)
        rim = QPainterPath()
        rim.addEllipse(c, 0.97 * R, 0.97 * R)
        for th in thetas:  # pole body and shoe
            core = core.united(_rect(c, th, 0.3 * R, 0.80 * R, 0.30 * R))
            core = core.united(rim.intersected(_rect(c, th, 0.78 * R, 1.0 * R, 0.80 * R)))
        p.setBrush(QColor(ROTOR_COLOR))
        p.drawPath(core)
        p.setBrush(QColor(COPPER))
        for th in thetas:  # coil sides beside the pole body
            for side in (-1, 1):
                p.drawPath(_rect(c, th, 0.47 * R, 0.76 * R, 0.13 * R, side * 0.225 * R))
        if key == "hesm":  # a magnet bar across every pole body
            p.setPen(Qt.PenStyle.NoPen)
            for k, th in enumerate(thetas):
                p.setBrush(QColor(NORTH if k % 2 == 0 else SOUTH))
                p.drawPath(_rect(c, th, 0.60 * R, 0.70 * R, 0.24 * R))
    elif key == "pmsm":
        _ring(p, c, 0.0, 0.97 * R, ROTOR_COLOR)
        p.setPen(Qt.PenStyle.NoPen)
        for k, th in enumerate(thetas):  # interior V magnets opening towards the rotor surface
            p.setBrush(QColor(NORTH if k % 2 == 0 else SOUTH))
            for side in (-1, 1):
                p.drawPath(_rect(c, th, 0.40 * R, 0.84 * R, 0.10 * R, side * 0.06 * R, tilt=side * 0.40,
                                 pivot=0.40 * R))
    else:  # SynRM / PMa-SynRM
        _ring(p, c, 0.0, 0.97 * R, ROTOR_COLOR)
        for k, th in enumerate(thetas):
            bands, mids = _barriers(c, R, th)
            p.setBrush(QColor(BARRIER))
            p.setPen(QPen(QColor(_EDGE), 0.6))
            for b in bands:
                p.drawPath(b)
            if key == "pmasynrm":  # magnets in the middle of the barriers
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(NORTH if k % 2 == 0 else SOUTH))
                for j, x in enumerate(mids):
                    p.drawPath(_rect(c, th, x - 0.045 * R, x + 0.045 * R, (0.22 if j == 0 else 0.34) * R))
    _ring(p, c, 0.0, 0.17 * R, SHAFT_COLOR)
    p.end()
    return QIcon(pm)


STATOR_TYPES = (  # double-rotor stator construction: key, button text, tooltip
    ("yoked", "Common Yoke", "Slots on both sides of a common yoke, two windings in series"),
    ("yokeless", "Yokeless, Segmented",
     "Separate tooth segments from gap to gap, through-slots with one winding; no yoke (less iron)"),
)


def stator_icon(key: str, size: int = 56) -> QIcon:
    """Double-rotor stator: a ring with slots on both sides (common yoke) or separate tooth segments."""
    pm, p, c, R = _canvas(size)
    _ring(p, c, 0.84 * R, 0.98 * R, ROTOR_COLOR)
    _ring(p, c, 0.0, 0.40 * R, ROTOR_COLOR)
    if key == "yoked":
        _ring(p, c, 0.45 * R, 0.79 * R, STATOR_COLOR, slots=12, slots_inside="both")
    else:
        n = 12
        p.setBrush(QColor(STATOR_COLOR))
        p.setPen(QPen(QColor(_EDGE), 0.8))
        for k in range(n):  # tooth segments: wide tips at both gaps, narrow body
            t = 2 * math.pi * k / n
            w_tip, w_body = 0.36 * math.pi / n * 2, 0.16 * math.pi / n * 2
            pts = [(0.45 * R, t - w_tip), (0.52 * R, t - w_tip), (0.55 * R, t - w_body), (0.69 * R, t - w_body),
                   (0.72 * R, t - w_tip), (0.79 * R, t - w_tip), (0.79 * R, t + w_tip), (0.72 * R, t + w_tip),
                   (0.69 * R, t + w_body), (0.55 * R, t + w_body), (0.52 * R, t + w_tip), (0.45 * R, t + w_tip)]
            p.drawPath(_polar_poly(c, pts))
    _ring(p, c, 0.0, 0.12 * R, SHAFT_COLOR)
    p.end()
    return QIcon(pm)


def _heading(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("sectionHead")
    return lab


def _button_row(layout, items, icon_fn, on_click) -> tuple[QButtonGroup, dict]:
    grid = QGridLayout()
    grid.setSpacing(10)
    group = QButtonGroup()
    group.setExclusive(True)
    buttons = {}
    for col, (key, text, tip) in enumerate(items):
        b = QToolButton()
        b.setCheckable(True)
        b.setIcon(icon_fn(key))
        b.setObjectName("tile")
        b.setIconSize(QSize(56, 56))
        b.setText(text)
        b.setToolTip(tip)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        b.setSizePolicy(b.sizePolicy().horizontalPolicy().Expanding, b.sizePolicy().verticalPolicy())
        group.addButton(b)
        buttons[key] = b
        b.clicked.connect(lambda _c=False, k=key: on_click(k))
        grid.addWidget(b, 0, col)
        grid.setColumnStretch(col, 1)
    layout.addLayout(grid)
    return group, buttons


class TopologySelector(QWidget):
    """Arrangement and family buttons + design list. ``currentData()`` is the machine type id; ``changed``
    fires when it changes (``set_type`` with ``silent=True`` restores a type without signal)."""

    changed = Signal(str)
    stator_type_changed = Signal(str)  # double rotor: "yoked" / "yokeless"

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        v.addWidget(_heading("Arrangement"))
        self.group, self.buttons = _button_row(v, [(k, t, tip) for k, _p, t, tip in ARRANGEMENTS], arrangement_icon,
                                               self._arrangement_clicked)
        self.group.setParent(self)
        v.addSpacing(12)
        v.addWidget(_heading("Rotor Family"))
        self.family_group, self.family_buttons = _button_row(v, FAMILIES, family_icon, self._family_clicked)
        self.family_group.setParent(self)
        v.addSpacing(12)
        v.addWidget(_heading("Rotor Design"))
        self.combos: dict[tuple[str, str], TopologyCombo] = {}
        for arr, prefix, _t, _tip in ARRANGEMENTS:
            for fam, _ft, _fip in FAMILIES:
                if not _available(arr, fam):  # e.g. hybrid excitation: inner runners only
                    continue
                combo = TopologyCombo(_prefixed(_FAMILY_TREES[fam], prefix), topology_path)
                combo.currentIndexChanged.connect(lambda _i, k=(arr, fam): self._design_changed(k))
                combo.setVisible(False)
                self.combos[(arr, fam)] = combo
                v.addWidget(combo)
        # 4 · stator construction (double rotor only)
        self.stator_box = QWidget()
        sb = QVBoxLayout(self.stator_box)
        sb.setContentsMargins(0, 12, 0, 0)
        sb.addWidget(_heading("Stator Construction"))
        self.stator_group, self.stator_buttons = _button_row(sb, STATOR_TYPES, stator_icon, self._stator_clicked)
        self.stator_group.setParent(self)
        v.addWidget(self.stator_box)
        self._stator_type = "yoked"
        self._arrangement, self._family = "inner", "eesm"
        self._silent = False
        self.reset_memory()

    def reset_memory(self) -> None:
        """Forget the designs chosen so far (a new model / an opened project): the start type, nothing visited."""
        self._last: dict[str, str] = {}  # family -> last rotor design (base type), any arrangement
        self._last_pair: dict[tuple[str, str], str] = {}  # (arrangement, family) -> last design shown there
        self._visited: set[str] = {"inner"}  # arrangements chosen so far
        self.set_type(DEFAULT_TYPE, silent=True)

    def _remember(self, type_id: str) -> None:
        """``type_id`` is the accepted topology: the design of its family and of its (arrangement, family) pair."""
        arr, fam = MACHINE_TYPES[type_id].arrangement, FAMILY_OF[base_type(type_id)]
        self._last[fam] = self._last_pair[(arr, fam)] = base_type(type_id)
        self._visited.add(arr)

    # ------------------------------------------------------------------ API
    def currentData(self) -> str:
        return self.combos[(self._arrangement, self._family)].currentData()

    def set_type(self, type_id: str, silent: bool = False) -> None:
        arr, fam = MACHINE_TYPES[type_id].arrangement, FAMILY_OF[base_type(type_id)]
        self._silent = True
        try:
            self._arrangement, self._family = arr, fam
            for key, b in self.buttons.items():
                b.setChecked(key == arr)
                b.setEnabled(_available(key, fam))
            for key, b in self.family_buttons.items():
                b.setChecked(key == fam)
                b.setEnabled(_available(arr, key))
            for key, combo in self.combos.items():
                combo.setVisible(key == (arr, fam))
            combo = self.combos[(arr, fam)]
            combo.setCurrentIndex(combo.findData(type_id))
            self.stator_box.setVisible(arr == "double")
        finally:
            self._silent = False
        if silent:  # set by the window (a project, a declined change restored): the accepted topology
            self._remember(type_id)
            return
        self.changed.emit(type_id)
        if self.currentData() == type_id:  # accepted (a declined change restores the old type silently)
            self._remember(type_id)

    def set_stator_type(self, key: str) -> None:
        """Show the stator construction of the double-rotor stator form (no signal)."""
        self._stator_type = key
        for k, b in self.stator_buttons.items():
            b.setChecked(k == key)

    # ------------------------------------------------------------------ events
    def _stator_clicked(self, key: str) -> None:
        if key != self._stator_type:
            self.set_stator_type(key)
            self.stator_type_changed.emit(key)

    def _arrangement_clicked(self, key: str) -> None:
        if key != self._arrangement:  # the design last used in that arrangement, else the same rotor design
            base = self._last_pair.get((key, self._family))
            if base is None:  # (first time there: the default of the arrangement / of the pair)
                base = base_type(self.currentData())
                if key not in self._visited and self._family == "pmsm":
                    base = _ARRANGEMENT_DEFAULT.get(key, base)
                base = _PAIR_DEFAULT.get((key, self._family), base)
            self.set_type(_PREFIX[key] + base)

    def _family_clicked(self, fam: str) -> None:
        if fam != self._family:  # the design last used in that family, else its first one
            base = self._last_pair.get((self._arrangement, fam))
            if base is None:
                base = self._last.get(fam) or _FAMILY_DEFAULT.get(fam) or _leaves(_FAMILY_TREES[fam])[0]
                base = _PAIR_DEFAULT.get((self._arrangement, fam), base)
            if _PREFIX[self._arrangement] + base not in MACHINE_TYPES:
                base = _leaves(_FAMILY_TREES[fam])[0]
            self.set_type(_PREFIX[self._arrangement] + base)

    def _design_changed(self, key) -> None:
        if key == (self._arrangement, self._family) and not self._silent:
            type_id = self.currentData()
            self.changed.emit(type_id)
            if self.currentData() == type_id:  # accepted
                self._remember(type_id)
