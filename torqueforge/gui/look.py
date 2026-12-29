"""The parts of the design shared by every page: line icons, pictograms, cards and sections, and the split of an input
label into its name, symbol and unit.

Icons are drawn as SVG on a 16 × 16 grid in the colour asked for, pictograms are small cross-sections with one part in
colour. Nothing here knows the machine or the window.
"""

from __future__ import annotations

import functools
import math
import re
from html import escape

from PySide6.QtCore import QByteArray, QEvent, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QFontMetricsF, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTabWidget, QToolBar, QToolButton, QToolTip, QVBoxLayout, QWidget

from . import theme

# ---------------------------------------------------------------- line icons (16 x 16)
ICONS = {
    "new": "M4 2h5l3 3v9H4zM9 2v3h3",
    "open": "M2 13V4h4l1.5 2H14v7z",
    "save": "M3 3h8l2 2v8H3zM5.5 3v3h4V3M5 13V9h6v4",
    "help": "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12M6.3 6.3a1.8 1.8 0 1 1 2.4 1.9c-.5.2-.7.5-.7 1M8 11.2v.1",
    "info": "M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12M8 7.3v3.6M8 5v.1",
    "home": "M2.5 8 8 3l5.5 5M4 7v6h8V7",
    "move": "M8 2v12M2 8h12M6 4l2-2 2 2M6 12l2 2 2-2M4 6 2 8l2 2M12 6l2 2-2 2",
    "zoom": "M7 11.5a4.5 4.5 0 1 0 0-9 4.5 4.5 0 0 0 0 9M10.3 10.3 14 14",
    "dl": "M8 2v8M5 7.5 8 10.5l3-3M3 13.5h10",
    "chev": "M6 4l4 4-4 4",
    "down": "M4 6l4 4 4-4",
    "play": "M5 3.5v9l7.5-4.5z",
    "pause": "M5.5 3.5v9M10.5 3.5v9",
    "check": "M3.5 8.5 6.5 11.5 12.5 5",
    "warn": "M8 2.5 14.5 13.5h-13zM8 6.5v3.4M8 11.6v.1",
    "gear": "M12.56 6.86 L14.53 7.02 L14.53 8.98 L12.56 9.14 L12.03 10.42 L13.31 11.93 L11.93 13.31 L10.42 12.03 "
            "L9.14 12.56 L8.98 14.53 L7.02 14.53 L6.86 12.56 L5.58 12.03 L4.07 13.31 L2.69 11.93 L3.97 10.42 "
            "L3.44 9.14 L1.47 8.98 L1.47 7.02 L3.44 6.86 L3.97 5.58 L2.69 4.07 L4.07 2.69 L5.58 3.97 L6.86 3.44 "
            "L7.02 1.47 L8.98 1.47 L9.14 3.44 L10.42 3.97 L11.93 2.69 L13.31 4.07 L12.03 5.58zM10.1 8a2.1 2.1 0 1 "
            "1-4.2 0 2.1 2.1 0 0 1 4.2 0z",
    "sun": "M8 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1 1M11.6 11.6l1 1"
           "M3.4 12.6l1-1M11.6 4.4l1-1",
    "moon": "M13 9.5A5.5 5.5 0 1 1 6.5 3a4.5 4.5 0 0 0 6.5 6.5z",
    "table": "M2.5 3.5h11v9h-11zM2.5 6.5h11M6.5 6.5v6",
    "field": "M2.5 13.5a11 11 0 0 1 11-11M6.5 13.5a7 7 0 0 1 7-7M10.5 13.5a3 3 0 0 1 3-3",
    "tune": "M2 5h6.200M11.800 5h2.200M2 11h2.200M7.800 11h6.200M8.200 5a1.800 1.800 0 1 0 3.600 0a1.800 1.800 0 1 0-3.600 0"
            "M4.200 11a1.800 1.800 0 1 0 3.600 0a1.800 1.800 0 1 0-3.600 0",
}


def _render(svg: str, size: QSize) -> QPixmap:
    """``svg`` as a picture of ``size`` at the pixel ratio of the screen (at least 2)."""
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtSvg import QSvgRenderer

    screen = QGuiApplication.primaryScreen() if QGuiApplication.instance() is not None else None
    ratio = max(2.0, float(screen.devicePixelRatio()) if screen is not None else 1.0)
    pm = QPixmap(round(size.width() * ratio), round(size.height() * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(0, 0, size.width(), size.height()))
    p.end()
    return pm


def icon_svg(name: str, color: str, width: float = 1.4) -> str:
    fill = color if name == "play" else "none"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><path d="{ICONS[name]}" fill="{fill}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/></svg>')


@functools.lru_cache(maxsize=256)
def icon_pixmap(name: str, color: str, size: int = 16, width: float = 1.4) -> QPixmap:
    return _render(icon_svg(name, color, width), QSize(size, size))


def icon(name: str, color: str | None = None, size: int = 16, width: float = 1.4, disabled: str | None = None) -> QIcon:
    """The line icon ``name`` in ``color`` (default: the text colour of the theme)."""
    t = theme.current()
    ic = QIcon(icon_pixmap(name, color or t.text, size, width))
    ic.addPixmap(icon_pixmap(name, disabled or t.muted, size, width), QIcon.Mode.Disabled)
    return ic


class _Segment(QPushButton):
    """One choice of a segmented control: wide enough for its bold text, so that nothing moves when it is chosen."""

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        bold = QFont(self.font())
        bold.setWeight(QFont.Weight.DemiBold)
        return QSize(max(s.width(), QFontMetrics(bold).horizontalAdvance(self.text()) + 26), s.height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


class DropButton(QPushButton):
    """A button that opens something: a small chevron at its right end."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setProperty("drop", True)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        t = theme.current()
        p.drawPixmap(self.width() - 24, (self.height() - 14) // 2,
                     icon_pixmap("down", t.text if self.isEnabled() else t.muted, 14))
        p.end()


def set_icon(button, name: str, role: str = "text", size: int = 16, width: float = 1.4) -> None:
    """The line icon ``name`` on ``button`` in the theme colour ``role``; :func:`refresh_icons` redraws it after a
    theme switch."""
    button._tf_icon = (name, role, size, width)
    gap = _GAP if button.text() else 0
    button.setIconSize(QSize(size + gap, size))
    button.setIcon(_spaced(icon(name, _role(role), size, width), size, gap))


_GAP = 4  # [px] more room between an icon and the text of its button than Qt gives


def _spaced(ic: QIcon, size: int, gap: int) -> QIcon:
    """``ic`` with ``gap`` free pixels at its right."""
    if not gap:
        return ic
    out = QIcon()
    for mode in (QIcon.Mode.Normal, QIcon.Mode.Disabled):
        src = ic.pixmap(QSize(size, size), 2.0, mode)
        pm = QPixmap(2 * (size + gap), 2 * size)
        pm.setDevicePixelRatio(2.0)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.drawPixmap(QRectF(0, 0, size, size), src, QRectF(src.rect()))
        p.end()
        out.addPixmap(pm, mode)
    return out


def _role(role: str) -> str:
    return role if role.startswith("#") else getattr(theme.current(), role)


def refresh_icons(root: QWidget) -> None:
    """The line icons under ``root`` in the colours of the current theme."""
    from PySide6.QtWidgets import QAbstractButton

    for b in root.findChildren(QAbstractButton):
        spec = getattr(b, "_tf_icon", None)
        if spec is not None:
            size = spec[2]
            b.setIcon(_spaced(icon(spec[0], _role(spec[1]), *spec[2:]), size, b.iconSize().width() - size))
    for bar in root.findChildren(QToolBar):  # (the tools of the plots)
        if hasattr(bar, "refresh_icons"):
            bar.refresh_icons()


# ---------------------------------------------------------------- pictograms (40 x 40)
_PALE = {"stator": "#DCE2EA", "winding": "#FFFFFF", "rotor": "#E9EDF2", "magnet": "#FFFFFF", "shaft": "#FFFFFF"}
_PALE_DARK = {"stator": "#3B4860", "winding": "#1B2333", "rotor": "#2D384C", "magnet": "#1B2333", "shaft": "#1B2333"}


def _at(r: float, a: float) -> str:
    return f"{20 + r * math.cos(a):.1f} {20 - r * math.sin(a):.1f}"


def _section(part: str, pale: dict, ground: str) -> str:
    """The cross-section of a machine with ``part`` in colour, the other parts pale."""
    col = lambda n, c: c if n == part else pale[n]
    slots = [math.pi * (q + 0.5) / 6 for q in range(12)]
    o = f'<circle cx="20" cy="20" r="19" fill="{col("stator", "#6C7F97")}"/>'
    o += ('<path d="' + "".join(f"M{_at(12.6, a)}L{_at(16.4, a)}" for a in slots)
          + f'" stroke="{col("winding", "#E08A2E")}" stroke-width="3.2"/>')
    if part == "wedge":
        o += ('<path d="' + "".join(f"M{_at(12.4, a)}L{_at(13.6, a)}" for a in slots)
              + '" stroke="#3E9B5B" stroke-width="3.2"/>')
    o += f'<circle cx="20" cy="20" r="12.2" fill="{ground if part != "gap" else "#1F78C8"}"/>'
    o += f'<circle cx="20" cy="20" r="{11.4 if part != "gap" else 10.6}" fill="{col("rotor", "#2F6FB2")}"/>'
    if part == "sleeve":
        o += '<circle cx="20" cy="20" r="10.8" fill="none" stroke="#7C5FC9" stroke-width="1.8"/>'
    if part == "rotor_winding":
        for q in range(4):
            a = math.pi / 4 + q * math.pi / 2
            for s in (-1, 1):
                o += (f'<path d="M{_at(6.2, a + s * 0.62)}L{_at(9.6, a + s * 0.42)}" stroke="#E08A2E" '
                      'stroke-width="2.6"/>')
    else:
        for q in range(4):
            a = math.pi / 4 + q * math.pi / 2
            c = col("magnet", ("#DC2626", "#16A34A")[q % 2])
            o += f'<path d="M{_at(9.6, a - 0.5)}L{_at(9.6, a + 0.5)}" stroke="{c}" stroke-width="3"/>'
    return o + f'<circle cx="20" cy="20" r="4.4" fill="{col("shaft", "#3E4C60")}"/>'


def _housing(part: str, pale: dict) -> str:
    """A machine in its housing: the housing or its cooling channels in colour."""
    ring = "#6C7F97" if part == "housing" else pale["stator"]
    o = f'<circle cx="20" cy="20" r="15.8" stroke="{ring}" stroke-width="6.4" fill="none"/>'
    if part == "housing":
        o += ('<path d="' + "".join(f"M{_at(16, math.pi * q / 8)}L{_at(19.9, math.pi * q / 8)}" for q in range(16))
              + f'" stroke="{ring}" stroke-width="2.6"/>')
    else:
        arcs = [math.pi * (q + 0.5) / 5 for q in range(10)]
        o += ('<path d="' + "".join(f"M{_at(15.8, a - .17)}A15.8 15.8 0 0 0 {_at(15.8, a + .17)}" for a in arcs)
              + '" stroke="#1F78C8" stroke-width="3.6" fill="none"/>')
    return (o + f'<circle cx="20" cy="20" r="9.6" stroke="{pale["stator"]}" stroke-width="3.4" fill="none"/>'
            f'<circle cx="20" cy="20" r="5.6" fill="{pale["rotor"]}"/>')


# sections that are no machine part: a line drawing (20 x 20) on a round ground
_AXES = '<path d="M3 2.5v14.5h14.5"/>'
_SIGNS = {
    "cool": '<path d="M10 2v16M3.1 6l13.8 8M3.1 14l13.8-8M7.8 3.2L10 5.4l2.2-2.2M7.8 16.8L10 14.6l2.2 2.2M2.9 8.8l3-.8'
            '-.8-3M17.1 11.2l-3 .8.8 3M2.9 11.2l3 .8-.8 3M17.1 8.8l-3-.8.8-3"/>',
    "limit": _AXES + '<path d="M3 6h5.5c3 0 4 5 8.5 6.5"/><path d="M6 9.5h2c2 0 3 3 5.500 4" stroke-opacity=".4"/>',
    "point": _AXES + '<path d="M3 9h8v8" stroke-opacity=".45" stroke-dasharray="1.5 2.2"/>'
             '<circle cx="11" cy="9" r="2.3" fill="currentColor"/>',
    "temp": '<path d="M8 11.5V4.5a2 2 0 0 1 4 0v7a3.6 3.6 0 1 1-4 0z"/><path d="M10 8v6"/>'
            '<circle cx="10" cy="14.4" r="1.2" fill="currentColor"/>',
    "cycle": _AXES + '<path d="M4 15l2.5-5 2 2.5 3-7 2 4 1.5-1.5 2 7"/>',
    "oil": '<path d="M10 2.5c3 4 5 6.500 5 9.500a5 5 0 0 1-10 0c0-3 2-5.500 5-9.500z"/><path d="M7.500 12.500a2.600 2.600 0 0 0 2.500 2.500"/>',
    "contact": '<path d="M3 4h6v12H3zM11 4h6v12h-6zM9 7h2M9 10h2M9 13h2"/>',
    "space": '<path d="M3 5h14M3 15h14M5 5v10M15 5v10M8 8.500c1.300-1.300 2.700 1.300 4 0M8 11.500c1.300-1.300 2.700 1.300 4 0"/>',
    "mech": '<path d="M10 12.500a2.500 2.500 0 1 0 0-5 2.500 2.500 0 0 0 0 5M10 5V2M10 18v-3M5 10H2M18 10h-3"/>',
    "gauge": '<path d="M3 14a7.500 7.500 0 1 1 14 0M10 12l3.500-4.500"/>',
    "mesh": '<path d="M3 16L10 4l7 12zM6.500 10h7L10 16z"/>',
    "size": '<path d="M3 10h14M6 7l-3 3 3 3M14 7l3 3-3 3M3 3.500v13M17 3.500v13"/>',
    "coil": '<path d="M5 4.500h10v11H5zM8 7.500h4v5H8z"/>',
    "disc": '<path d="M10 17.500a7.500 7.500 0 1 0 0-15 7.500 7.500 0 0 0 0 15M10 12.500a2.500 2.500 0 1 0 0-5 2.500 2.500 0 0 0 0 5"/>',
    "gear": '<path d="M10 12.500a2.500 2.500 0 1 0 0-5 2.500 2.500 0 0 0 0 5M10 2.500v2.500M10 15v2.500M2.500 10H5M15 10h2.500M4.700 4.700l1.800 1.800'
            'M13.500 13.500l1.800 1.800M4.700 15.300l1.800-1.800M13.500 6.500l1.800-1.800"/>',
}
_PARTS = ("stator", "winding", "rotor", "magnet", "shaft", "wedge", "gap", "sleeve", "rotor_winding")

# the graphics of the Geometry tabs (22 x 22)
_V = "M6.73 3.89L10.57 6.12M18.11 6.73L15.88 10.57M15.27 18.11L11.43 15.88M3.89 15.27L6.12 11.43"
_W = "M11.43 6.12L15.27 3.89M15.88 11.43L18.11 15.27M10.57 15.88L6.73 18.11M6.12 10.57L3.89 6.73"
_TAB = {
    "tab_stator": '<circle cx="11" cy="11" r="7.4" fill="none" stroke="#AFBAC8" stroke-width="5"/>'
                  '<circle cx="11" cy="11" r="10" fill="none" stroke="EDGE"/><path d="'
                  + "".join(f"M{11 + 5.9 * math.cos(a):.2f} {11 + 5.9 * math.sin(a):.2f}"
                            f"L{11 + 8.4 * math.cos(a):.2f} {11 + 8.4 * math.sin(a):.2f}"
                            for a in (math.pi * k / 6 for k in range(12)))
                  + '" stroke="#C96A00" stroke-width="1.9" fill="none"/>',
    "tab_rotor": f'<circle cx="11" cy="11" r="10" fill="#D3DAE3" stroke="EDGE"/><path d="{_V}" stroke="#D64545" '
                 f'stroke-width="1.9"/><path d="{_W}" stroke="#3E9B5B" stroke-width="1.9"/>'
                 '<circle cx="11" cy="11" r="2.6" fill="#fff" stroke="EDGE"/>',
    "tab_matrix": "".join(
        f'<rect x="{1.5 + 6.6 * (k % 3):.1f}" y="{1.5 + 6.6 * (k // 3):.1f}" width="5.8" height="5.8" rx="1" fill="{c}"/>'
        for k, c in enumerate(("#E3E8EF", "#C96A00", "#E3E8EF", "#3E9B5B", "#E3E8EF", "#C96A00", "#E3E8EF", "#3E9B5B",
                               "#1B4F9C"))),
    "tab_thermal": '<path d="M8.5 12.5V4a2.5 2.5 0 0 1 5 0v8.5a4.5 4.5 0 1 1-5 0z" fill="#fff" stroke="EDGE" '
                   'stroke-width="1.2"/><path d="M11 7v9" stroke="#D64545" stroke-width="2" stroke-linecap="round"/>'
                   '<circle cx="11" cy="16.3" r="2.5" fill="#D64545"/>',
}


def picto_svg(name: str, dark: bool = False) -> str:
    """The pictogram ``name``: a machine part (``_PARTS``), "housing" / "jacket", a sign (``_SIGNS``) or the graphic of
    a Geometry tab (``_TAB``)."""
    head = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="{}" fill="none">'
    pale, ground = (_PALE_DARK, "#1B2333") if dark else (_PALE, "#FFFFFF")
    if name in _PARTS:
        return head.format("0 0 40 40") + _section(name, pale, ground) + "</svg>"
    if name in ("housing", "jacket"):
        return head.format("0 0 40 40") + _housing(name, pale) + "</svg>"
    if name in _TAB:
        return head.format("0 0 22 22") + _TAB[name].replace("EDGE", "#93A1B5" if dark else "#4A5668") + "</svg>"
    ink, disc = ("#8FBDF0", "#23365A") if dark else ("#1B4F9C", "#DCE6F4")
    return (head.format("-7 -7 34 34") + f'<circle cx="10" cy="10" r="17" fill="{disc}"/><g stroke="{ink}" '
            f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
            + _SIGNS[name].replace("currentColor", ink) + "</g></svg>")


@functools.lru_cache(maxsize=128)
def _picto(name: str, size: int, dark: bool) -> QPixmap:
    return _render(picto_svg(name, dark), QSize(size, size))


def picto(name: str, size: int = 34) -> QPixmap:
    return _picto(name, size, theme.current().dark)


# ---------------------------------------------------------------- cards and sections
class Card(QGroupBox):
    """A group of inputs in a frame with a tinted head: pictogram, title and small buttons at its right
    (:meth:`add_action`). A layout set on it lies below the head."""

    HEAD, PICTO = 46, 34
    note = ""  # what the group is for: shown when hovering over its head

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip and self.note:
            if e.pos().y() <= self._top() + self.HEAD:
                QToolTip.showText(e.globalPos(), f"<p>{self.note}</p>", self)
            else:
                QToolTip.hideText()
            return True
        return super().event(e)

    def _top(self) -> int:
        return 0

    _empty = False

    def set_empty(self, on: bool) -> None:
        """Nothing in it: never shown."""
        self._empty = on
        if on:
            self.setVisible(False)

    def setVisible(self, on: bool) -> None:
        super().setVisible(on and not self._empty)

    def __init__(self, title: str = "", sign: str = "", parent: QWidget | None = None):
        super().__init__(title, parent)
        self.setObjectName("card")
        self.sign = sign
        self._head = QWidget(self)  # the buttons at the right of the head
        self._actions = QHBoxLayout(self._head)
        self._actions.setContentsMargins(0, 0, 0, 0)
        self._actions.setSpacing(6)
        self._head.hide()
        self._place()

    def _place(self) -> None:
        self.setContentsMargins(4, self.HEAD + 1, 4, 1)  # (no change: nothing is laid out again)

    def add_action(self, widget: QWidget) -> None:
        self._actions.addWidget(widget)
        self._head.show()
        self._layout_head()

    def _layout_head(self) -> None:
        size = self._head.sizeHint()
        self._head.setGeometry(self.width() - size.width() - 12, (self.HEAD - size.height()) // 2, size.width(),
                               size.height())

    # (QGroupBox sets its contents margins from the style on every resize, style or font change and title: the margins
    # below the head are put back)
    def resizeEvent(self, event) -> None:
        QWidget.resizeEvent(self, event)
        self._layout_head()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        self._place()

    def setTitle(self, title: str) -> None:
        super().setTitle(title)
        self._place()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._place()

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()
        return QSize(min(s.width(), 380), s.height())

    def _title_font(self) -> QFont:
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() * 14 / 13)
        f.setWeight(QFont.Weight.DemiBold)
        return f

    def paintEvent(self, _event) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 8, 8)
        p.fillPath(frame, QColor(t.surface))
        p.save()
        p.setClipPath(frame)
        p.fillRect(QRectF(0, 0, self.width(), self.HEAD), QColor(t.head))
        p.fillRect(QRectF(0, self.HEAD, self.width(), 1), QColor(t.line))
        p.restore()
        p.setPen(QPen(QColor(t.border), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(frame)
        x = 12
        if self.sign:
            p.drawPixmap(x, (self.HEAD - self.PICTO) // 2, picto(self.sign, self.PICTO))
            x += self.PICTO + 10
        p.setPen(QColor(t.text))
        p.setFont(self._title_font())
        right = self._head.width() + 18 if self._head.isVisible() else 12
        p.drawText(QRectF(x, 0, max(self.width() - x - right, 10), self.HEAD),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.title().replace("&&", "&"))
        p.end()


class Section(Card):
    """A group of inputs without a frame: a thin line above it (not on the first of a page) and its title."""

    HEAD, PICTO = 36, 20
    untitled = False

    def __init__(self, title: str = "", sign: str = "", parent: QWidget | None = None, first: bool = False):
        self.first = first
        super().__init__(title, sign, parent)
        self.setObjectName("section")

    def _top(self) -> int:
        return 0 if self.first else 12

    def _place(self) -> None:
        self.setContentsMargins(0, 0 if self.untitled else self._top() + self.HEAD - 6, 0, 0)

    def setTitleHidden(self) -> None:
        """Only the rows: neither line nor title (:meth:`title` still names the group)."""
        self.untitled = True
        self._place()
        self.update()

    def _layout_head(self) -> None:
        size = self._head.sizeHint()
        self._head.setGeometry(self.width() - size.width(), self._top() + (self.HEAD - 6 - size.height()) // 2,
                               size.width(), size.height())

    def paintEvent(self, _event) -> None:
        if self.untitled:
            return
        t = theme.current()
        p = QPainter(self)
        if not self.first:
            p.fillRect(QRectF(0, 4, self.width(), 1), QColor(t.line))
        p.setPen(QColor(t.text))
        p.setFont(self._title_font())
        p.drawText(QRectF(0, self._top(), self.width(), self.HEAD - 6),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.title().replace("&&", "&"))
        p.end()


def group(title: str, sign: str = "", note: str = "", section: bool = False, first: bool = False):
    """A card (or a section) with its layout: ``(box, layout)``; ``note``: what it is for, the tooltip of its head."""
    box = Section(title, sign, first=first) if section else Card(title, sign)
    box.note = note
    lay = QVBoxLayout(box)
    lay.setContentsMargins(*((0, 0, 0, 0) if section else (8, 7, 8, 8)))
    lay.setSpacing(2)
    return box, lay


class Disclosure(QToolButton):
    """A small "Details" switch with a chevron that shows and hides ``target``."""

    def __init__(self, text: str, target: QWidget | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setText(text)
        self.setObjectName("disclosure")
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggled.connect(self._flip)
        if target is not None:
            self.toggled.connect(target.setVisible)
        self._flip(False)

    def _flip(self, on: bool) -> None:
        set_icon(self, "down" if on else "chev", "muted", 14)


def hairline() -> QFrame:
    """A thin horizontal line in the colour of the theme."""
    line = QFrame()
    line.setObjectName("hairline")
    line.setFixedHeight(1)
    return line


def small_button(text: str, tip: str = "", slot=None) -> QPushButton:
    """A small button for the head of a card."""
    b = QPushButton(text)
    b.setObjectName("small")
    b.setToolTip(tip)
    if slot is not None:
        b.clicked.connect(slot)
    return b


# ---------------------------------------------------------------- input labels
# labels whose short form does not follow from the rule of split_label: label -> (name, symbol)
_CHOICES = {  # what a closed box shows of a long entry (its list shows the whole text)
    "1e-7 (Faster)": "1e-7", "1e-8 (Default)": "1e-8", "1e-9 (Accurate)": "1e-9",
    "Hidden (Background)": "Hidden",
    "Free Convection + Radiation": "Convection + Radiation",
    "Magnet with Triangular End Barriers": "Triangular End Barriers",
    "Bertotti, Coefficients over B": "Bertotti, over B", "Off – DC Copper Losses Only": "Off (DC only)",
    "Sector View": "Sector", "Full Machine (360°)": "Full machine",
}


def short_choice(text: str) -> str:
    """The short form of an entry of a choice for the closed box ("": the text itself)."""
    if text.startswith("Automatic (") and " on " in text:
        return text.split(" on ")[0] + ")"
    if text.startswith("Spiral ("):
        return "Spiral"
    m = re.match(r"(.+ · )B_r ([\d.]+ T)(?: ·.*)?$", text)  # a magnet grade
    if m:
        return m.group(1) + m.group(2)
    return _CHOICES.get(text, "")


_SHORT = {
    "Rotor (start) position": ("Rotor start position", ""),
    "Rotor skew: number of steps N_sk": ("Rotor skew steps", "N_sk"),
    "Lamination steel": ("Steel", ""),
    "Knee field H_k / H_cJ": ("Knee field", "H_k"),
    "Segments across the magnet width": ("Segments across width", ""),
    "Segments along the stack": ("Segments along stack", ""),
    "Maximum phase current Î_max": ("Phase current", "Î_max"),
    "Maximum current density Ĵ_Cu,max": ("Current density", "Ĵ_Cu,max"),
    "Maximum speed n_max": ("Speed", "n_max"),
    "Maximum field current I_f,max": ("Field current", "I_f,max"),
    "Minimum field current I_f,min": ("Field current", "I_f,min"),
    "Maximum current density J_f,Cu,max": ("Current density", "J_f,Cu,max"),
    "Current angle γ from the q-axis": ("Current angle", "γ"),
    "Stator winding temperature": ("Stator winding", ""),
    "Field winding temperature": ("Field winding", ""),
    "Magnet temperature": ("Magnets", ""),
    "Iron-loss evaluation": ("Evaluation", ""),
    "Iron losses: factor k_Fe": ("Factor", "k_Fe"),
    "Phase resistance R_s": ("Source", ""),
    "R_s per phase": ("Phase resistance", "R_s"),
    "End-winding length factor k_ew": ("End-winding factor", "k_ew"),
    "Phase resistance factor k_R": ("Resistance factor", "k_R"),
    "AC winding losses": ("Method", ""),
    "AC losses: factor k_AC,cal": ("Factor", "k_AC"),
    "Magnet losses: factor k_PM": ("Factor", "k_PM"),
    "Sleeve losses: factor k_SL": ("Factor", "k_SL"),
    "Wedge losses: factor k_WD": ("Factor", "k_WD"),
    "Mechanical losses": ("Model", ""),
    "Saturation: B–H factor k_H": ("B–H factor", "k_H"),
    "Housing surface to the ambient": ("Housing surface", ""),
    "Water jacket in the housing": ("Water jacket", ""),
    "Oil spray on the end windings": ("Oil spray on end windings", ""),
    "Turns / channels n": ("Turns", "n"),
    "Wall between lamination and channel": ("Wall to lamination", ""),
    "Housing material": ("Material", ""),
    "Emissivity of the housing surface": ("Emissivity", ""),
    "Housing beyond the stack per side": ("Housing overhang per side", ""),
    "Radial rings of an end cap": ("Rings per end cap", ""),
    "DE bearing bore d": ("Bore", "d"),
    "DE bearing outer diameter D": ("Outer diameter", "D"),
    "DE bearing width B": ("Width", "B"),
    "NDE bearing width B": ("NDE bearing width", "B"),
    "NDE bearing like the DE bearing": ("NDE bearing like DE bearing", ""),
    "Conductor enamel per side": ("Enamel per side", ""),
    "Parallel paths a": ("Parallel paths", "a"),
    "Frontal area A": ("Frontal area", "A"),
    "Custom operating point Î, γ": ("Custom operating point", ""),
    "Case: custom operating point Î, γ": ("Case: custom operating point Î, γ", ""),
    "Magnet overhang inside R_i": ("Magnet overhang inside R_i", ""),
    "Magnet overhang outside R_o": ("Magnet overhang outside R_o", ""),
    "Points along i_q": ("Points along i_q", ""),
    "and f_ref": ("Reference frequency", "f_ref"),
    "at B_ref": ("Reference flux density", "B_ref"),
    "I-core height at full length L_I h_I": ("I-core height at full length", "h_I"),
}
_GREEK = "αβγδεηθκλμνξπρσςτφψωΓΔΘΛΣΦΨΩ"
_SYMBOL = re.compile(rf"^(?:[A-Za-z{_GREEK}ÎĴÛ∂]'?r?|cos|[A-Za-z{_GREEK}ÎĴÛΔ∂]{{1,2}}(?:_[\w,.]+)|Δ[{_GREEK}A-Za-z])$")
_NOT_SYMBOL = frozenset(("A", "B", "I", "a", "to"))  # words, or a letter that names something ("field of A and B")
_SUB = re.compile(rf"([A-Za-z{_GREEK}ÎĴÛ]{{1,2}})_(\w+(?:[.,]\w+)*)")


@functools.lru_cache(maxsize=2048)
def split_label(label: str) -> tuple[str, str, str, str]:
    """An input label as (name, symbol, unit, note): "DE bearing bore d [mm] (0 = shaft diameter)" → ("DE bearing
    bore", "d", "mm", "0 = shaft diameter"). What stands in brackets is the unit, in parentheses a note (shown as
    tooltip), a formula symbol at the end the symbol."""
    text = label.strip().rstrip(":")
    unit = ""
    m = re.search(r"\s*\[([^\]]*)\]", text)
    if m:
        unit = m.group(1).strip()
        text = text[:m.start()] + text[m.end():]
    if unit in ("-", "–"):
        unit = ""
    unit = {"deg": "°"}.get(unit, unit)
    notes = re.findall(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", text)
    text = re.sub(r"\s*\([^()]*(?:\([^()]*\)[^()]*)*\)", "", text).strip()
    text = re.sub(r"\s{2,}", " ", text)
    note = "; ".join(notes)
    if text in _SHORT:
        return (*_SHORT[text], unit, note)
    words = text.split(" ")
    symbol = ""
    if len(words) > 1 and "=" not in text and _SYMBOL.match(words[-1]) and words[-1] not in _NOT_SYMBOL:
        symbol = words[-1]
        text = " ".join(words[:-1])
    return text, symbol, unit, note


def is_auto(note: str) -> bool:
    """Whether the note of a label says that 0 means "automatic" ("0 = shaft diameter", "0: chamfer over h_p")."""
    return bool(re.match(r"0\s*[=:]", note)) and not re.match(r"0\s*[=:]\s*(off|none|no)\b", note)


def subscripts(text: str) -> str:
    """``text`` as rich text with "N_slot" as N with a subscript."""
    return _SUB.sub(r"\1<sub>\2</sub>", escape(text, quote=False))


def short_text(label: str) -> str:
    """The name of an input with its symbol as plain text (check boxes)."""
    name, symbol, _unit, _note = split_label(label)
    return f"{name} {symbol}".strip()


def label_html(name: str, symbol: str) -> str:
    """The name of an input with its muted formula symbol behind it."""
    out = subscripts(name)
    if symbol:  # (Qt draws an index at 2/3 of its font size: a larger font for a readable index)
        index = subscripts(symbol).replace("<sub>", "<sub style='font-size:15px'>")
        out += f"&nbsp; <span style='color:{theme.current().muted}; font-weight:400'>{index}</span>"
    return out


class CurrentStack(QStackedWidget):
    """A stack as high as the page shown (Qt: as the highest of all pages)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def sizeHint(self) -> QSize:
        w = self.currentWidget()
        return w.sizeHint() if w is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        w = self.currentWidget()
        return w.minimumSizeHint().expandedTo(w.minimumSize()) if w is not None else super().minimumSizeHint()

    def hasHeightForWidth(self) -> bool:
        return False


class CurrentTabs(QTabWidget):
    """Tabs as high as the page shown."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def _with_bar(self, size: QSize) -> QSize:
        return QSize(max(size.width(), 200), size.height() + self.tabBar().sizeHint().height() + 1)

    def sizeHint(self) -> QSize:
        w = self.currentWidget()
        return self._with_bar(w.sizeHint()) if w is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        w = self.currentWidget()
        if w is None:
            return super().minimumSizeHint()
        return self._with_bar(w.minimumSizeHint().expandedTo(w.minimumSize()))

    def hasHeightForWidth(self) -> bool:
        return False


class FitArea(QScrollArea):
    """A scroll area as high as its contents: the page around it scrolls, not a second bar inside it."""

    def __init__(self, widget: QWidget):
        super().__init__()
        self.setWidget(widget)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def _height(self) -> int:
        w = self.widget()
        return max(w.sizeHint().height(), w.minimumSizeHint().height()) if w is not None else 0

    def sizeHint(self) -> QSize:
        return QSize(max(self.widget().sizeHint().width(), 200), self._height())

    def minimumSizeHint(self) -> QSize:
        return QSize(200, self._height())

    def eventFilter(self, obj, event) -> bool:
        if obj is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(obj, event)

    def wheelEvent(self, event) -> None:
        event.ignore()  # (the page scrolls)


class RowLabel(QLabel):
    """The label of an input row: its name and muted formula symbol (:func:`split_label`); the note as tooltip. Follows
    the theme; bold while its input is edited (:meth:`set_active`)."""

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._shown = None
        self._active = False
        self.set_label(label)

    def set_label(self, label: str) -> None:
        self.label = label
        self.name, self.symbol, self.unit, self.note = split_label(label)
        self.setToolTip(self.note[:1].upper() + self.note[1:] if self.note else "")
        self._refresh()

    def set_name(self, name: str) -> None:
        """Another name; symbol, unit and note stay."""
        self.name = name
        self._refresh()

    def set_active(self, on: bool) -> None:
        if on != self._active:
            self._active = on
            self._refresh()

    def _refresh(self) -> None:
        html = label_html(self.name, self.symbol)
        if self._active:
            html = html.replace(subscripts(self.name), f"<span style='font-weight:600'>{subscripts(self.name)}</span>", 1)
        if html != self._shown:
            self._shown = html
            self.setText(html)

    def sizeHint(self) -> QSize:
        """One line if there is room for it (a wrapping label asks for less)."""
        hint = super().sizeHint()
        fm = QFontMetricsF(self.font())
        width = fm.horizontalAdvance(self.name) * (1.06 if self._active else 1.02) + 4
        if self.symbol:
            width += fm.horizontalAdvance(self.symbol.replace("_", "")) + 14
        return QSize(math.ceil(width), max(self.minimumHeight(), min(hint.height(), 33)))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.StyleChange:
            self._refresh()


class KeyFigures(QWidget):
    """A row of key figures: a small muted name above its value (:meth:`set_items`); wraps in a narrow window."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        from .widgets import FlowLayout

        self._row = FlowLayout(self, spacing=26)
        self._labels: list[QLabel] = []

    def set_items(self, items: list[tuple]) -> None:
        """``(name, value[, tooltip])``; names and values may have indices ("k_w1")."""
        while len(self._labels) < len(items):
            lab = QLabel()
            lab.setTextFormat(Qt.TextFormat.RichText)
            self._labels.append(lab)
            self._row.addWidget(lab)
        muted = theme.current().muted
        for i, lab in enumerate(self._labels):
            lab.setVisible(i < len(items))
            if i < len(items):
                name, value, *tip = items[i]
                lab.setText(f"<span style='color:{muted}; font-size:12px'>{subscripts(name)}</span><br>"
                            f"<span style='font-size:16px; font-weight:600'>{value}</span>")
                lab.setToolTip(f"<p>{tip[0]}</p>" if tip and tip[0] else "")

    def text(self) -> str:
        """The figures as plain text."""
        return " · ".join(re.sub(r"<br>", " = ", re.sub(r"</?s[^>]*>", "", lab.text())) for lab in self._labels
                          if lab.isVisibleTo(self))


class Segments(QWidget):
    """A choice of few as a segmented control; the first one is on. ``buttons[key]``: checkable push buttons."""

    def __init__(self, items, parent: QWidget | None = None, stretch: bool = False):
        super().__init__(parent)
        from PySide6.QtWidgets import QButtonGroup

        self.setObjectName("segments")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(1, 1, 1, 1)
        row.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for key, text, *tip in items:
            b = _Segment(text)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setToolTip(tip[0] if tip else "")
            b.setChecked(not self.buttons)
            self.group.addButton(b, len(self.buttons))
            self.buttons[key] = b
            row.addWidget(b, 1 if stretch else 0)


def swatch_html(color: str, size: int = 11) -> str:
    """A small rounded colour field with a thin outline, for a rich text."""
    import base64

    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}' viewBox='0 0 11 11'><rect x='.5' "
           f"y='.5' width='10' height='10' rx='2' fill='{color}' stroke='#8893A5' stroke-width='.8'/></svg>")
    return f"<img src='data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}' width='{size}' height='{size}'>"


class HeadValue(QLabel):
    """A text whose key figure ("R_s ≈ 172.9 mΩ") stands in the head of its section (``value``), the whole text as its
    tooltip; only an error (a coloured text) is shown itself."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.value = QLabel()
        self.value.setObjectName("hint")
        self.hide()

    def setText(self, text: str) -> None:
        super().setText(text)
        found = re.search(r"R<sub>s</sub> *([≈=]) *<b>([^<]*)</b>", text)
        self.value.setText(f"R<sub>s</sub> {found[1]} {found[2]}" if found else "")
        self.value.setToolTip(f"<p>{text}</p>" if text else "")
        self.setVisible("color:" in text or bool(text and not found))
