"""The parts of the results views shared by the radial-flux and the 3D machine classes: the tabs with the tile of their
analysis, the list of the graphs, the table, the head of a plot, the Export menu and the status line."""

from __future__ import annotations

import html
import re

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMenu,
    QPushButton,
    QScrollArea,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import look, theme
from .analysis_style import STYLE, analysis_of, paint_badge
from .plot_toolbar import PlotToolbar, adopt_title, plain_text, refit_bottom_legends
from .widgets import ElidedLabel, FlowLayout


def mix(color: str, share: float, to: str) -> QColor:
    """``color`` with ``share`` of the colour ``to`` in it."""
    a, b = QColor(color), QColor(to)
    m = lambda x, y: round(x * (1 - share) + y * share)
    return QColor(m(a.red(), b.red()), m(a.green(), b.green()), m(a.blue(), b.blue()))


def _tint(color: str, share: float) -> QColor:
    """A light tint of an analysis colour behind something chosen."""
    t = theme.current()
    return mix(color, share - (0.06 if t.dark else 0.0), t.surface)


def _ink(color: str) -> QColor:
    """An analysis colour as text on its own tint."""
    return mix(color, 0.45, "#FFFFFF") if theme.current().dark else mix(color, 0.25, "#000000")


# ---------------------------------------------------------------- text with indices ("ψ_d" with a low d)
_INDEX = re.compile(r"(?<=[A-Za-zα-ωΑ-ΩÎÛĴ])_(\{[^}]*\}|[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*)")


def _pieces(text: str) -> list[tuple[str, bool]]:
    """``text`` as (piece, index) pairs."""
    out, pos = [], 0
    for m in _INDEX.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], False))
        out.append((m.group(1).strip("{}"), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def _small(font: QFont) -> QFont:
    f = QFont(font)
    if font.pixelSize() > 0:
        f.setPixelSize(max(8, round(font.pixelSize() * 0.75)))
    else:
        f.setPointSizeF(font.pointSizeF() * 0.75)
    return f


def text_width(text: str, font: QFont) -> int:
    big, small = QFontMetrics(font), QFontMetrics(_small(font))
    return sum((small if low else big).horizontalAdvance(s) for s, low in _pieces(text))


def draw_text(p: QPainter, rect: QRect, text: str, font: QFont, color: QColor) -> int:
    """``text`` with its indices, centred vertically in ``rect`` and shortened to its width; the x where it ends."""
    small = _small(font)
    fm = QFontMetrics(font)
    if text_width(text, font) > rect.width():
        while text and text_width(text + "…", font) > rect.width():
            text = text[:-1]
        text = text.rstrip(" _") + "…"
    x, base = rect.left(), rect.top() + (rect.height() + fm.ascent() - fm.descent()) // 2
    p.setPen(color)
    for s, low in _pieces(text):
        p.setFont(small if low else font)
        p.drawText(x, base + (3 if low else 0), s)
        x += QFontMetrics(small if low else font).horizontalAdvance(s)
    return x


# ---------------------------------------------------------------- the tabs
_TAB_TEXT = {"Simulation Model": "Simulation"}


class ResultTabBar(QTabBar):
    """The tabs of the results: the tile of the analysis over its name; the tab in front on a tint of its colour, with a
    line in that colour below. The tabs move closer together where the room gets tight."""

    HEIGHT = 62

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("resultTabs")
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setMouseTracking(True)
        self._pad = 7.5
        self._hover = -1
        self._by_key = False  # focus by keyboard: its frame is shown

    def _font(self, bold: bool = False) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(12)
        if bold:
            f.setWeight(QFont.Weight.DemiBold)
        return f

    def _text(self, i: int) -> str:
        return _TAB_TEXT.get(self.tabText(i), self.tabText(i))

    def _width(self, i: int) -> int:
        return max(QFontMetrics(self._font(True)).horizontalAdvance(self._text(i)), 24)

    def fit(self, room: int) -> None:
        """Between 3 and 7.5 px at each side of a tab, as the ``room`` allows."""
        shown = [i for i in range(self.count()) if self.isTabVisible(i)]
        if not shown:
            return
        pad = min(max((room - sum(self._width(i) for i in shown)) / (2 * len(shown)) - 0.5, 3.0), 7.5)
        if abs(pad - self._pad) > 0.2:
            self._pad = pad
            self.setElideMode(Qt.TextElideMode.ElideNone)  # (lays the tabs out again)

    def tabSizeHint(self, i: int) -> QSize:
        return QSize(round(self._width(i) + 2 * self._pad), self.HEIGHT)

    def minimumTabSizeHint(self, i: int) -> QSize:
        return self.tabSizeHint(i)

    def mouseMoveEvent(self, event) -> None:
        i = self.tabAt(event.position().toPoint())
        if i != self._hover:
            self._hover = i
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event) -> None:
        self._by_key = event.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        super().focusInEvent(event)

    def paintEvent(self, _event) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i in range(self.count()):
            if not self.isTabVisible(i):
                continue
            r = self.tabRect(i)
            key = self.tabData(i)
            on = i == self.currentIndex()
            color = STYLE[key][1] if key in STYLE else None
            if on and color:
                p.fillRect(r, _tint(color, 0.92))
            y = r.top() + 10
            tile = QRectF(r.center().x() - 11.5, y, 24, 24)
            if color:
                paint_badge(p, key, tile)
            else:  # the table and the fields: of no single analysis
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#2A364A" if t.dark else "#EDF0F5"))
                p.drawRoundedRect(tile, 6, 6)
                p.drawPixmap(round(tile.x()) + 4, y + 4, look.icon_pixmap("field" if key == "fields" else "table", t.muted, 16))
            p.setFont(self._font(on))
            p.setPen(QColor(t.text if on or i == self._hover else t.muted))
            p.drawText(QRect(r.left(), y + 28, r.width(), 20), Qt.AlignmentFlag.AlignCenter, self._text(i))
            if on:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color or t.highlight))
                p.drawRoundedRect(QRectF(r.left(), r.bottom() - 2, r.width(), 5), 2, 2)
                if self.hasFocus() and self._by_key:
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(t.accent), 1))
                    p.drawRoundedRect(QRectF(r).adjusted(1.5, 1.5, -1.5, -4.5), 4, 4)
        p.end()


class ResultTabs(QTabWidget):
    """The results views in tabs (:class:`ResultTabBar`); ``add(page, title, key)``: ``key`` the analysis, "table" or
    "fields"."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setTabBar(ResultTabBar(self))
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideNone)

    def add(self, page: QWidget, title: str, key: str) -> int:
        i = self.addTab(page, title)
        self.tabBar().setTabData(i, key)
        return i

    def setTabVisible(self, index: int, visible: bool) -> None:
        super().setTabVisible(index, visible)
        self.tabBar().fit(self.width() - 2)

    def resizeEvent(self, event) -> None:
        self.tabBar().fit(self.width() - 2)
        super().resizeEvent(event)


def tab_card(tabs: QWidget) -> QFrame:
    """The card round the tabs."""
    card = QFrame()
    card.setObjectName("plotCard")
    card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    v = QVBoxLayout(card)
    v.setContentsMargins(1, 1, 1, 8)
    v.addWidget(tabs)
    return card


# ---------------------------------------------------------------- the list of the graphs
_GRAPHS = {
    "single position: air-gap flux density": "Air-Gap Flux Density",
    "single position: torque of the three phases": "Torque of the Phases",
    "rotation: air-gap flux density (first position)": "Air-Gap Flux Density",
    "rotation: current and flux linkage of phase a": "Current and Flux Linkage",
    "rotation: energy loop ψ(i) of phase a": "Energy Loop ψ(i)",
    "open circuit: phase voltage": "No-Load Phase Voltage",
    "open circuit: line voltage": "No-Load Line Voltage",
    "open circuit: field winding voltage": "No-Load Field Voltage",
    "rotation: field winding voltage": "Field Winding Voltage",
    "losses: total breakdown (copper, iron, rotor)": "Loss Breakdown",
    "magnet losses: harmonics and magnets": "Magnet Losses",
    "wedge losses: harmonics and wedges": "Wedge Losses",
    "field current: no-load flux and mtpa torque vs. i_f": "Flux and Torque over i_f",
    "flux map: ψ_d(i_d, i_q) – 3d": "ψ_d – 3D",
    "flux map: ψ_q(i_d, i_q) – 3d": "ψ_q – 3D",
    "flux map: torque(i_d, i_q) – 3d": "Torque – 3D",
    "flux map: operating plane (torque contours, mtpa)": "Operating Plane",
    "mtpa: torque and angle vs. current": "MTPA",
    "demagnetisation: demagnetised share vs. current": "Share over Current",
    "demagnetisation: h along the magnetisation (worst position)": "H along Magnetisation",
    "demagnetisation: critical current vs. magnet temperature": "Critical Current",
    "critical current: over the magnet temperature": "Critical Current",
    "demagnetisation: short circuit over the efficiency map": "Short Circuit, Map",
    "demagnetisation: short-circuit peak current over the efficiency map": "Peak Current, Map",
    "demagnetisation: d-q map": "d-q Map",
    "ac winding losses: over the speed": "AC Losses over Speed",
    "ac winding losses: per conductor position": "AC Losses per Conductor",
    "mechanics: centrifugal stress vs. speed": "Stress over Speed",
    "mechanics: stress vs. speed": "Stress over Speed",
    "mechanics: stresses over the radius": "Stresses over Radius",
    "thermal: temperatures at the operating point": "Temperatures",
    "thermal: heat flows inside the cross-section": "Flows in Cross-Section",
    "thermal: s1 continuous torque": "Continuous Torque (S1)",
    "thermal: temperatures along the load profile": "Along the Load Profile",
    "load profile: loss energy by component": "Energy by Component",
    "load profile: loss energy over speed and torque": "Energy over n and T",
    "simulation model: torque from the flux maps vs. femm": "Torque",
    "simulation model: inversion round trip ψ(i(ψ)) − ψ": "Inversion Round Trip",
    "simulation model: flux grid over the maps": "Flux Grid",
    "simulation model: inverse flux maps i(ψ)": "Inverse Flux Maps",
    "simulation model: inverse flux maps i(ψ) – 3d": "Inverse Flux Maps – 3D",
}


def short_graph(name: str) -> str:
    """The name of a graph as the list shows it: without its analysis (the tab, the tile) and its remarks."""
    low = name.lower()
    if low in _GRAPHS:
        return _GRAPHS[low]
    if low.startswith("current angle sweep"):
        return "Current Angle Sweep"
    if low.startswith("simulation model: flux linkages"):
        return "Flux Linkages"
    if low.startswith("simulation model: differential inductances"):
        return "Differential Inductances"
    if low.startswith("simulation model: field-winding inductances"):
        return "Field-Winding Inductances"
    rest = name.split(": ", 1)[-1]
    return re.sub(r"\s*\([^()]*\)$", "", rest) or name


class _GraphDelegate(QStyledItemDelegate):
    def __init__(self, view: GraphList):
        super().__init__(view)
        self.view = view

    def sizeHint(self, _option, _index) -> QSize:
        return QSize(100, 34)

    def paint(self, p: QPainter, option, index) -> None:
        t = theme.current()
        on = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        name = str(index.data())
        r = option.rect
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = self.view.accent
        if on or hover:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_tint(color, 0.88) if on else QColor("#243049" if t.dark else "#F3F5F8"))
            p.drawRoundedRect(QRectF(r), 6, 6)
        x = r.left() + (8 if self.view.tiles else 12)
        key = analysis_of(name)
        if self.view.tiles and key in STYLE:
            paint_badge(p, key, QRectF(x, r.top() + 7, 20, 20))
            x += 29
        f = QFont(self.view.font())
        if on:
            f.setWeight(QFont.Weight.DemiBold)
        draw_text(p, QRect(x, r.top(), r.right() - x - 5, r.height()), short_graph(name), f,
                  _ink(color) if on else QColor(t.text))
        p.restore()

    def helpEvent(self, event, view, option, index) -> bool:
        from PySide6.QtWidgets import QToolTip

        if event.type() == QEvent.Type.ToolTip and index.isValid():
            QToolTip.showText(event.globalPos(), str(index.data()), view)
            return True
        return super().helpEvent(event, view, option, index)


class GraphList(QListWidget):
    """The graphs of a tab, each by its short name (the item keeps the whole one: its tooltip) – with the tile of its
    analysis where the graphs of a tab come from several."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("graphList")
        self.accent = STYLE["rotation"][1]
        self.tiles = False
        self.setMouseTracking(True)
        self.setItemDelegate(_GraphDelegate(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setFixedWidth(212)

    def set_tab(self, key: str) -> None:
        """The list belongs to the tab of the analysis ``key`` ("single_op": several analyses)."""
        self.accent = STYLE.get(key, STYLE["rotation"])[1]
        names = [self.item(i).text() for i in range(self.count())]
        self.tiles = key == "single_op"
        f = QFont(self.font())
        f.setWeight(QFont.Weight.DemiBold)
        need = max((text_width(short_graph(n), f) for n in names), default=0) + (67 if self.tiles else 41)
        self.setFixedWidth(min(max(need, 212 if self.tiles else 196), 250))
        self.viewport().update()


# ---------------------------------------------------------------- the table
_KEEP = frozenset(("Maxwell", "Mises", "Bertotti", "Curie", "Carter", "Simulink", "Tooth", "Dowell", "Clarke", "Park"))


def sentence(text: str) -> str:
    """A Title Case name in sentence case: "Stator Lamination" → "Stator lamination" (symbols, abbreviations and names
    stay)."""
    lower = lambda m: m.group() if m.group() in _KEEP or m.group() == "Tooth" else m.group().lower()
    return re.sub(r"(?<=[ (\-–/])(?<!\d )[A-Z][a-z]{2,}(?![\w.]*_)", lower, text)


class _TableDelegate(QStyledItemDelegate):
    """The rows of a results table: the name with its symbol, a hairline below every row, a heading on a stronger one."""

    PAD = 8

    def paint(self, p: QPainter, option, index) -> None:
        t = theme.current()
        r = option.rect
        table = self.parent()
        head = index.siblingAtColumn(0).data(Qt.ItemDataRole.UserRole) == "head"
        text = str(index.data() or "")
        p.save()
        if option.state & QStyle.StateFlag.State_Selected:
            p.fillRect(r, QColor(t.tint))
        f = QFont(option.font)
        f.setWeight(QFont.Weight.DemiBold if head or (index.data(Qt.ItemDataRole.FontRole) or QFont()).bold()
                    else QFont.Weight.Normal)
        if index.column() == 0:
            x = r.left()
            icon = index.data(Qt.ItemDataRole.DecorationRole)
            if icon is not None:
                icon.paint(p, QRect(x, r.top() + (r.height() - 18) // 2, 18, 18))
                x += 26
            room = QRect(x, r.top() + (6 if head else 0), r.right() - x - self.PAD, r.height() - (6 if head else 0))
            name, rest = text, ""
            if not head:
                m = re.match(r"^(.*?)(\s*\(.*\)|,? – .*)$", text)
                if m and m.group(1).strip():
                    name, rest = m.groups()
            brush = index.data(Qt.ItemDataRole.ForegroundRole)
            end = draw_text(p, room, name if head else sentence(name), f,
                            brush.color() if head and brush is not None else QColor(t.text))
            if rest and end < room.right() - 20:
                draw_text(p, QRect(end, room.top(), room.right() - end, room.height()), rest, f, QColor(t.muted))
        else:
            align = index.data(Qt.ItemDataRole.TextAlignmentRole)
            wide = table.columnSpan(index.row(), index.column()) > 1
            p.setFont(f)
            p.setPen(QColor(t.muted if index.column() == 2 else t.text))
            box = r.adjusted(self.PAD if wide else 5, 0, -5, 0)
            flags = int(align if align is not None else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            p.drawText(box, flags | int(Qt.TextFlag.TextWordWrap), text)
        p.setPen(QColor(t.border if head else t.line))
        p.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        head = index.siblingAtColumn(0).data(Qt.ItemDataRole.UserRole) == "head"
        h = 36 if head else 31
        table = self.parent()
        if index.column() == 1 and table.columnSpan(index.row(), 1) > 1:  # a long text over value and unit: wrapped
            w = table.columnWidth(1) + table.columnWidth(2) - 2 * self.PAD
            box = QFontMetrics(option.font).boundingRect(QRect(0, 0, max(w, 60), 4000), int(Qt.TextFlag.TextWordWrap),
                                                         str(index.data() or ""))
            h = max(h, box.height() + 12)
        w = QFontMetrics(option.font).horizontalAdvance(str(index.data() or "")) + 12
        return QSize(w, h)

    def helpEvent(self, event, view, option, index) -> bool:
        from PySide6.QtWidgets import QToolTip

        if event.type() == QEvent.Type.ToolTip and index.isValid() and index.column() == 0:
            text = str(index.data() or "")
            cut = text_width(text, option.font) > option.rect.width() - self.PAD
            QToolTip.showText(event.globalPos(), text if cut else "", view)
            return True
        return super().helpEvent(event, view, option, index)


class ResultTable(QTableWidget):
    """Quantity, value and unit with hairlines between the rows (never wider than the panel: long texts wrap)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(0, 3, parent)
        self.setObjectName("resultTable")
        self.setHorizontalHeaderLabels(["Quantity", "Value", "Unit"])
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setMinimumSectionSize(24)
        self.setShowGrid(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWordWrap(True)
        self.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setItemDelegate(_TableDelegate(self))
        h = self.horizontalHeader()
        h.setHighlightSections(False)
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)  # width of the values: set when filled
        h.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        h.sectionResized.connect(lambda *_: self.resizeRowsToContents())  # re-wrap at the new width
        left, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        for i, side in enumerate((left, right, left)):
            self.horizontalHeaderItem(i).setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
        self.setColumnWidth(2, 104)

    def fill(self, notes_label: QLabel, rows: list, every: bool, heading: str, note_names, bold_names) -> None:
        """``rows`` (section, name, value, unit); ``every``: every section under its heading. Names that begin with
        ``heading`` are sub-headings, ``note_names`` go into ``notes_label`` below the table, names that begin with one
        of ``bold_names`` are the key results."""
        from .analysis_style import badge_icon

        self.setUpdatesEnabled(False)
        try:
            self.setRowCount(0)
            self.clearSpans()
            bold = QFont()
            bold.setBold(True)
            section = None
            notes: list[tuple[str, str, str]] = []
            fm = self.fontMetrics()
            value_width, unit_width = fm.horizontalAdvance("Value") + 24, 104

            def head(text: str, key: str | None) -> None:
                r = self.rowCount()
                self.insertRow(r)
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, "head")
                if key is not None:  # same tile and colour as the analysis in the Analyses tab
                    item.setIcon(badge_icon(key, 18))
                    item.setForeground(_ink(STYLE[key][1]))
                item.setFont(bold)
                self.setItem(r, 0, item)
                self.setSpan(r, 0, 1, 3)

            for sec, name, value, unit in rows:
                if every and sec != section:
                    section = sec
                    head(sec, analysis_of(sec))
                if name in note_names:
                    notes.append((sec, name, value))
                    continue
                if name.startswith(heading):
                    head(name[len(heading):], None)
                    continue
                r = self.rowCount()
                self.insertRow(r)
                self.setItem(r, 0, QTableWidgetItem(("   " if name.startswith("  ") else "") + name.strip()))
                val = QTableWidgetItem(value)
                if not unit and len(value) > 40:  # a long text: over value and unit, wrapped
                    val.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                    self.setItem(r, 1, val)
                    self.setSpan(r, 1, 1, 2)
                else:
                    val.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    if name.startswith(bold_names) and "ripple" not in name.lower():
                        val.setFont(bold)
                        self.item(r, 0).setFont(bold)
                    self.setItem(r, 1, val)
                    self.setItem(r, 2, QTableWidgetItem(unit))
                    value_width = max(value_width, fm.horizontalAdvance(value) + 24)
                    unit_width = max(unit_width, fm.horizontalAdvance(unit) + 16)
            # the values as wide as the widest number, at most 40 % of the table: the quantity column takes the rest
            self.setColumnWidth(2, min(unit_width, 200))
            self.setColumnWidth(1, min(value_width, max(120, int(0.4 * self.viewport().width()))))
            self.resizeRowsToContents()
            if notes:
                items = "".join(f"<li><b>{html.escape(name)}{' – ' + html.escape(sec) if every else ''}:</b> "
                                f"{html.escape(text)}</li>" for sec, name, text in notes)
                notes_label.setText(f"<ul style='margin:0; -qt-list-indent:1;'>{items}</ul>")
            notes_label.setVisible(bool(notes))
        finally:
            self.setUpdatesEnabled(True)


class _NotesBox(QScrollArea):
    """The notes below a table in a box of their own height, at most 30 % of the page (then scrolled): many notes
    left no room for the table."""

    def __init__(self, label: QLabel):
        super().__init__()
        self.setObjectName("notesBox")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setWidget(label)
        self.setVisible(False)

    def fit(self) -> None:
        label, page = self.widget(), self.parentWidget()
        if page is None or not self.isVisibleTo(page):
            return
        need = label.heightForWidth(max(self.width(), 100))
        most = max(60, int(0.3 * page.height()))
        height = min(need, most)
        if need > most:  # (the bar takes some of the width)
            height = most
        if self.height() != height or self.maximumHeight() != height:
            self.setFixedHeight(height)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit()


class _TablePage(QWidget):
    notes = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.notes is not None:
            self.notes.fit()


class _NotesLabel(QLabel):
    """Shows and hides the box it is in."""

    box = None

    def setVisible(self, on: bool) -> None:
        super().setVisible(on)
        if self.box is not None:
            self.box.setVisible(on)
            self.box.fit()


def notes_label() -> QLabel:
    """The box of the notes and warnings below a results table."""
    label = _NotesLabel()
    label.setObjectName("tableNotes")
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setVisible(False)
    return label


def table_page(combo: QWidget, table: QWidget, notes: QWidget, above=()) -> QWidget:
    """The Data Table: the choice of the section over the table, its notes below."""
    w = _TablePage()
    v = QVBoxLayout(w)
    v.setContentsMargins(20, 12, 20, 8)
    v.setSpacing(6)
    for a in above:
        v.addWidget(a)
    row = QHBoxLayout()
    combo.setFixedWidth(260)
    row.addWidget(combo)
    row.addStretch(1)
    v.addLayout(row)
    v.addWidget(table, 1)
    w.notes = notes.box = _NotesBox(notes)
    v.addWidget(w.notes)
    return w


# ---------------------------------------------------------------- a plot with its head
class PlotArea(QWidget):
    """A plot of the results: its tools at the left of the head, choices and buttons (:meth:`add_right`) at the right –
    they wrap where the room is tight –, rows of options (``options``) below, then the canvas. What the figure shows
    says the list or the choice beside it: its title is the tooltip of the head (a saved figure has it)."""

    def __init__(self, canvas, parent: QWidget | None = None, margins=(14, 8, 12, 4)):
        super().__init__(parent)
        self.canvas = canvas
        v = QVBoxLayout(self)
        v.setContentsMargins(*margins)
        v.setSpacing(4)
        self.head = QWidget()
        self._flow = FlowLayout(self.head, spacing=8)
        self.toolbar = PlotToolbar(canvas, self.head)
        self._flow.addWidget(self.toolbar)
        self._flow.addStretch(1)
        v.addWidget(self.head)
        self.options = QVBoxLayout()
        self.options.setSpacing(4)
        v.addLayout(self.options)
        v.addWidget(canvas, 1)
        canvas.before_draw = self._sync_title

    def add_right(self, *widgets) -> None:
        for w in widgets:
            self._flow.addWidget(w)

    def _sync_title(self) -> None:
        refit_bottom_legends(self.canvas.figure)
        self.head.setToolTip(plain_text(adopt_title(self.canvas.figure)))


# ---------------------------------------------------------------- the row over the tabs
class _MenuButton(look.DropButton):
    """A button with a menu, without the arrow of the style (it has its own chevron)."""


def export_menu(entries) -> QPushButton:
    """The Export menu over the hidden buttons ``entries`` ((button, text) pairs): an entry does what its button does and
    is available while its button is."""
    b = _MenuButton("Export")
    b.setToolTip("Save the table, the data, the figures")
    menu = QMenu(b)
    actions = []
    for button, text in entries:
        button.setVisible(False)
        a = menu.addAction(text)
        a.setToolTip(button.toolTip())
        a.triggered.connect(lambda _c=False, x=button: x.click())
        actions.append((a, button))
    menu.setToolTipsVisible(True)
    menu.aboutToShow.connect(lambda: [a.setEnabled(x.isEnabled()) for a, x in actions])
    b.clicked.connect(lambda: menu.exec(b.mapToGlobal(b.rect().bottomRight()) - _corner(menu)))
    b.menu_actions = actions
    b.export_menu = menu
    return b


def _corner(menu: QMenu):
    from PySide6.QtCore import QPoint

    return QPoint(menu.sizeHint().width() - 1, -4)


class TipLabel(QLabel):
    """What a view shows in words: the tooltip of ``targets``, not a line of its own."""

    def __init__(self, *targets: QWidget):
        super().__init__(targets[0].parentWidget())
        self.targets = targets
        self.hide()

    def setText(self, text: str) -> None:
        super().setText(text)
        for w in self.targets:
            w.setToolTip(f"<p>{text}</p>" if text else "")


class StatusLine(ElidedLabel):
    """The message of the results beside Run and Stop: the progress of a run, warnings and errors stay; that something
    is done is said for a while (the log under the analyses keeps every message). ``text()``: the whole message."""

    SECONDS = 15

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("runStatus")
        self._timer = QTimer(self, singleShot=True, interval=1000 * self.SECONDS)
        self._timer.timeout.connect(self.hide)

    def _elide(self) -> None:
        width = max(self.contentsRect().width() - 4 - max(self.indent(), 0), 10)
        plain = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " · ", self._full)))
        QLabel.setText(self, self.fontMetrics().elidedText(" ".join(plain.split()), Qt.TextElideMode.ElideRight, width))

    def setText(self, text: str) -> None:
        super().setText(text)
        self.setToolTip(f"<p>{text}</p>" if text else "")

    def show_kind(self, kind: str) -> None:
        theme.set_kind(self, kind)
        self._timer.stop()
        self.setVisible(bool(self._full))
        if kind in ("ok", "info"):
            self._timer.start()


def top_row(run, stop, status, export, parent_layout: QVBoxLayout) -> None:
    """Run | Stop | status … Export."""
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addWidget(run)
    row.addWidget(stop)
    holder = QWidget()  # (the message may come and go: the buttons stay where they are)
    hh = QHBoxLayout(holder)
    hh.setContentsMargins(4, 0, 4, 0)
    hh.addWidget(status)
    row.addWidget(holder, 1)
    row.addWidget(export)
    parent_layout.addLayout(row)
