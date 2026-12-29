"""Design workflow as a step bar: numbered steps from left to right (Geometry → … → Analyses) joined by
a line, the settings (FEMM, Display) set apart on the right. Drives a ``QTabWidget`` whose own tab bar is
hidden; a footer offers Back / Next."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QTabWidget, QWidget

from . import look, theme

SETTINGS_WIDTH = 0.9  # cell width of a settings item relative to a step


def _widest(font: QFont, label: str) -> float:
    """Width of the longest word of ``label`` in ``font`` (the words wrap, a word does not)."""
    fm = QFontMetricsF(font)
    return max(fm.horizontalAdvance(word) for word in label.split())


class StepBar(QWidget):
    """Steps (numbered circles with labels) and settings items; ``clicked(index)`` with the tab index."""

    clicked = Signal(int)

    def __init__(self, steps: list[str], settings: list[str], parent=None):
        super().__init__(parent)
        self.steps, self.settings = steps, settings
        self.current = 0
        self.setMouseTracking(True)
        self._hover = -1
        self._keyboard = False  # (the frame of the current item only while the keyboard is used)
        self.setMinimumHeight(76)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # keyboard: Tab to the bar, ←/→ choose a step or setting
        self.setToolTip("Design a machine step by step from left to right; Solver and Display are settings. Keyboard: "
                        "←/→ on the bar, or Ctrl+PgDown / Ctrl+PgUp anywhere")

    def sizeHint(self) -> QSize:
        return QSize(420, 76)

    def set_current(self, index: int) -> None:
        self.current = index
        self.update()

    # ------------------------------------------------------------------ layout
    def _label_font(self, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(max(7.5, font.pointSizeF() * 11 / 13))
        if bold:
            font.setWeight(QFont.Weight.DemiBold)
        return font

    def _needs(self) -> list[float]:
        """Width every item needs: its longest word in bold (the current item) with a margin – a long name
        ("Calibration") gets a wider cell than a short one ("Solver"), so the names do not run into each other."""
        fm = QFontMetricsF(self._label_font(bold=True))
        labels = [*self.steps, *self.settings]
        return [max(34.0, max(fm.horizontalAdvance(w) for w in label.split()) + 6.0) for label in labels]

    def _slots(self) -> list[QRectF]:
        """Cell of every item (steps, then settings, after a gap): as wide as its name needs, the free width shared
        out evenly (the steps getting more than the settings); too narrow a bar: every cell in proportion."""
        n, m = len(self.steps), len(self.settings)
        gap, pad = 12.0, 12.0
        w = self.width() - gap - 2 * pad
        needs = self._needs()
        total = sum(needs)
        if w >= total:
            extra = (w - total) / (n + SETTINGS_WIDTH * m)
            widths = [need + extra * (1.0 if i < n else SETTINGS_WIDTH) for i, need in enumerate(needs)]
        else:
            widths = [need * w / total for need in needs]
        cells, x = [], pad
        for i, width in enumerate(widths):
            if i == n:
                x += gap
            cells.append(QRectF(x, 0, width, self.height()))
            x += width
        return cells

    def _label(self, i: int) -> str:
        n = len(self.steps)
        return self.steps[i] if i < n else self.settings[i - n]

    def event(self, e) -> bool:
        """The tooltip of the item under the mouse: its full name first (a name cut short in a narrow window)."""
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QToolTip

        if e.type() == QEvent.Type.ToolTip:
            i = self._index_at(e.position() if hasattr(e, "position") else QPointF(e.pos()))
            kind = "Step" if 0 <= i < len(self.steps) else "Settings"
            head = f"<b>{kind}: {self._label(i)}</b><br>" if i >= 0 else ""
            QToolTip.showText(e.globalPos(), head + self.toolTip(), self)
            return True
        return super().event(e)

    def _index_at(self, pos) -> int:
        for i, c in enumerate(self._slots()):
            if c.contains(pos):
                return i
        return -1

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _e) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cells = self._slots()
        n = len(self.steps)
        r = min(13.0, min(c.width() for c in cells) / 3)
        cy, idle = 17.0, QColor("#3B4860" if t.dark else "#C3CBD7")
        font, bold = self._label_font(), self._label_font(bold=True)
        number = QFont(self.font())
        number.setWeight(QFont.Weight.DemiBold)
        for i in range(n - 1):  # the line between the steps (blue up to the current one)
            x0, x1 = cells[i].center().x() + r, cells[i + 1].center().x() - r
            p.setPen(QPen(QColor(t.accent) if i < self.current < n else idle, 2, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.FlatCap))
            p.drawLine(QPointF(x0, cy), QPointF(x1, cy))
        if self.settings:  # a hairline before the settings
            xs = (cells[n - 1].right() + cells[n].left()) / 2
            p.setPen(QPen(QColor(t.line), 1))
            p.drawLine(QPointF(xs, 4), QPointF(xs, 48))
        for i, cell in enumerate(cells):
            is_step = i < n
            cur, hover = i == self.current, i == self._hover
            passed = is_step and i < self.current < n
            c = QPointF(cell.center().x(), cy)
            if is_step:
                if cur or passed:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(t.highlight if cur else t.accent))
                    p.drawEllipse(c, r, r)
                else:
                    p.setPen(QPen(QColor(t.accent) if hover else idle, 1.5))
                    p.setBrush(QColor(t.surface))
                    p.drawEllipse(c, r - 0.75, r - 0.75)
                p.setPen(QColor("#16202E" if cur else "#FFFFFF" if passed else t.muted))
                p.setFont(number)
                p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(i + 1))
            else:  # settings: a gear, on an orange tile if current
                if cur or hover:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(t.highlight if cur else t.surface_alt))
                    p.drawRoundedRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), 6, 6)
                p.drawPixmap(QPointF(c.x() - 9, c.y() - 9), look.icon_pixmap("gear", "#16202E" if cur else t.muted, 18))
            label = self.steps[i] if is_step else self.settings[i - n]
            f = QFont(bold if cur else font)
            # long names ("Operating Point") wrap onto a second line; a font step smaller only if a word is too wide
            while _widest(f, label) > cell.width() - 1 and f.pointSizeF() > 7.0:
                f.setPointSizeF(f.pointSizeF() - 0.5)
            if _widest(f, label) > cell.width() - 1:  # still too wide (a very narrow window): cut short with "…", never
                label = QFontMetricsF(f).elidedText(label, Qt.TextElideMode.ElideRight, cell.width() - 1)  # clipped
            p.setFont(f)
            p.setPen(QColor(t.text if (cur or hover or passed) else t.muted))
            p.drawText(QRectF(cell.left() - 1, cy + r + 6, cell.width() + 2, self.height() - cy - r - 6),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, label)
        if self.hasFocus() and self._keyboard and 0 <= self.current < len(cells):  # keyboard focus: a frame
            p.setPen(QPen(QColor(t.accent), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(cells[self.current].adjusted(1, 1, -1, -1), 6, 6)
        p.end()

    # ------------------------------------------------------------------ keyboard
    def keyPressEvent(self, e) -> None:
        self._keyboard = True
        count = len(self.steps) + len(self.settings)
        step = {Qt.Key.Key_Right: 1, Qt.Key.Key_Down: 1, Qt.Key.Key_Left: -1, Qt.Key.Key_Up: -1}.get(e.key())
        if step is not None:
            self.clicked.emit(min(max(self.current + step, 0), count - 1))
        elif e.key() == Qt.Key.Key_Home:
            self.clicked.emit(0)
        elif e.key() == Qt.Key.Key_End:
            self.clicked.emit(count - 1)
        else:
            super().keyPressEvent(e)

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        self._keyboard = e.reason() in (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason)
        self.update()

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.update()

    # ------------------------------------------------------------------ mouse
    def mouseMoveEvent(self, e) -> None:
        i = self._index_at(e.position())
        if i != self._hover:
            self._hover = i
            self.setCursor(Qt.CursorShape.PointingHandCursor if i >= 0 else Qt.CursorShape.ArrowCursor)
            self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = -1
        self.update()

    def mousePressEvent(self, e) -> None:
        i = self._index_at(e.position())
        if i >= 0:
            self.clicked.emit(i)


class StepNavigation(QWidget):
    """Footer under the step pages: Back at the left, "Next: …" at the right; on a settings page back to the step it
    was opened from."""

    def __init__(self, tabs: QTabWidget, n_steps: int, parent=None):
        super().__init__(parent)
        self.tabs, self.n = tabs, n_steps
        h = QHBoxLayout(self)
        h.setContentsMargins(20, 12, 20, 12)
        self.back = QPushButton("Back")
        self.back.setObjectName("back")
        self._last_step = 0  # a settings page: Back returns to the step it was opened from
        self.back.clicked.connect(lambda: self.tabs.setCurrentIndex(
            max(0, self.tabs.currentIndex() - 1) if self.tabs.currentIndex() < self.n else self._last_step))
        self.next = QPushButton()
        self.next.setObjectName("next")
        self.next.clicked.connect(lambda: self.tabs.setCurrentIndex(min(self.n - 1, self.tabs.currentIndex() + 1)))
        h.addWidget(self.back)
        h.addStretch(1)
        h.addWidget(self.next)
        tabs.currentChanged.connect(self._update)
        self._update(tabs.currentIndex())

    def _update(self, i: int) -> None:
        step = i < self.n
        if step:
            self._last_step = i
        self.back.setVisible(i > 0)  # (a settings page: back to the steps – also by keyboard)
        self.back.setText("Back" if step else f"Back to {self.tabs.tabText(self._last_step)}")
        self.next.setVisible(step and i < self.n - 1)
        if step and i < self.n - 1:
            self.next.setText(f"Next: {self.tabs.tabText(i + 1)}")
