"""Reusable widgets: parameter forms generated from ``Param`` definitions and the colour editor."""

from __future__ import annotations

import itertools
import os
import re
import sys
from collections.abc import Sequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QEvent, QLocale, QObject, QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QTabBar,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..geometry.catalog import Param
from ..plotting import COLOR_KEYS, COLOR_PRESETS, DEFAULT_COLORS, FORMER_DEFAULTS
from ..text import title_case
from . import look, theme


class FlowLayout(QLayout):
    """Widgets in a row that wraps onto further rows when the space is too narrow (a row of buttons on a small
    screen or at a large scaling: none is cut off, the panel can get narrower). ``addStretch`` puts the following
    widgets at the right end of their row."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._right: set[int] = set()  # indices of the items after a stretch (right-aligned)
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._items.append(item)

    def addStretch(self, _stretch: int = 1) -> None:
        self._right.add(len(self._items))

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._place(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect) -> None:
        super().setGeometry(rect)
        self._place(rect, apply=True)

    def sizeHint(self) -> QSize:
        items = [i for i in self._items if not i.isEmpty()]
        w = sum(i.sizeHint().width() for i in items) + self.spacing() * max(len(items) - 1, 0)
        return QSize(w, max((i.sizeHint().height() for i in items), default=0))

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect, apply: bool) -> int:
        """Lay the items out in rows within ``rect`` (``apply``: set their geometries); the height used."""
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        rows, row, x = [], [], 0
        for k, item in enumerate(self._items):
            if item.isEmpty():
                continue
            w = item.sizeHint().width()
            if row and x + w > area.width():
                rows.append(row)
                row, x = [], 0
            row.append((k, item, w))
            x += w + self.spacing()
        if row:
            rows.append(row)
        y = area.y()
        for row in rows:
            h = max(item.sizeHint().height() for _, item, _ in row)
            if apply:
                split = next((j for j, (k, _, _) in enumerate(row) if k >= min(self._right, default=10**9)),
                             len(row))
                left, right = row[:split], row[split:]
                x = area.x()
                for _, item, w in left:
                    item.setGeometry(QRect(x, y + (h - item.sizeHint().height()) // 2, w, item.sizeHint().height()))
                    x += w + self.spacing()
                x = area.right() + 1 - sum(w for _, _, w in right) - self.spacing() * max(len(right) - 1, 0)
                for _, item, w in right:
                    item.setGeometry(QRect(x, y + (h - item.sizeHint().height()) // 2, w, item.sizeHint().height()))
                    x += w + self.spacing()
            y += h + self.spacing()
        return max(y - self.spacing() - area.y(), 0) + m.top() + m.bottom()


class LazyCanvas(FigureCanvasQTAgg):
    """Figure canvas that renders only while it is shown. A redraw asked for while it is hidden (another tab or step,
    a view not opened) is done as soon as it is shown or painted – the same picture, without rendering figures
    nobody sees on every edit."""

    _hidden_stale = False  # a redraw was asked for while hidden
    recolored = False  # the theme changed while it was hidden
    before_draw = None  # called right before the figure is rendered (the card takes over its title)

    def draw_idle(self) -> None:
        if not self.isVisible():
            self._hidden_stale = True
            return
        super().draw_idle()

    def draw(self) -> None:
        self._hidden_stale = self.recolored = False
        if self.before_draw is not None:
            self.before_draw()
        super().draw()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.recolored:  # (the picture in the colours of the other theme is not shown, not even for a moment)
            self.draw()
        elif self._hidden_stale:
            self._hidden_stale = False
            super().draw_idle()

    def paintEvent(self, event) -> None:
        if self._hidden_stale:  # (painted without being shown first, e.g. grab()): the current figure
            self.draw()
        super().paintEvent(event)


_switch = {"n": 0, "before": None}  # frames being rendered in workers; the GIL switch interval before them


def _fast_switch(on: bool) -> None:
    """While a frame is rendered in a worker the window thread takes the interpreter back after 1 ms instead of
    Python's 5 ms (Matplotlib's drawing runs Python code in short steps: at 5 ms the window thread waited up to 100 ms
    and more for its turns) – restored when no frame is rendered."""
    if on:
        if _switch["n"] == 0:
            _switch["before"] = sys.getswitchinterval()
            sys.setswitchinterval(min(_switch["before"], 0.001))
        _switch["n"] += 1
    elif _switch["n"] > 0:
        _switch["n"] -= 1
        if _switch["n"] == 0 and _switch["before"] is not None:
            sys.setswitchinterval(_switch["before"])


class ThreadedCanvas(LazyCanvas):
    """:class:`LazyCanvas` whose redraws asked for with ``draw_idle`` (a frame of the rotor animation, another
    quantity, new colour limits) are rendered in a worker thread: Matplotlib's own Agg rendering of the figure – the
    same pixels as :meth:`draw` – while the window stays responsive; the previous picture is shown until the new one
    is done. The figure must not be changed while a frame is rendered: whatever changes it calls
    :meth:`finish_render` first (it waits for the frame in progress – mouse presses, drags, the wheel, keys and
    resizes on the canvas do so by themselves). :meth:`draw` (an explicit redraw) stays synchronous."""

    _rendered = Signal()
    _SETTLE = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
               QEvent.Type.Wheel, QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Resize)
    _job = None  # (thread, renderer, size key) of the frame being rendered (class defaults: Qt sends events while
    _again = False  # the base classes are set up) – a redraw asked for meanwhile: rendered after it

    def __init__(self, figure):
        super().__init__(figure)
        self._deferred = []  # figure events (draw_event) of the worker: processed in the window thread
        self._rendered.connect(self._adopt, Qt.ConnectionType.QueuedConnection)
        callbacks = figure._canvas_callbacks
        process = callbacks.process

        def thread_aware(s, *args, **kwargs):
            import threading

            if threading.current_thread() is not threading.main_thread():
                self._deferred.append((s, args, kwargs))  # (the callbacks touch Qt: never from the worker)
                return None
            return process(s, *args, **kwargs)

        callbacks.process = thread_aware

    def rendering(self) -> bool:
        """A frame is being rendered in the worker."""
        return self._job is not None

    def finish_render(self) -> None:
        """Wait for the frame being rendered and show it (nothing if none is)."""
        job = self._job
        if job is not None:
            job[0].join()
            self._adopt()

    def draw(self) -> None:
        self.finish_render()
        self._again = False  # (this draw shows the current figure)
        super().draw()

    def event(self, e) -> bool:
        if self._job is not None:
            t = e.type()
            if t in self._SETTLE or (t == QEvent.Type.MouseMove and e.buttons() != Qt.MouseButton.NoButton):
                self.finish_render()  # (a click, a drag of the toolbar, a resize change the figure)
        return super().event(e)

    def _draw_idle(self) -> None:
        if not self._draw_pending:
            return
        if self._job is not None:  # the next picture follows the one being rendered
            self._draw_pending = False
            self._again = True
            return
        if not self.isVisible() or self.height() <= 0 or self.width() <= 0:
            super()._draw_idle()
            return
        self._draw_pending = False
        self._start_render()

    def _size_key(self) -> tuple:
        w, h = self.get_width_height(physical=True)
        return w, h, self.figure.dpi

    def _start_render(self) -> None:
        import threading
        import traceback

        from matplotlib.backends.backend_agg import RendererAgg

        if self.before_draw is not None:
            self.before_draw()
        key = self._size_key()
        self.get_renderer()  # (the renderer of this size exists: the layout measures its texts with it)
        renderer = RendererAgg(key[0], key[1], key[2])
        figure = self.figure

        def work() -> None:
            try:
                renderer.clear()
                figure.draw(renderer)
            except Exception:  # noqa: BLE001 – as Matplotlib's own idle draw: said, not fatal
                traceback.print_exc()
            try:
                self._rendered.emit()
            except RuntimeError:  # (the canvas was deleted meanwhile)
                pass

        thread = threading.Thread(target=work, name="figure frame", daemon=True)
        self._job = (thread, renderer, key)
        _fast_switch(True)
        thread.start()

    def _adopt(self) -> None:
        """The frame is done (window thread): shown, and its draw event processed."""
        job = self._job
        if job is None:
            return
        job[0].join()
        self._job = None
        _fast_switch(False)
        _thread, renderer, key = job
        if key == self._size_key():  # (else the canvas changed size meanwhile: drawn again below)
            self.renderer, self._lastKey = renderer, key
            self._hidden_stale = False
        else:
            self._again = True
        deferred, self._deferred = self._deferred, []
        for s, args, kwargs in deferred:
            self.callbacks.process(s, *args, **kwargs)
        self.update()
        if self._again:
            self._again = False
            self.draw_idle()


class _NoWheelMixin:
    """Ignore the mouse wheel unless focused, so scrolling the form doesn't change values."""

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _EmphasisTabBar(QTabBar):
    """Tab bar that underlays the tabs named in ``names`` with a soft orange tint (the style sheet sets one text colour
    for all tabs, so the emphasis is painted behind the text)."""

    def __init__(self, names: Sequence[str], parent: QWidget | None = None):
        super().__init__(parent)
        self._names = set(names)

    def paintEvent(self, event):
        from . import theme

        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(self.count()):
            if self.isTabVisible(i) and self.tabText(i) in self._names:
                r = self.tabRect(i).adjusted(2, 2, -2, -1)
                tint = QColor(t.highlight)  # brand orange: blue read as a selection
                tint.setAlpha(60 if t.dark else 38)
                p.setBrush(tint)
                p.drawRoundedRect(r, 4, 4)
                line = QColor(t.highlight)
                line.setAlpha(170)
                p.setBrush(line)
                p.drawRect(r.left() + 4, r.top(), r.width() - 8, 2)  # thin accent line on top
        p.end()
        super().paintEvent(event)


class SectionTabBar(QTabBar):
    """Tab bar with a thin vertical line before the tab ``section_start`` (or the first visible one after it), when a
    visible tab precedes it: two groups of tabs, e.g. the data and fields of the results | the tabs per study."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.section_start: int | None = None

    def _boundary(self) -> int | None:
        """The first visible tab of the second group, if a visible tab precedes it."""
        if self.section_start is None:
            return None
        first = next((i for i in range(self.section_start, self.count()) if self.isTabVisible(i)), None)
        if first is None or not any(self.isTabVisible(i) for i in range(self.section_start)):
            return None
        return first

    # (no wider tab for the line: Qt did not count that width in the size of the bar – with the last tab selected the
    # bar slid left and cut the first one; the line sits in the padding between the two tabs)
    def paintEvent(self, event):
        super().paintEvent(event)
        k = self._boundary()
        if k is None:
            return
        from . import theme

        r = self.tabRect(k)
        p = QPainter(self)
        p.setPen(QColor(theme.current().border))
        x = r.left()
        p.drawLine(x, r.top() + 6, x, r.bottom() - 6)
        p.end()


class SectionTabWidget(QTabWidget):
    """Tab widget with the :class:`SectionTabBar`: ``set_section_start(i)`` draws the line before tab ``i``."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setTabBar(SectionTabBar(self))
        # every tab in full, no scroll arrows: the tab bar sets the least width of the widget
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.TextElideMode.ElideNone)

    def set_section_start(self, index: int) -> None:
        self.tabBar().section_start = index
        self.tabBar().update()

    def setTabVisible(self, index: int, visible: bool) -> None:  # the boundary tab (its width) may change
        super().setTabVisible(index, visible)
        self.tabBar().update()


class EmphasisTabWidget(QTabWidget):
    """Tab widget whose tabs named in ``emphasized`` stand out slightly (e.g. *Results*)."""

    def __init__(self, emphasized: Sequence[str] = (), parent: QWidget | None = None):
        super().__init__(parent)
        self.setTabBar(_EmphasisTabBar(emphasized, self))


def normalize_number(core: str, point: str) -> tuple[str, str]:
    """A number typed with "." and / or "," → (the number with ``point`` as its decimal separator and without group
    separators, state). State "ok"; "partial" (a group still being typed, e.g. "1.000."); "bad" (no number, e.g.
    "1,5.3"); "ambiguous": one separator of the other kind than ``point`` with exactly three digits behind it
    ("10,000" with point "."), which may be a thousands or a decimal separator – never guessed (a factor 1000)."""
    group = "," if point == "." else "."
    s = core.strip()
    sign = ""
    if s[:1] in ("+", "-"):
        sign, s = s[0], s[1:]
    seps = [i for i, c in enumerate(s) if c in ".,"]
    if not seps:
        return core, "ok"
    lead = lambda h: h.isdigit() and 1 <= len(h) <= 3 and (h[0] != "0" or h == "0")  # first group of a grouping
    if len(seps) == 1:  # one separator: a decimal separator unless it can also be a thousands separator
        head, tail = s[:seps[0]], s[seps[0] + 1:]
        if s[seps[0]] == group and len(tail) == 3 and tail.isdigit() and lead(head) and head != "0":
            return core, "ambiguous"
        return sign + head + point + tail, "ok"
    last = s[seps[-1]]
    if all(s[i] == last for i in seps):  # one kind, several times: thousands separators only ("1.000.000")
        parts = s.split(last)
        if not lead(parts[0]) or parts[0] == "0" or not all(len(p) == 3 and p.isdigit() for p in parts[1:-1]):
            return core, "bad"
        if len(parts[-1]) == 3 and parts[-1].isdigit():
            return sign + "".join(parts), "ok"
        return core, "partial" if parts[-1].isdigit() or parts[-1] == "" else "bad"
    # both kinds: the last separator is the decimal one, the others group the integer part in threes ("12,000.5")
    other = "," if last == "." else "."
    head, tail = s[:seps[-1]], s[seps[-1] + 1:]
    parts = head.split(other)
    if (last in head or not lead(parts[0]) or parts[0] == "0" or not all(len(p) == 3 and p.isdigit()
                                                                         for p in parts[1:])
            or not (tail.isdigit() or tail == "")):
        return core, "bad"
    return sign + "".join(parts) + point + tail, "ok"


_EXPONENT = re.compile(r"^(?P<mantissa>[^eE]*\d[^eE]*)[eE](?P<exp>[+-]?\d*)$")  # "1e6", "2,5E-3"


def _hint(widget: QWidget, text: str) -> None:
    """A short note under an input field that refuses what was typed (only while it is being edited)."""
    if widget.hasFocus():
        QToolTip.showText(widget.mapToGlobal(QPoint(0, widget.height())), text, widget)


def align_form_labels(root: QWidget, width: int = 200) -> None:
    """Give every form under ``root`` (one input page) fields of the same width, so they stand in one column."""
    for form in root.findChildren(ParamForm):
        form.set_field_width(width)


class NumberSpin(QDoubleSpinBox):
    """Number field that takes both "." and "," as the decimal separator, whatever the locale (in a German locale
    Qt reads "." as the group separator: "0.5" became 5). Thousands separators are read where they cannot be a
    decimal separator ("1,000,000", "12,000.5"); a single one with three digits behind it ("10,000") is ambiguous:
    the field does not take it and says why (it never reads it 1000 times too small or too large). Exponent notation
    ("1e6", "2.5e-3") is read as such. Text that is no number stays visible with a note and is not taken (Enter or
    leaving the field restores the value): nothing typed is dropped or misread silently ("1e6" was 16, "1,5.3"
    was 1.53).

    Shown with "." as the decimal separator, as the English interface writes its numbers (a German system showed
    "115,000", read as 115 000), and without trailing zeros ("115", "0.35" – the precision is that of the decimals,
    as before); "," is still read when typed."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setLocale(QLocale.c())

    def textFromValue(self, value: float) -> str:
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        if point in text and "e" not in text.lower():
            text = text.rstrip("0").rstrip(point)
        return "0" if text in ("-0", "") else text

    def _split(self, text: str) -> tuple[str, str, str]:
        pre, suf = self.prefix(), self.suffix()
        core = text
        if pre and core.startswith(pre):
            core = core[len(pre):]
        else:
            pre = ""
        if suf and core.endswith(suf):
            core = core[:-len(suf)]
        else:
            suf = ""
        return pre, core, suf

    def _normal(self, text: str) -> tuple[str, str]:
        pre, core, suf = self._split(text)
        norm, state = normalize_number(core, self.locale().decimalPoint())
        return pre + norm + suf, state

    def _exponent(self, text: str) -> tuple[float | None, str]:
        """A number in exponent notation ("1e6", "2,5E-3") → (its value, "ok"); (None, "partial") while the exponent
        is still being typed ("1e", "1e-"); (None, state of the mantissa) if that is no number; (None, "") if the text
        has no exponent."""
        m = _EXPONENT.match(self._split(text)[1].strip())
        if m is None:
            return None, ""
        point = self.locale().decimalPoint()
        norm, state = normalize_number(m["mantissa"], point)
        if state != "ok":
            return None, state
        if m["exp"] in ("", "+", "-"):
            return None, "partial"
        try:
            value = float(norm.strip().replace(point, ".")) * 10.0 ** int(m["exp"])
        except (ValueError, OverflowError):
            return None, "bad"
        return value, "ok"

    def validate(self, text: str, pos: int):
        from PySide6.QtGui import QValidator

        if self.specialValueText() and text.strip() == self.specialValueText():  # "Auto": the smallest value
            return QValidator.State.Acceptable, text, pos
        core = self._split(text)[1].strip()
        value, state = self._exponent(text)
        if value is not None:  # "1e6": in the range → taken, else not (yet)
            ok = self.minimum() <= value <= self.maximum()
            if not ok:
                _hint(self, f"{value:g} is outside {self.minimum():g} … {self.maximum():g}")
            return (QValidator.State.Acceptable if ok else QValidator.State.Intermediate), text, pos
        if not state:
            norm, state = self._normal(text)
        if state == "bad":
            _hint(self, f"“{core}” is no number: one decimal separator (“.” or “,”), exponents as 1e6 or 2.5e-3")
            return QValidator.State.Intermediate, text, pos  # (stays visible; Enter / leaving restores the value)
        if state in ("partial", "ambiguous"):
            if state == "ambiguous":
                point = self.locale().decimalPoint()
                _hint(self, f"“{core}” is ambiguous: type {core.replace(',', '').replace('.', '')} (no thousands "
                            f"separator) or {core.replace(',', point).replace('.', point)} (decimal)")
            return QValidator.State.Intermediate, text, pos
        result = super().validate(norm, pos)[0]
        if result == QValidator.State.Invalid:
            _hint(self, f"“{core}” is no number")
        return result, text, pos

    def fixup(self, text: str) -> str:
        if self._exponent(text)[1] or self._normal(text)[1] != "ok":  # (Qt would drop the separator: "10,000" →
            return text  # 10000 – a guess; an exponent is read by valueFromText)
        return super().fixup(self._normal(text)[0])

    def valueFromText(self, text: str) -> float:
        if self.specialValueText() and text.strip() == self.specialValueText():
            return self.minimum()
        value, _state = self._exponent(text)
        if value is not None:
            return value
        return super().valueFromText(self._normal(text)[0])


class DoubleSpin(_NoWheelMixin, NumberSpin):
    pass


class IntSpin(_NoWheelMixin, QSpinBox):
    """Whole-number field: a decimal separator is not dropped silently ("12.5" became 125) – the text stays visible
    with a note and is not taken (Enter or leaving the field restores the value)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lineEdit().setTextMargins(6, 0, 8, 0)

    def _core(self, text: str) -> str:
        if self.prefix() and text.startswith(self.prefix()):
            text = text[len(self.prefix()):]
        if self.suffix() and text.endswith(self.suffix()):
            text = text[:-len(self.suffix())]
        return text.strip()

    def validate(self, text: str, pos: int):
        from PySide6.QtGui import QValidator

        core = self._core(text)
        if "." in core or "," in core:
            _hint(self, f"“{core}”: this field takes a whole number")
            return QValidator.State.Intermediate, text, pos
        return super().validate(text, pos)

    def fixup(self, text: str) -> str:
        core = self._core(text)
        if "." in core or "," in core:  # (Qt would drop it as a group separator: "12.5" → 125)
            return text
        return super().fixup(text)


SHORT_ROLE = Qt.ItemDataRole.UserRole + 41  # what the closed box shows for an entry (Combo.set_short)


class Combo(_NoWheelMixin, QComboBox):
    """Combo box whose drop-down list is as wide as its longest entry and whose full text shows as tooltip while the
    closed box is too narrow for it (long entries in a narrow form column)."""

    popup_hidden = Signal()  # the drop-down list was closed (hover previews end)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._own_tip = ""  # a tooltip set from outside: kept
        self.currentIndexChanged.connect(lambda _i: self._sync_cut_tip())

    def setToolTip(self, text: str) -> None:
        self._own_tip = text
        super().setToolTip(text)

    def _sync_cut_tip(self) -> None:
        if self._own_tip:
            return
        text = self.currentText()
        room = self.width() - 36  # (the arrow and the frame)
        super().setToolTip(text if text and self.fontMetrics().horizontalAdvance(text) > room else "")

    def set_short(self, index: int, text: str) -> None:
        """What the closed box shows for the entry ``index`` (the list and :meth:`currentText` keep the full text)."""
        self.setItemData(index, text, SHORT_ROLE)
        self.update()

    def shown_text(self, room: float) -> str:
        """The text of the closed box: the short form of the entry; what does not fit into ``room`` loses its remark in
        brackets, then its last parts ("a · b · c"), then it ends with "…"."""
        text = (self.itemData(self.currentIndex(), SHORT_ROLE) or look.short_choice(self.currentText().strip())
                or self.currentText().strip())
        fits = lambda s: self.fontMetrics().horizontalAdvance(s) <= room
        if not fits(text) and text.endswith(")") and " (" in text:
            text = text[:text.rindex(" (")]
        while not fits(text) and " · " in text:
            text = text[:text.rindex(" · ")]
        return self.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(room))

    def paintEvent(self, event) -> None:
        if self.isEditable():
            super().paintEvent(event)
            return
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        icon = 0 if opt.currentIcon.isNull() else opt.iconSize.width() + 4
        opt.currentText = self.shown_text(self.width() - 46 - icon)
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_cut_tip()

    def showPopup(self) -> None:
        width = max((self.fontMetrics().horizontalAdvance(self.itemText(i)) for i in range(self.count())), default=0)
        self.view().setMinimumWidth(min(width + 40, 900))  # the whole entries in the list
        super().showPopup()

    def hidePopup(self) -> None:
        super().hidePopup()
        self.popup_hidden.emit()


HELP_WIDTH = 24  # the column of the help buttons


class HelpButton(QToolButton):
    """Small round "?" that shows an explanation: as tooltip on hover; a click opens it as a popup with a link to
    the entry of the input ``key`` in the documentation (the parameter reference of the handbook)."""

    def __init__(self, text: str, parent: QWidget | None = None, key: str | None = None):
        super().__init__(parent)
        self._body = text
        self._key = key
        # a fixed-width table makes Qt wrap long rich-text tooltips instead of one very wide line
        self._text = (f"<table width='360'><tr><td>{text}<br><span style='color:gray'>Click: more in the "
                      "documentation</span></td></tr></table>")
        self.setAccessibleName("Help")
        self.setToolTip(self._text)
        self.setCursor(QCursor(Qt.CursorShape.WhatsThisCursor))
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedSize(HELP_WIDTH, 26)
        self.setObjectName("help")  # styled by the theme
        look.set_icon(self, "help", "muted")
        self.clicked.connect(self._pin)

    def _pin(self) -> None:
        from torqueforge.gui.help_viewer import HelpPopup

        QToolTip.hideText()
        self._popup = HelpPopup(self._body, self._key, self)
        self._popup.show_at(self.mapToGlobal(QPoint(self.width(), self.height())))


def field_row(editor: QWidget, help_text: str = "", key: str | None = None, width: int = 200) -> QWidget:
    """The field of an input row: ``editor`` at the right, at most ``width`` wide (a check box: at the left), behind it
    the help button (with the documentation of the input ``key``) or its empty place – so the fields of a page stand
    in one column."""
    w = _FieldRow()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 3, 0, 2)  # (room for the ring around the field being edited)
    h.setSpacing(8)
    w.editor = editor
    if isinstance(editor, QCheckBox):
        h.addWidget(editor, 1)
    else:
        editor.setMaximumWidth(width)
        h.addStretch(1)
        h.addWidget(editor, 1000)
    if help_text:
        h.addWidget(HelpButton(help_text, key=key), 0, Qt.AlignmentFlag.AlignVCenter)
    else:
        h.addSpacing(HELP_WIDTH + 8)
    return w


class _FieldRow(QWidget):
    """The field side of an input row (:func:`field_row`); draws the ring around the field being edited."""

    editor = None
    _ring = False

    def set_ring(self, on: bool) -> None:
        if on != self._ring:
            self._ring = on
            self.update()

    def paintEvent(self, _event) -> None:
        if self._ring and self.editor is not None and not isinstance(self.editor, QCheckBox):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.current().ring))
            p.drawRoundedRect(self.editor.geometry().adjusted(-3, -3, 3, 3), 8, 8)
            p.end()


class UnitLabel(QLabel):
    """The unit inside a number field, at its right end (the number stands right-aligned before it)."""

    def __init__(self, field: QAbstractSpinBox, unit: str):
        super().__init__(unit, field)
        self.setContentsMargins(8, 0, 0, 0)
        self.setObjectName("unit")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        n = len(unit)
        self._w = 42 if n <= 3 else 56 if n <= 5 else 64 if n <= 7 else 86
        field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        field.lineEdit().setTextMargins(0, 0, self._w, 0)
        field.installEventFilter(self)
        self._place()

    def _place(self) -> None:
        f = self.parentWidget()
        self.setGeometry(f.width() - self._w - 1, 1, self._w, f.height() - 2)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.Resize:
            self._place()
        return False


def _choice_tree(groups, labels: dict) -> tuple:
    """Tree of a grouped choice for ``TopologyCombo``: ``(header, (…))`` nodes, ``(value, label)`` leaves; values
    without a group follow at the end, empty groups are dropped."""
    seen: set = set()

    def build(nodes):
        out = []
        for n in nodes:
            if isinstance(n, tuple):
                sub = build(n[1])
                if sub:
                    out.append((n[0], sub))
            elif n in labels:
                seen.add(n)
                out.append((n, labels[n]))
        return tuple(out)

    tree = build(groups)
    return (*tree, *((v, lab) for v, lab in labels.items() if v not in seen))


class TopologyCombo(Combo):
    """Machine topology selection as a tree: group headers (not selectable) and indented machine
    types; the closed box shows the end of the path, e.g. ``IPM › Double V``."""

    PATH_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(self, tree, path_of, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMaxVisibleItems(30)
        self._add(tree, 0, path_of)

    def _add(self, nodes, level: int, path_of) -> None:
        indent = "\u2003" * level
        for key, rest in nodes:
            if isinstance(rest, tuple):  # group header
                self.addItem(indent + title_case(key))
                item = self.model().item(self.count() - 1)
                item.setEnabled(False)
                font = QFont()
                font.setBold(True)
                item.setFont(font)
                self._add(rest, level + 1, path_of)
            else:
                self.addItem(indent + title_case(rest), key)
                path = title_case(path_of(key))
                self.setItemData(self.count() - 1, path, self.PATH_ROLE)
                parts = path.split(" › ")  # (arrangement and family are chosen by the tiles above)
                self.set_short(self.count() - 1, " › ".join(parts[2:] or parts[-1:]))


class HoverWatcher(QObject):
    """Calls ``callback(key)`` when the mouse enters a watched widget and ``callback("")`` when it
    leaves (unless it moved straight into another watched widget)."""

    def __init__(self, parent: QObject, callback):
        super().__init__(parent)
        self._callback = callback
        self._keys: dict[QObject, str] = {}

    def watch(self, widget: QWidget, key: str) -> None:
        self._keys[widget] = key
        widget.installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        key = self._keys.get(obj)
        if key is not None:
            if event.type() == QEvent.Type.Enter:
                self._callback(key)
            elif event.type() == QEvent.Type.Leave:
                w = QApplication.widgetAt(QCursor.pos())
                while w is not None and w not in self._keys:
                    w = w.parentWidget()
                self._callback(self._keys.get(w, ""))
        return super().eventFilter(obj, event)

class ElidedLabel(QLabel):
    """One-line label whose text is shortened with "…" to the available width (full text as tooltip).
    It never asks the layout for the width of its text, so long or changing texts (progress messages)
    cannot widen the panel it sits in and move the splitter."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._full = ""
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def text(self) -> str:
        return self._full

    def _elide(self) -> None:
        width = max(self.contentsRect().width() - 4 - max(self.indent(), 0), 10)
        super().setText(self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, width))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._elide()

    def minimumSizeHint(self) -> QSize:
        return QSize(40, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(120, super().sizeHint().height())


_FORM_EVENTS = frozenset((QEvent.Type.Enter, QEvent.Type.Leave, QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn,
                          QEvent.Type.KeyPress, QEvent.Type.FocusOut))  # the events ParamForm watches
_USER_FOCUS = (Qt.FocusReason.MouseFocusReason, Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
               Qt.FocusReason.ShortcutFocusReason)


class ParamForm(QWidget):
    """Label/editor rows for a list of parameters. Emits ``changed(key)`` on user edits only,
    ``hovered(key)`` when the mouse enters a row ("" when it leaves) and ``focused(key)`` when an
    editor gains the keyboard focus ("" when it loses it)."""

    changed = Signal(str)
    hovered = Signal(str)
    focused = Signal(str)
    drive_requested = Signal(str)  # a derived (read-only) field was clicked: make it the driving dimension

    def __init__(self, params: Sequence[Param], parent: QWidget | None = None, order=None, show_help=None,
                 names: dict[str, str] | None = None):
        """``order(params)``: the rows in display order; values keep the order of ``params`` (signatures,
        project files). ``show_help(param)``: whether a row with a help text gets its "?" (default: every one).
        ``names``: other names of some rows (key -> name; symbol, unit and note stay those of the label)."""
        super().__init__(parent)
        self._names = names or {}
        self._params = {p.key: p for p in params}
        self._hidden: set[str] = set()  # rows shown elsewhere (another form): never shown here
        self._widgets: dict[str, QWidget] = {}
        self._layout = QFormLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)  # (long labels wrap in their column)
        self._layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._layout.setVerticalSpacing(0)
        self._layout.setHorizontalSpacing(8)
        self._rows: dict[str, QWidget] = {}  # field widget of each row (editor, or editor + "?")
        self._watch: dict[QObject, str] = {}  # label, row and editor of each parameter -> key
        self._extra: dict[str, QWidget] = {}  # editors of add_extra_row
        self._derived: dict[str, str] = {}  # key -> tooltip of a derived (read-only) dimension
        self._int_options: dict[str, tuple[int, ...]] = {}  # integer inputs offered as a list (set_int_options)
        for p in (order(params) if order else params):
            w = self._make_editor(p)
            self._widgets[p.key] = w
            row = field_row(w, p.help if p.help and (show_help is None or show_help(p)) else "", p.key)
            self._rows[p.key] = row
            if p.kind == "bool":
                self._layout.addRow(row)  # the check box carries its own label
            else:
                self._layout.addRow(self._row_label(p.label, self._names.get(p.key)), row)
            for obj in {w, row, self._layout.labelForField(row)} - {None}:
                self._watch[obj] = p.key
                obj.installEventFilter(self)
        self._widgets = {p.key: self._widgets[p.key] for p in params}

    @staticmethod
    def _row_label(label: str, name: str | None = None) -> look.RowLabel:
        lab = look.RowLabel(label)
        lab.setMinimumHeight(33)
        if name:
            lab.set_name(name)
        return lab

    def set_field_width(self, width: int) -> None:
        """The width of the fields (their right edge stays)."""
        for w in [*self._widgets.values(), *self._extra.values()]:
            if not isinstance(w, QCheckBox):
                w.setMaximumWidth(width)
        self._field_width = width

    def _mark_label(self, key: str, on: bool) -> None:
        """The name of the row being edited is bold."""
        row = self._rows.get(key) or getattr(self, "_extra_rows", {}).get(key)
        if isinstance(row, _FieldRow):
            row.set_ring(on)
        lab = self._layout.labelForField(row) if row is not None else None
        if isinstance(lab, look.RowLabel):
            lab.set_active(on)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        t = event.type()
        if t not in _FORM_EVENTS:  # (most events, e.g. the re-polish of a theme switch: back to Qt at once)
            return False
        key = self._watch.get(obj)
        if key is not None:
            if t == QEvent.Type.Enter:
                self.hovered.emit(key)
            elif t == QEvent.Type.Leave:  # may move onto another part of the same row
                self.hovered.emit(self._key_at_cursor())
            elif t == QEvent.Type.MouseButtonPress and key in self._derived:
                self.drive_requested.emit(key)
                return True
            elif t == QEvent.Type.FocusIn and obj is (self._widgets.get(key) or self._extra.get(key)):
                self._mark_label(key, True)
                if event.reason() in _USER_FOCUS:  # not when the window is activated or a page is opened
                    self.focused.emit(key)
            elif t == QEvent.Type.KeyPress and obj is (self._widgets.get(key) or self._extra.get(key)):
                self.focused.emit(key)  # still edited: shown again if the mouse went away meanwhile
            elif t == QEvent.Type.FocusOut and obj is (self._widgets.get(key) or self._extra.get(key)):
                self._mark_label(key, False)
                self.focused.emit("")
        return super().eventFilter(obj, event)

    def add_extra_row(self, key: str, label: str, editor: QWidget, help_text: str = "", index: int = 0) -> None:
        """A row whose value is kept elsewhere (not in ``values()``), aligned with the other rows; hovering or
        focusing it emits ``hovered`` / ``focused`` with ``key`` like a parameter row."""
        row = field_row(editor, help_text, key, getattr(self, "_field_width", 200))
        self._layout.insertRow(index, self._row_label(label), row)
        if isinstance(editor, QAbstractSpinBox):
            UnitLabel(editor, look.split_label(label)[2])
        self._extra[key] = editor
        self._extra_rows = {**getattr(self, "_extra_rows", {}), key: row}
        for obj in {editor, row, self._layout.labelForField(row)} - {None}:
            self._watch[obj] = key
            obj.installEventFilter(self)
        self._fix_tab_order()  # (the row was added last: Tab would reach it last, wherever it is shown)

    def _fix_tab_order(self) -> None:
        """Tab moves through the editors in the order the rows are shown."""
        editors = []
        for r in range(self._layout.rowCount()):
            item = (self._layout.itemAt(r, QFormLayout.ItemRole.FieldRole)
                    or self._layout.itemAt(r, QFormLayout.ItemRole.SpanningRole))
            key = self._watch.get(item.widget()) if item is not None else None
            editor = (self._widgets.get(key) or self._extra.get(key)) if key else None
            if editor is not None:
                editors.append(editor)
        for a, b in itertools.pairwise(editors):
            QWidget.setTabOrder(a, b)

    def _key_at_cursor(self) -> str:
        w = QApplication.widgetAt(QCursor.pos())
        while w is not None:
            if w in self._watch:
                return self._watch[w]
            w = w.parentWidget()
        return ""

    def _make_editor(self, p: Param) -> QWidget:
        emit = lambda *_, k=p.key: self.changed.emit(k)
        if p.kind == "bool":
            w = QCheckBox(self._names.get(p.key) or look.short_text(p.label))
            note = look.split_label(p.label)[3]
            w.setToolTip(note[:1].upper() + note[1:] if note else "")
            w.setMinimumHeight(28)
            w.toggled.connect(emit)
            return w
        if p.kind == "choice":
            if p.groups:  # long lists: values under bold group headers, the closed box shows the entry
                labels = dict(p.choices)
                w = TopologyCombo(_choice_tree(p.groups, labels), lambda k, labels=labels: labels.get(k, k))
            else:
                w = Combo()
                for value, label in p.choices:
                    w.addItem(title_case(label), value)
                    if look.short_choice(title_case(label)):
                        w.set_short(w.count() - 1, look.short_choice(title_case(label)))
            w.currentIndexChanged.connect(emit)
        elif p.kind == "int":
            w = IntSpin()
            w.setRange(int(p.minimum if p.minimum is not None else -10**6),
                       int(p.maximum if p.maximum is not None else 10**6))
            w.setSingleStep(int(p.step or 1))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(emit)
        else:
            w = DoubleSpin()
            w.setRange(p.minimum if p.minimum is not None else -1e4, p.maximum if p.maximum is not None else 1e4)
            w.setDecimals(p.decimals)
            w.setSingleStep(p.step or (0.1 if abs(p.default) < 5 else 0.5))
            w.setKeyboardTracking(False)
            w.valueChanged.connect(emit)
        if isinstance(w, QAbstractSpinBox):
            _name, _symbol, unit, note = look.split_label(p.label)
            UnitLabel(w, unit)
            if look.is_auto(note) and p.minimum == 0:  # "0 = shaft diameter"
                w.setSpecialValueText("Auto")
        w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        w.setMinimumWidth(110)
        return w

    def values(self) -> dict:
        out = {}
        for key, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            else:
                out[key] = w.currentData() if isinstance(w, QComboBox) else w.value()
        return out

    def set_values(self, values: dict) -> None:
        """Set editors from ``values`` (unknown keys ignored) without emitting ``changed``."""
        for key, v in values.items():
            w = self._widgets.get(key)
            if w is None:
                continue
            w.blockSignals(True)
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif key in self._int_options:
                self._fill_int_options(key, int(v))
            elif isinstance(w, QComboBox):
                i = w.findData(v)
                if i < 0:  # unknown value: the first selectable entry (not a group header)
                    i = next((j for j in range(w.count()) if w.itemData(j) is not None), 0)
                w.setCurrentIndex(i)
            else:
                w.setValue(v)
            w.blockSignals(False)

    def set_int_options(self, key: str, options: Sequence[int]) -> None:
        """Offer only ``options`` for the integer input ``key``: a drop-down replaces its spin box. A current value
        that is not among them stays selected, marked "not possible"."""
        w = self._widgets[key]
        if key not in self._int_options:
            combo = Combo()
            combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            combo.setMinimumWidth(110)
            combo.setMaximumWidth(w.maximumWidth())
            combo.currentIndexChanged.connect(lambda *_, k=key: self.changed.emit(k))
            value = int(w.value())
            row = self._rows[key]
            (row.layout() if row is not w else self._layout).replaceWidget(w, combo)
            if row is w:
                self._rows[key] = combo
            else:
                row.editor = combo  # (the ring around the field being edited is drawn from it)
            self._watch.pop(w, None)
            self._watch[combo] = key
            combo.installEventFilter(self)
            w.hide()  # (it is deleted only when the event loop runs again)
            w.deleteLater()
            self._widgets[key] = w = combo
        else:
            value = int(w.currentData())
        self._int_options[key] = tuple(sorted({int(n) for n in options}))
        self._fill_int_options(key, value)

    def _fill_int_options(self, key: str, value: int) -> None:
        w, options = self._widgets[key], self._int_options[key]
        w.blockSignals(True)
        w.clear()
        for n in sorted({*options, value}):
            w.addItem(str(n) if n in options else f"{n} (not possible)", n)
        w.setCurrentIndex(w.findData(value))
        w.blockSignals(False)

    def set_derived(self, key: str, derived: bool, tooltip: str = "") -> None:
        """Show ``key`` as a derived dimension: read-only and greyed (its value follows from the driving ones);
        clicking it emits ``drive_requested``."""
        w = self._widgets.get(key)
        if not isinstance(w, QDoubleSpinBox | QSpinBox):
            return
        if derived:
            self._derived[key] = tooltip
            edit = w.lineEdit()
            if edit not in self._watch:  # clicks land on the spin box's line edit
                self._watch[edit] = key
                edit.installEventFilter(self)
        else:
            self._derived.pop(key, None)
        w.setReadOnly(derived)  # the style sheet hides the arrows (NoButtons would blank the text under it)
        w.setProperty("derived", derived)
        w.setToolTip(tooltip if derived else "")
        w.style().unpolish(w)
        w.style().polish(w)

    def set_done(self, key: str, done: bool, tooltip: str = "") -> None:
        """Mark a check box as done (green, "(done)"): its results exist for the current inputs."""
        from . import theme

        w = self._widgets.get(key)
        if not isinstance(w, QCheckBox):
            return
        if w.property("bare"):  # (its row in the Analyses tab shows it)
            return
        label = self._names.get(key) or look.short_text(self._params[key].label)
        if done:
            w.setText(f"{label}   (done)")
            w.setStyleSheet(f"color:{theme.current().status['ok'][1]};")
        else:
            w.setText(label)
            w.setStyleSheet("")
        w.setToolTip(tooltip)

    def update_visibility(self, all_params: dict, keys=None) -> None:
        """Show the rows whose ``visible`` test passes for ``all_params`` (``keys``: only these rows)."""
        for key, p in self._params.items():
            if p.visible is not None and (keys is None or key in keys) and key not in self._hidden:
                shown = bool(p.visible(all_params))
                self._layout.setRowVisible(self._rows[key], shown)

    def set_extra_visible(self, key: str, shown: bool) -> None:
        """Show or hide the row of :meth:`add_extra_row` ``key``."""
        row = getattr(self, "_extra_rows", {}).get(key)
        if row is not None:
            self._layout.setRowVisible(row, shown)

    def hide_rows(self, keys: Sequence[str]) -> None:
        """Hide the rows of ``keys`` for good (their inputs are edited in another form)."""
        for key in keys:
            if key in self._rows:
                self._hidden.add(key)
                self._layout.setRowVisible(self._rows[key], False)


MAX_PATH = 260  # Windows without long-path support: a path (with its terminating zero) has at most this many characters


def long_paths_enabled() -> bool:
    """Whether this process may use paths longer than MAX_PATH (Windows: LongPathsEnabled in the registry and a
    long-path aware program; other systems: always)."""
    if sys.platform != "win32":
        return True
    try:
        import ctypes

        return bool(ctypes.windll.ntdll.RtlAreLongPathsEnabled())
    except (AttributeError, OSError):  # (Windows before 10.1607: never)
        return False


def path_length_hint(path, error: BaseException | None = None) -> str:
    """A note for a file error on ``path``: on Windows without long-path support a path of MAX_PATH characters or
    more cannot be opened or written – the error ("No such file or directory") does not say so. "" if that
    is not the cause. The temporary file a save writes first ("….tmp") is included."""
    if not path or (error is not None and not isinstance(error, OSError)) or long_paths_enabled():
        return ""
    n = len(os.path.abspath(os.fspath(path)))
    if n + len(".tmp") < MAX_PATH:
        return ""
    return (f"\n\nThe path has {n} characters: Windows handles at most {MAX_PATH - 1} unless long paths are enabled "
            "(LongPathsEnabled). Choose a shorter folder or file name.")


def parse_color(text: str, fallback: str) -> str:
    """Accept ``#RRGGBB``/``RRGGBB`` or ``r g b`` with components in [0, 1]; else ``fallback``."""
    t = text.strip()
    c = QColor(t if t.startswith("#") else f"#{t}")
    if len(t.lstrip("#")) == 6 and c.isValid():
        return c.name().upper()
    try:
        rgb = [float(v) for v in t.replace(",", " ").strip("[]").split()]
        if len(rgb) == 3 and all(0 <= v <= 1 for v in rgb):
            return "#{:02X}{:02X}{:02X}".format(*(round(v * 255) for v in rgb))
    except ValueError:
        pass
    return fallback


class ColorEditor(QWidget):
    """Colour preset selector plus one swatch/hex row per component. Emits ``changed``."""

    changed = Signal()
    CUSTOM = "Custom"

    SHORT = {"phaseA": "Phase A", "phaseB": "Phase B", "phaseC": "Phase C", "magnetNorth": "Magnets N",
             "magnetSouth": "Magnets S", "rotorCoil": "Rotor Coils", "separator": "Separators", "air": "Air Gap"}

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.colors = dict(DEFAULT_COLORS)
        self.preset = Combo()  # (placed in the head of the section by the Display tab)
        self.preset.addItems([*COLOR_PRESETS, self.CUSTOM])
        self.preset.set_short(0, "Default")
        self.preset.setFixedWidth(130)
        self.preset.currentTextChanged.connect(self._on_preset)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        for col in (0, 4):  # name | #hex | swatch, twice per row
            grid.setColumnStretch(col, 1)
        grid.setColumnMinimumWidth(3, 8)
        v.addLayout(grid)

        self._swatches: dict[str, QPushButton] = {}
        self._hex: dict[str, QLineEdit] = {}
        for i, (key, label) in enumerate(COLOR_KEYS):
            row, col = i // 2, 4 * (i % 2)
            name = QLabel(self.SHORT.get(key, label))
            name.setToolTip(label)
            grid.addWidget(name, row, col)
            hx = QLineEdit()
            hx.setObjectName("hex")
            hx.setFixedWidth(66)
            hx.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            hx.setToolTip("Hex color (e.g. #CCD4DC) or r g b in [0, 1]")
            hx.editingFinished.connect(lambda k=key: self._on_hex(k))
            grid.addWidget(hx, row, col + 1)
            sw = QPushButton()
            sw.setFixedSize(34, 20)
            sw.setToolTip(f"Click to select color for {label}")
            sw.setAccessibleName(f"Color of {label}")
            sw.clicked.connect(lambda _=False, k=key: self._pick(k))
            grid.addWidget(sw, row, col + 2)
            self._swatches[key], self._hex[key] = sw, hx

        row = QHBoxLayout()
        reset = QPushButton("Reset Colors")
        reset.clicked.connect(self.reset)
        row.addWidget(reset)
        row.addStretch(1)
        v.addLayout(row)
        self._sync()

    def _sync(self) -> None:
        for key, c in self.colors.items():
            if key in self._swatches:
                self._swatches[key].setStyleSheet(
                    f"QPushButton {{ background-color:{c}; border:1px solid #8893A5; border-radius:4px; "
                    "min-height:0; padding:0; }")
                self._hex[key].setText(c)

    def _set_custom(self) -> None:
        """Name the colours shown: the preset they are, else "Custom"."""
        name = next((n for n, p in COLOR_PRESETS.items() if p == self.colors), self.CUSTOM)
        self.preset.blockSignals(True)
        self.preset.setCurrentText(name)
        self.preset.blockSignals(False)

    def load(self, colors: dict[str, str]) -> None:
        """The colours of a project; the standard colours of former versions are today's standard colours."""
        self.colors.update({k: DEFAULT_COLORS[k] if c.upper() == FORMER_DEFAULTS.get(k) else c
                            for k, c in colors.items() if k in DEFAULT_COLORS})
        self._set_custom()
        self._sync()

    def _on_preset(self, name: str) -> None:
        if name in COLOR_PRESETS:
            self.colors = dict(COLOR_PRESETS[name])
            self._sync()
            self.changed.emit()

    def _pick(self, key: str) -> None:
        c = QColorDialog.getColor(QColor(self.colors[key]), self, f"Select color: {key}")
        if c.isValid():
            self.colors[key] = c.name().upper()
            self._set_custom()
            self._sync()
            self.changed.emit()

    def _on_hex(self, key: str) -> None:
        new = parse_color(self._hex[key].text(), self.colors[key])
        if new != self.colors[key]:
            self.colors[key] = new
            self._set_custom()
            self.changed.emit()
        self._sync()

    def reset(self) -> None:
        self.preset.setCurrentText("Default (Standard)")
        self.colors = dict(DEFAULT_COLORS)
        self._sync()
        self.changed.emit()


def mirror_rows(owner: ParamForm, keys: Sequence[str], names: dict[str, str] | None = None) -> ParamForm | None:
    """A form showing the rows ``keys`` of ``owner`` in another place, e.g. the loss inputs of the materials in the Loss
    Models tab. ``owner`` keeps the values (project files, signatures, its ``changed`` signal) and hides the rows; an
    edit here goes to ``owner`` and emits its ``changed``; ``owner.set_values`` and ``owner.update_visibility``
    reach the copy. None if ``owner`` has none of the keys."""
    keys = [k for k in keys if k in owner._params]
    if not keys:
        return None
    mirror = ParamForm([owner._params[k] for k in keys], names=names or owner._names)
    vals = owner.values()
    mirror.set_values({k: vals[k] for k in keys})
    owner.hide_rows(keys)
    set_owner, vis_owner = owner.set_values, owner.update_visibility

    def set_values(values: dict) -> None:
        set_owner(values)
        sub = {k: v for k, v in values.items() if k in mirror._params}
        if sub:
            mirror.set_values(sub)

    def update_visibility(all_params: dict, keys=None) -> None:
        vis_owner(all_params, keys)
        mirror.update_visibility(all_params, keys)

    def edited(key: str) -> None:
        set_owner({key: mirror.values()[key]})
        owner.changed.emit(key)

    owner.set_values, owner.update_visibility = set_values, update_visibility
    mirror.changed.connect(edited)
    mirror.hovered.connect(owner.hovered.emit)
    mirror.focused.connect(owner.focused.emit)
    owner.mirrors = [*getattr(owner, "mirrors", []), mirror]
    return mirror


class FormKeys(QObject):
    """Some parameters of several :class:`ParamForm` seen as one form (values, set_values, visibility,
    ``changed`` for those keys only) – e.g. the temperatures, each shown in the box of its winding."""

    changed = Signal(str)

    def __init__(self, forms: Sequence[ParamForm], keys: Sequence[str], parent: QObject | None = None):
        super().__init__(parent)
        self.forms, self.keys = list(forms), tuple(keys)
        for f in self.forms:
            f.changed.connect(lambda key: self.changed.emit(key) if key in self.keys else None)

    def values(self) -> dict:
        out = {}
        for f in self.forms:
            out |= {k: v for k, v in f.values().items() if k in self.keys}
        return out

    def set_values(self, values: dict) -> None:
        sub = {k: v for k, v in values.items() if k in self.keys}
        for f in self.forms:
            f.set_values(sub)

    def update_visibility(self, all_params: dict) -> None:
        """Only the rows of ``keys``: the other rows of the forms follow their own form's values."""
        for f in self.forms:
            f.update_visibility(all_params, keys=self.keys)


class MultiForm(QObject):
    """Several :class:`ParamForm` acting as one (same API): values, set_values, visibility, done marks and the
    signals of all of them – for a form split into separate boxes (e.g. the analysis cards)."""

    changed = Signal(str)
    hovered = Signal(str)
    focused = Signal(str)

    def __init__(self, forms: Sequence[ParamForm], parent: QObject | None = None):
        super().__init__(parent)
        self.forms = list(forms)
        self._params = {k: p for f in self.forms for k, p in f._params.items()}
        # values that replace the editors' for a while (the Run of a single analysis card: the other ticks read as
        # off while that run is planned and started – the boxes themselves stay as they are)
        self.override: dict | None = None
        # key -> callable(done, tooltip): the "done" mark of that key shown elsewhere (the status of a card)
        self.done_hooks: dict = {}
        for f in self.forms:
            f.changed.connect(self.changed)
            f.hovered.connect(self.hovered)
            f.focused.connect(self.focused)

    def values(self) -> dict:
        out = {}
        for f in self.forms:
            out |= f.values()
        if self.override:
            out |= self.override
        return out

    def set_values(self, values: dict) -> None:
        for f in self.forms:
            f.set_values(values)

    def update_visibility(self, all_params: dict) -> None:
        for f in self.forms:
            f.update_visibility(all_params)

    def set_done(self, key: str, done: bool, tooltip: str = "") -> None:
        hook = self.done_hooks.get(key)
        if hook is not None:
            hook(done, tooltip)
            return
        for f in self.forms:
            if key in f._params:
                f.set_done(key, done, tooltip)

    def any_visible(self, form: ParamForm, all_params: dict) -> bool:
        """Whether ``form`` shows at least one row for ``all_params``."""
        return any(p.visible is None or p.visible(all_params) for p in form._params.values())


class LabelSpinner(QWidget):
    """The turning arc of a status line: placed at the left end of ``label`` (the text moves aside) and shown while
    the status is "busy" (:meth:`set_busy`), in the text colour of that status."""

    def __init__(self, label: QLabel, size: int = 14):
        super().__init__(label)
        self.label = label
        self.spinner = Spinner(size, self)
        self.setFixedSize(size, size)
        lay = QHBoxLayout(label)
        lay.setContentsMargins(9, 0, 0, 0)
        lay.addWidget(self, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        self.setVisible(False)

    def set_busy(self, busy: bool) -> None:
        if busy:
            from . import theme

            pal = self.spinner.palette()
            pal.setColor(pal.ColorRole.Highlight, QColor(theme.current().status["busy"][1]))
            self.spinner.setPalette(pal)
        if busy != self.isVisible():
            self.setVisible(busy)
            self.label.setIndent(self.width() + 10 if busy else -1)
            if isinstance(self.label, ElidedLabel):
                self.label._elide()


class Spinner(QWidget):
    """A turning arc (busy animation) in the highlight colour; turns while shown."""

    def __init__(self, size: int = 18, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._step)

    def _step(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = max(2.0, self.width() / 8)
        rect = QRectF(w, w, self.width() - 2 * w, self.height() - 2 * w)
        track = QColor(self.palette().highlight().color())
        track.setAlpha(50)
        painter.setPen(QPen(track, w))
        painter.drawEllipse(rect)
        pen = QPen(self.palette().highlight().color(), w)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, -self._angle * 16, 100 * 16)  # (1/16 degrees, counter-clockwise: turns clockwise)


class BusyDialog(QDialog):
    """A small frameless window with the turning arc and a line of text, shown while a file is read or written:
    the window cannot be used meanwhile (modal) and says what it waits for."""

    def __init__(self, parent: QWidget | None, text: str):
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setObjectName("busyDialog")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 16, 26, 16)
        lay.setSpacing(14)
        self.spinner = Spinner(26, self)
        self.label = QLabel(text, self)
        lay.addWidget(self.spinner)
        lay.addWidget(self.label)
        self.setStyleSheet("#busyDialog { border: 1px solid palette(mid); border-radius: 8px; }")

    def set_text(self, text: str) -> None:
        self.label.setText(text)
        self.adjustSize()
        QApplication.processEvents()  # (shown before the window thread is busy again)

    def popup(self) -> None:
        if not self.isVisible():
            self.adjustSize()
            par = self.parentWidget()
            if par is not None:
                c = par.frameGeometry().center()
                self.move(c.x() - self.width() // 2, c.y() - self.height() // 2)
            self.show()
            QApplication.processEvents()


def run_busy(parent: QWidget | None, text: str, work, dialog: BusyDialog | None = None):
    """``work()`` in a worker thread while the busy window turns (the window thread keeps painting it); returns its
    result or raises its exception. ``dialog``: a busy window to use (left open for what follows), else one of its
    own with ``text``, closed at the end."""
    import threading

    from PySide6.QtCore import QEventLoop

    own = dialog is None
    box = BusyDialog(parent, text) if own else dialog
    if text and not own:
        box.label.setText(text)
    result: dict = {}
    loop = QEventLoop()
    done = threading.Event()

    def run():
        try:
            result["value"] = work()
        except BaseException as e:  # noqa: BLE001 – raised again in the window thread
            result["error"] = e
        finally:
            done.set()

    timer = QTimer()
    timer.setInterval(30)
    timer.timeout.connect(lambda: done.is_set() and loop.quit())
    threading.Thread(target=run, name="busy", daemon=True).start()
    timer.start()
    box.popup()
    if not done.is_set():
        loop.exec()
    timer.stop()
    if own:
        box.close()
    if "error" in result:
        raise result["error"]
    return result.get("value")
