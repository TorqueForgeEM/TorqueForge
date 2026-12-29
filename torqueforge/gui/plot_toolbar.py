"""The toolbar of every plot: Home, Pan, Zoom and Save (no Back / Forward, no subplot and axes editors), and on every
canvas that has it: a click on a legend entry hides or shows its curves."""

from __future__ import annotations

import contextlib
import re

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..femm.plots import LEGEND_HIDDEN_ALPHA as HIDDEN_ALPHA  # legend entry of a hidden curve
from ..plotting import refit_bottom_legends
from . import look

KEEP = ("Home", "Pan", "Zoom", "Save")
ICONS = {"home": "home", "move": "move", "zoom_to_rect": "zoom", "filesave": "dl"}  # Matplotlib's image -> line icon


class PlotToolbar(NavigationToolbar2QT):
    toolitems = tuple(t for t in NavigationToolbar2QT.toolitems if t[0] in KEEP or t[0] is None)

    def __init__(self, canvas, parent=None, coordinates: bool = True):
        super().__init__(canvas, parent, False)
        self.setObjectName("plotTools")
        self.setIconSize(QSize(16, 16))
        self.layout().setSpacing(4)
        # (the separators of the removed groups: no two in a row, none at the ends)
        for a in self.actions():
            if a.isSeparator():
                a.setVisible(False)
        if coordinates:  # the position of the mouse: small at the lower right of the plot, only while it is on it
            self._position = CoordinateLabel(canvas)
        install_legend_toggle(canvas)

    _position = None

    def set_message(self, s) -> None:
        if self._position is not None:
            self._position.show_text(s)

    def _icon(self, name):
        return look.icon(ICONS.get(name.removesuffix(".png"), "gear"))

    def refresh_icons(self) -> None:
        """The icons in the colours of the current theme."""
        for text, _tip, image, method in self.toolitems:
            if text is not None and method in self._actions:
                self._actions[method].setIcon(self._icon(image + ".png"))

    def _settle(self) -> None:
        """A canvas that renders in a worker (ThreadedCanvas): the frame in progress is finished before a button
        changes the figure."""
        finish = getattr(self.canvas, "finish_render", None)
        if finish is not None:
            finish()

    def home(self, *args):
        self._settle()
        super().home(*args)

    def save_figure(self, *args):
        self._settle()
        with titles_shown(self.canvas.figure):
            return super().save_figure(*args)


class CoordinateLabel(QLabel):
    """The mouse position in the units of the axes, drawn over the lower right corner of the canvas."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self.setObjectName("coordinates")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hide()

    def show_text(self, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            self.hide()
            return
        self.setText(text)
        self.adjustSize()
        c = self.parentWidget()
        self.move(c.width() - self.width() - 4, c.height() - self.height() - 2)
        self.show()


# ---------------------------------------------------------------- title of a plot in the head of its card
def _titles(fig) -> list:
    """The titles of a figure: its own (suptitle) and those of its axes that have a text."""
    top = getattr(fig, "_suptitle", None)
    return ([top] if top is not None and top.get_text() else []) + [ax.title for ax in fig.axes if ax.get_title()]


def adopt_title(fig) -> str:
    """The title for the head of the card, hidden in the figure: the one of the figure, or of its axes if only one of
    them has a title ("": several plots with titles of their own, they stay above their plots)."""
    titles = _titles(fig)
    top = getattr(fig, "_suptitle", None)
    for t in titles:
        t.set_visible(True)
        t.set_in_layout(True)
    if not titles or (titles[0] is not top and len(titles) > 1):
        return ""
    titles[0].set_visible(False)
    titles[0].set_in_layout(False)
    return titles[0].get_text()


@contextlib.contextmanager
def titles_shown(fig):
    """While a figure is saved: with the title that the card shows in its head."""
    hidden = [t for t in _titles(fig) if not t.get_visible()]
    for t in hidden:
        t.set_visible(True)
        t.set_in_layout(True)
    try:
        yield fig
    finally:
        for t in hidden:
            t.set_visible(False)
            t.set_in_layout(False)


def plain_text(title: str) -> str:
    """A plot title without the mathtext marks."""
    return re.sub(r"\\mathregular|\\mathrm|[${}]", "", title)


class PlotCard(QFrame):
    """A plot in a card: the tools at the left of its head, the title in the middle, ``right`` (buttons, choices) at
    its right; the canvas below. The title is that of the figure (:func:`adopt_title`), taken over at every drawing."""

    def __init__(self, canvas, right=(), tools: bool = True, parent=None, title: bool = True, frame: bool = True):
        super().__init__(parent)
        self.setObjectName("plotCard" if frame else "plotPart")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.canvas = canvas
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 10)
        v.setSpacing(4)
        self.head = _Head()
        self.toolbar = PlotToolbar(canvas, self) if tools else None
        self.title = ElidedTitle()
        self.head.fill(self.toolbar, self.title, right)
        v.addWidget(self.head)
        v.addWidget(canvas, 1)
        self.head.setVisible(tools or title or bool(right))
        if title:
            canvas.before_draw = self._sync_title

    def _sync_title(self) -> None:
        refit_bottom_legends(self.canvas.figure)
        self.title.setText(plain_text(adopt_title(self.canvas.figure)))


class ElidedTitle(QLabel):
    """The title of a plot: its first line, shortened to the room; the whole text as tooltip."""

    def __init__(self):
        super().__init__()
        self.setObjectName("plotTitle")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._full = ""

    def setText(self, text: str) -> None:
        if text != self._full:
            self._full = text
            self._fit()

    def text(self) -> str:
        return self._full

    def _fit(self) -> None:
        first = self._full.split("\n")[0]
        shown = self.fontMetrics().elidedText(first, Qt.TextElideMode.ElideRight, max(self.width() - 4, 20))
        super().setText(shown)
        self.setToolTip(self._full if shown != self._full else "")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def minimumSizeHint(self) -> QSize:
        return QSize(20, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:
        return QSize(self.fontMetrics().horizontalAdvance(self._full.split("\n")[0]) + 8, super().sizeHint().height())


class _Head(QWidget):
    """The head of a card: the title in the middle of the card where the room allows it, else between the tools and
    the buttons."""

    def __init__(self):
        super().__init__()
        self.left = self.mid = None
        self.right = QWidget(self)
        self.right_row = QHBoxLayout(self.right)
        self.right_row.setContentsMargins(0, 0, 0, 0)
        self.right_row.setSpacing(8)

    def fill(self, left, mid, right) -> None:
        self.left, self.mid = left, mid
        for w in (left, mid):
            if w is not None:
                w.setParent(self)
        for w in right:
            self.right_row.addWidget(w)

    def add_right(self, widget) -> None:
        self.right_row.addWidget(widget)
        self.updateGeometry()
        self._place()

    def sizeHint(self) -> QSize:
        return QSize(self._sides() + 160, 34)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._sides() + 24, 34)

    def _sides(self) -> int:
        return ((self.left.sizeHint().width() if self.left is not None else 0) + self.right.sizeHint().width() + 16)

    def event(self, e) -> bool:
        if e.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize, QEvent.Type.Show):
            self._place()
            if e.type() == QEvent.Type.LayoutRequest:
                self.updateGeometry()
        return super().event(e)

    def _place(self) -> None:
        w, h = self.width(), self.height()
        x0 = 0
        if self.left is not None:
            s = self.left.sizeHint()
            self.left.setGeometry(0, (h - s.height()) // 2, s.width(), s.height())
            x0 = s.width() + 8
        s = self.right.sizeHint()
        x1 = w - s.width()
        self.right.setGeometry(x1, (h - min(s.height(), h)) // 2, s.width(), min(s.height(), h))
        if self.mid is not None:
            half = min(w // 2 - x0, x1 - 8 - w // 2)  # (centred in the card if there is room for the text)
            need = self.mid.sizeHint().width() // 2 + 2
            if half >= need:
                self.mid.setGeometry(w // 2 - half, 0, 2 * half, h)
            else:
                self.mid.setGeometry(x0, 0, max(x1 - 8 - x0, 0), h)


def _entries(leg):
    """(legend handle, legend text) pairs of a legend."""
    handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
    return list(zip(handles, leg.get_texts(), strict=False))


def _artists_of(fig, label: str) -> list:
    """The curves of the figure with this legend label (lines, scatter / fill collections, bar containers)."""
    out = []
    for ax in fig.axes:
        out += [a for a in (*ax.lines, *ax.collections) if a.get_label() == label]
        for c in ax.containers:
            if c.get_label() == label:
                out += [a for a in c if a is not None and hasattr(a, "set_visible")]
    return out


def _prepare(fig) -> None:
    """Make the legend entries clickable that stand for curves of the figure (once per legend)."""
    legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
    for leg in legends:
        if leg is None or getattr(leg, "_tf_toggle", None) is not None:
            continue
        mapping = {}
        for handle, text in _entries(leg):
            label = text.get_text()
            if not label or not _artists_of(fig, label):
                continue
            for a in (handle, text):
                a.set_picker(True)
                if hasattr(a, "set_pickradius"):
                    a.set_pickradius(6)
                mapping[a] = (label, handle, text)
        leg._tf_toggle = mapping


def install_legend_toggle(canvas) -> None:
    """A click on a legend entry (its line or its text) hides / shows the curves of that label."""
    if getattr(canvas, "_tf_legend_toggle", False):
        return
    canvas._tf_legend_toggle = True

    def on_draw(_event) -> None:
        _prepare(canvas.figure)

    def on_pick(event) -> None:
        fig = canvas.figure
        for leg in [ax.get_legend() for ax in fig.axes] + list(fig.legends):
            entry = (getattr(leg, "_tf_toggle", None) or {}).get(event.artist) if leg is not None else None
            if entry is None:
                continue
            label, handle, text = entry
            artists = _artists_of(fig, label)
            show = not any(a.get_visible() for a in artists)
            for a in artists:
                a.set_visible(show)
            for a in (handle, text):
                a.set_alpha(None if show else HIDDEN_ALPHA)
            canvas.draw_idle()
            return

    canvas.mpl_connect("draw_event", on_draw)
    canvas.mpl_connect("pick_event", on_pick)
