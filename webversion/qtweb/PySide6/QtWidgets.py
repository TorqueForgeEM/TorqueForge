"""Widgets and layouts. Every widget keeps its state here; :func:`flush` sends the page what changed of those on show
(a widget is created there when it is seen first)."""
import html as _q_html
import math
import re
import sys

from . import QtCore, QtGui, bridge, qss
from ._base import enums
from .QtCore import (QByteArray, QCoreApplication, QEvent, QEventLoop, QObject, QPoint, QPointF, QRect, QRectF, QSize, QSizeF, Qt,
                     QTimer, QUrl, Signal, deliver)
from .QtGui import (QAction, QActionGroup, QBrush, QColor, QCursor, QEnterEvent, QFocusEvent, QFont, QFontMetrics, QGuiApplication, QHelpEvent, QIcon,
                    QKeyEvent, QKeySequence, QMouseEvent, QPainter, QPaintEvent, QPalette, QPixmap, QResizeEvent, QShortcut, QValidator, QWheelEvent, QWindow)

QWIDGETSIZE_MAX = 16777215
_dirty: dict = {}
_mounted: dict = {}
_windows: list = []  # shown top-level widgets, the last one in front


_PLACES = ("lay", "cw", "ws", "acts", "bar", "corner", "pg")  # what a widget sends about where its children are


def _q_own(cls, name):
    """The program (or Matplotlib) overrides the method ``name``."""
    k = "own " + name
    v = cls.__dict__.get(k)
    if v is None:
        f = getattr(cls, name, None)
        v = f is not None and not getattr(f, "__module__", "").startswith("PySide6")
        setattr(cls, k, v)
    return v


def flush():
    """Send the changes of the widgets on show."""
    n = 0
    while _dirty and n < 20:  # (painting may change more)
        batch = list(_dirty)
        _dirty.clear()
        n += 1
        for w in batch:
            if not w._q_deleted and w._q_id in _mounted:
                try:
                    if w.isVisible():
                        w._q_sync()
                    else:
                        w._q_late = True
                except Exception:  # (one widget that cannot be shown must not end the program)
                    sys.excepthook(*sys.exc_info())
    bridge.post()


QtCore.flush_ui = flush

_asked: dict = {}  # widgets whose children changed their sizes: LayoutRequest at the next turn
_NO_SIZE = {"q", "tip", "cur", "ev", "ctx", "pal", "aria", "op", "fp", "d", "sel", "k", "cur_", "items", "glass", "abs"}


def _q_sizes_changed(w):
    """As Qt: the widgets around one that changed its size hint get a LayoutRequest (only those that look at it)."""
    p = w._q_par
    while isinstance(p, QWidget) and not p._q_deleted:
        by_hand = w._q_pos is not None and _q_own(type(p), "resizeEvent")  # (it places this child itself, by its size hint)
        if by_hand or p._q_filters or any(_q_own(type(p), k) for k in ("event", "sizeHint", "minimumSizeHint")):
            _q_ask_soon(p, by_hand)
        if p.isWindow():
            return
        w, p = p, p._q_par


def _q_ask_soon(p, by_hand):
    if not _asked:
        QTimer.singleShot(0, _q_ask_layouts)
    _asked[p] = by_hand or _asked.get(p, False)


def _q_ask_layouts():
    l = list(_asked.items())
    _asked.clear()
    for w, by_hand in l:
        if not w._q_deleted:
            if by_hand and w._q_geo is not None:
                deliver(w, QResizeEvent(w.size(), w.size()))
            w._q_dirt()  # (its own size hint is asked for again)
            deliver(w, QEvent(QEvent.Type.LayoutRequest))


@enums
class QSizePolicy:
    def __init__(self, h=None, v=None, *_q_a):
        self.h = QSizePolicy.Policy.Fixed if h is None else h
        self.v = QSizePolicy.Policy.Fixed if v is None else v
        self.hs = self.vs = 0
        self.keep = False
    def horizontalPolicy(self): return self.h
    def verticalPolicy(self): return self.v
    def setHorizontalPolicy(self, p): self.h = p
    def setVerticalPolicy(self, p): self.v = p
    def setHorizontalStretch(self, s): self.hs = s
    def setVerticalStretch(self, s): self.vs = s
    def horizontalStretch(self): return self.hs
    def verticalStretch(self): return self.vs
    def setRetainSizeWhenHidden(self, on): self.keep = on
    def retainSizeWhenHidden(self): return self.keep
    def setHeightForWidth(self, _q_on): pass
    def hasHeightForWidth(self): return False
    def setWidthForHeight(self, _q_on): pass


_q_P = QSizePolicy.Policy


# ------------------------------------------------------------------ layouts
class QLayoutItem:
    _q_align = 0
    def widget(self): return None
    def layout(self): return None
    def spacerItem(self): return None
    def alignment(self): return Qt.AlignmentFlag(self._q_align)
    def setAlignment(self, a): self._q_align = int(a)
    def isEmpty(self): return False
    def sizeHint(self): return QSize()
    def minimumSize(self): return QSize()
    def setGeometry(self, _q_r): pass
    def geometry(self): return QRect()
    def expandingDirections(self): return Qt.Orientation(0)


class QWidgetItem(QLayoutItem):
    def __init__(self, w): self.w = w
    def widget(self): return self.w
    def isEmpty(self): return self.w._q_hid and not self.w._q_policy.keep
    def sizeHint(self): return self.w.sizeHint()
    def minimumSize(self): return self.w.minimumSizeHint()
    def geometry(self): return self.w.geometry()


class QSpacerItem(QLayoutItem):
    def __init__(self, w=0, h=0, hp=_q_P.Minimum, vp=_q_P.Minimum): self.s, self.p = (w, h), (hp, vp)
    def spacerItem(self): return self
    def changeSize(self, w, h, *_q_p): self.s = (w, h)


@enums
class QLayout(QObject, QLayoutItem):
    def __init__(self, parent=None, **kw):
        self._q_host, self._q_its, self._q_m, self._q_sp, self._q_outer = None, [], None, -1, None
        super().__init__(None, **kw)
        if isinstance(parent, QWidget):
            parent.setLayout(self)
        elif isinstance(parent, QLayout):
            parent.addLayout(self)

    def _q_root(self):
        l = self
        while l._q_outer is not None:
            l = l._q_outer
        return l._q_host

    def _q_ch(self):
        w = self._q_root()
        if w is not None:
            w._q_dirt()

    def _q_adopt(self):
        """The widgets of this layout become children of the widget it belongs to."""
        host = self._q_root()
        if host is None:
            return
        for i in range(self.count()):
            it = self.itemAt(i)
            if it is None:
                continue
            w, l = it.widget(), it.layout()
            if w is not None:
                w._q_take(host)
            elif l is not None:
                l._q_outer = self
                l._q_adopt()

    def _q_add(self, it, at=None):
        self._q_its.insert(len(self._q_its) if at is None or at < 0 else at, it)
        w, l = it.widget(), it.layout()
        if l is not None:
            l._q_outer = self
        host = self._q_root()
        if host is not None:
            if w is not None:
                w._q_take(host)
            elif l is not None:
                l._q_adopt()
        self._q_ch()
        return it

    def layout(self): return self
    def parentWidget(self): return self._q_root()
    def parent(self): return self._q_outer or self._q_host
    def addWidget(self, w, *_q_a): self.addItem(QWidgetItem(w)); self._q_adopt(); self._q_ch()
    addChildWidget = addWidget
    def addItem(self, it): self._q_add(it)
    def count(self): return len(self._q_its)
    def itemAt(self, i): return self._q_its[i] if 0 <= i < len(self._q_its) else None
    def takeAt(self, i):
        it = self._q_its.pop(i) if 0 <= i < len(self._q_its) else None
        if it is not None and it.layout() is not None:
            it.layout()._q_outer = None
        self._q_ch()
        return it
    def _q_forget(self, w):
        for it in list(self._q_its):
            if it.widget() is w:
                self._q_its.remove(it)
                self._q_ch()
                return True
            if it.layout() is not None and it.layout()._q_forget(w):
                return True
        return False
    def removeWidget(self, w): self._q_forget(w)
    def removeItem(self, it):
        if it in self._q_its:
            self._q_its.remove(it)
            if it.layout() is not None:
                it.layout()._q_outer = None
            self._q_ch()
    def replaceWidget(self, a, b, *_q_o):
        for it in self._q_its:
            if it.widget() is a:
                it.w = b
                host = self._q_root()
                if host is not None:
                    b._q_take(host)
                self._q_ch()
                return QWidgetItem(a)
            if it.layout() is not None and (r := it.layout().replaceWidget(a, b)):
                return r
        return None
    def indexOf(self, w): return next((i for i, it in enumerate(self._q_its) if it.widget() is w or it is w or (it.layout() is w and w is not None)), -1)
    def setAlignment(self, *a):
        if len(a) == 1:
            self._q_align = int(a[0])
            self._q_ch()
            return True
        for it in self._q_its:
            if it.widget() is a[0] or it.layout() is a[0]:
                it._q_align = int(a[1])
                self._q_ch()
                return True
        return False
    def setContentsMargins(self, *a): self._q_m = tuple(a) if len(a) == 4 else a[0].v; self._q_ch()
    def _q_margins(self):
        if self._q_m is not None:
            return self._q_m
        return (0,) * 4 if self._q_host is None else (11,) * 4 if self._q_host.isWindow() else (9,) * 4
    def contentsMargins(self): return QtCore.QMargins(*self._q_margins())
    def getContentsMargins(self): return self._q_margins()
    def setSpacing(self, s): self._q_sp = s; self._q_ch()
    def spacing(self): return 6 if self._q_sp < 0 else self._q_sp
    def contentsRect(self): return self._q_root().contentsRect()
    def setSizeConstraint(self, _q_c): pass
    def setEnabled(self, _q_on): pass
    def isEnabled(self): return True
    def activate(self): return True
    def invalidate(self): pass
    update = invalidate
    def isEmpty(self): return all(i.isEmpty() for i in (self.itemAt(k) for k in range(self.count())) if not isinstance(i, QSpacerItem))
    def hasHeightForWidth(self): return False
    def heightForWidth(self, _q_w): return -1
    def menuBar(self): return None

    def _q_item(self, it):
        """One item for the page (None: nothing to show)."""
        if it.isEmpty():
            return None
        if (w := it.widget()) is not None:
            return {"w": w._q_mount(), **({"a": it._q_align} if it._q_align else {})}
        if (l := it.layout()) is not None:
            return {"l": l._q_spec(), **({"a": l._q_align} if l._q_align else {})}
        return {"sp": it.s, "p": it.p}

    def _q_spec(self):  # a layout of the program itself (FlowLayout: rows that wrap)
        right = min(getattr(self, "_right", ()) or (10**9,))
        its = [(k, self._q_item(self.itemAt(k))) for k in range(self.count())]
        its = [(k, i) for k, i in its if i]
        first = next((k for k, _ in its if k >= right), None)
        return {"t": "flow", "sp": self.spacing(), "m": self._q_margins(), "i": [{**i, "r": 1} if k == first else i for k, i in its]}


@enums
class QBoxLayout(QLayout):
    _q_dir = "v"
    def __init__(self, *a, **kw):
        par = None
        for v in a:
            if isinstance(v, QBoxLayout.Direction):
                self._q_dir = "h" if v in (0, 1) else "v"
            else:
                par = v
        super().__init__(par, **kw)
    def _q_put(self, it, stretch=0, at=None): it.st = stretch; return self._q_add(it, at)
    def addWidget(self, w, stretch=0, alignment=0): i = QWidgetItem(w); i._q_align = int(alignment); self._q_put(i, stretch)
    def insertWidget(self, at, w, stretch=0, alignment=0): i = QWidgetItem(w); i._q_align = int(alignment); self._q_put(i, stretch, at)
    def addLayout(self, l, stretch=0): self._q_put(l, stretch)
    def insertLayout(self, at, l, stretch=0): self._q_put(l, stretch, at)
    def addItem(self, it): self._q_put(it, getattr(it, "st", 0))
    def insertItem(self, at, it): self._q_put(it, 0, at)
    def addSpacing(self, n): self.insertSpacing(-1, n)
    def insertSpacing(self, at, n):
        s = QSpacerItem(n, 0, _q_P.Fixed, _q_P.Minimum) if self._q_dir == "h" else QSpacerItem(0, n, _q_P.Minimum, _q_P.Fixed)
        s.fix = n
        self._q_put(s, 0, at)
    def addStretch(self, k=0): self.insertStretch(-1, k)
    def insertStretch(self, at, k=0): self._q_put(QSpacerItem(0, 0, _q_P.Expanding, _q_P.Expanding), k, at)
    def addSpacerItem(self, s): self._q_put(s)
    def setStretchFactor(self, w, k):
        for it in self._q_its:
            if it.widget() is w or it.layout() is w:
                it.st = k
                self._q_ch()
                return True
        return False
    def setStretch(self, i, k): self._q_its[i].st = k; self._q_ch()
    def stretch(self, i): return self._q_its[i].st
    def setDirection(self, d): self._q_dir = "h" if d in (0, 1) else "v"; self._q_ch()
    def direction(self): return QBoxLayout.Direction.LeftToRight if self._q_dir == "h" else QBoxLayout.Direction.TopToBottom
    def _q_spec(self):
        out = []
        for it in self._q_its:
            s = self._q_item(it)
            if s is None:
                continue
            if it.st:
                s["s"] = it.st
            if hasattr(it, "fix"):
                s = {"fix": it.fix}
            out.append(s)
        return {"t": self._q_dir, "sp": self.spacing(), "m": self._q_margins(), "i": out}


class QVBoxLayout(QBoxLayout):
    _q_dir = "v"


class QHBoxLayout(QBoxLayout):
    _q_dir = "h"


class QGridLayout(QLayout):
    def __init__(self, parent=None, **kw):
        self._q_cs, self._q_rs, self._q_hs, self._q_vs, self._q_cm, self._q_rm = {}, {}, -1, -1, {}, {}
        super().__init__(parent, **kw)
    def _q_at(self, it, a):
        a = [int(v) for v in a]
        r, c = a[:2] if len(a) >= 2 else divmod(len(self._q_its), 1)
        it.pos = (r, c, *(a[2:4] if len(a) >= 4 else (1, 1)))
        al = a[4] if len(a) > 4 else a[2] if len(a) == 3 else 0
        if al:
            it._q_align = al
        self._q_add(it)
    def addWidget(self, w, *a, alignment=0): self._q_at(QWidgetItem(w), (*a, alignment) if alignment else a)
    def addLayout(self, l, *a): self._q_at(l, a)
    def addItem(self, it, *a): self._q_at(it, a or (self.rowCount(), 0))
    def setColumnStretch(self, c, k): self._q_cs[c] = k; self._q_ch()
    def setRowStretch(self, r, k): self._q_rs[r] = k; self._q_ch()
    def columnStretch(self, c): return self._q_cs.get(c, 0)
    def rowStretch(self, r): return self._q_rs.get(r, 0)
    def setColumnMinimumWidth(self, c, w): self._q_cm[c] = w; self._q_ch()
    def setRowMinimumHeight(self, r, h): self._q_rm[r] = h; self._q_ch()
    def setHorizontalSpacing(self, s): self._q_hs = s; self._q_ch()
    def setVerticalSpacing(self, s): self._q_vs = s; self._q_ch()
    def horizontalSpacing(self): return self._q_hs if self._q_hs >= 0 else self.spacing()
    def verticalSpacing(self): return self._q_vs if self._q_vs >= 0 else self.spacing()
    def rowCount(self): return max((i.pos[0] + i.pos[2] for i in self._q_its), default=1)
    def columnCount(self): return max((i.pos[1] + i.pos[3] for i in self._q_its), default=1)
    def itemAtPosition(self, r, c): return next((i for i in self._q_its if i.pos[0] <= r < i.pos[0] + i.pos[2] and i.pos[1] <= c < i.pos[1] + i.pos[3]), None)
    def getItemPosition(self, i): return self._q_its[i].pos
    def _q_spec(self):
        out = [{**s, "p": i.pos} for i in self._q_its if (s := self._q_item(i))]
        return {"t": "g", "sp": [self.horizontalSpacing(), self.verticalSpacing()], "m": self._q_margins(), "i": out, "cs": self._q_cs, "rs": self._q_rs, "cm": self._q_cm, "rm": self._q_rm}


@enums
class QFormLayout(QLayout):
    def __init__(self, parent=None, **kw):
        self._q_rows, self._q_hs, self._q_vs, self._q_wrap, self._q_grow = [], -1, -1, 0, None
        super().__init__(parent, **kw)
    def _q_mk(self, v):
        if v is None:
            return None
        if isinstance(v, str):
            v = QLabel(v)
        it = QWidgetItem(v) if isinstance(v, QWidget) else v
        self._q_its.append(it)
        if it.layout() is not None:
            it.layout()._q_outer = self
        return it
    def insertRow(self, at, *a):
        a = a[0] if len(a) == 1 and isinstance(a[0], tuple) else a
        row = [None, self._q_mk(a[0]), True, True] if len(a) == 1 else [self._q_mk(a[0]), self._q_mk(a[1]), True, False]
        self._q_rows.insert(len(self._q_rows) if at < 0 else at, row)
        self._q_adopt()
        self._q_ch()
    def addRow(self, *a): self.insertRow(-1, *a)
    def setWidget(self, r, role, w):
        while len(self._q_rows) <= r:
            self._q_rows.append([None, None, True, False])
        self._q_rows[r][{0: 0, 1: 1, 2: 1}[int(role)]] = self._q_mk(w)
        self._q_rows[r][3] = int(role) == 2
        self._q_adopt()
        self._q_ch()
    def rowCount(self): return len(self._q_rows)
    def _q_row_of(self, v):
        if isinstance(v, int):
            return v
        return next((k for k, r in enumerate(self._q_rows) for i in r[:2] if i is not None and (i.widget() is v or i.layout() is v)), -1)
    def labelForField(self, v):
        k = self._q_row_of(v)
        return self._q_rows[k][0].widget() if k >= 0 and self._q_rows[k][0] is not None else None
    def itemAt(self, i, role=None):
        if role is None:
            return self._q_its[i] if 0 <= i < len(self._q_its) else None
        r = self._q_rows[i]
        return r[0] if int(role) == 0 else r[1] if (int(role) == 2) == r[3] else None
    def setRowVisible(self, v, on):
        k = self._q_row_of(v)
        if k >= 0 and self._q_rows[k][2] != bool(on):
            self._q_rows[k][2] = bool(on)
            for i in self._q_rows[k][:2]:
                if i is not None and i.widget() is not None:
                    i.widget().setVisible(on)
            self._q_ch()
    def isRowVisible(self, v): return self._q_rows[self._q_row_of(v)][2]
    def removeRow(self, v):
        k = self._q_row_of(v)
        for i in self._q_rows.pop(k)[:2]:
            if i is not None:
                self._q_its.remove(i)
                if i.widget() is not None:
                    i.widget().deleteLater()
        self._q_ch()
    def takeRow(self, v): k = self._q_row_of(v); r = self._q_rows.pop(k); [self._q_its.remove(i) for i in r[:2] if i]; self._q_ch(); return r
    def _q_forget(self, w):
        for r in self._q_rows:
            for j in (0, 1):
                if r[j] is not None and r[j].widget() is w:
                    r[j] = None
        return super()._q_forget(w)
    def getWidgetPosition(self, w): k = self._q_row_of(w); return k, (QFormLayout.ItemRole.SpanningRole if self._q_rows[k][3] else QFormLayout.ItemRole.LabelRole if self._q_rows[k][0] and self._q_rows[k][0].widget() is w else QFormLayout.ItemRole.FieldRole)
    def setFieldGrowthPolicy(self, p): self._q_grow = p
    def setRowWrapPolicy(self, p): self._q_wrap = int(p); self._q_ch()
    def rowWrapPolicy(self): return QFormLayout.RowWrapPolicy(self._q_wrap)
    def setLabelAlignment(self, _q_a): pass
    def setFormAlignment(self, _q_a): pass
    def setHorizontalSpacing(self, s): self._q_hs = s; self._q_ch()
    def setVerticalSpacing(self, s): self._q_vs = s; self._q_ch()
    def horizontalSpacing(self): return self._q_hs if self._q_hs >= 0 else self.spacing()
    def verticalSpacing(self): return self._q_vs if self._q_vs >= 0 else self.spacing()
    def _q_spec(self):
        out = []
        for a, b, on, span in self._q_rows:
            if on:
                x, y = (self._q_item(a) if a else None), (self._q_item(b) if b else None)
                if x or y:
                    out.append([x, y, int(span)])
        return {"t": "f", "sp": [self.horizontalSpacing(), self.verticalSpacing()], "m": self._q_margins(), "i": out, "wrap": self._q_wrap}


class QStackedLayout(QLayout):
    pass


# ------------------------------------------------------------------ widgets
@enums
class QWidget(QObject):
    customContextMenuRequested = Signal(object)
    windowTitleChanged = Signal(str)
    _q_kind = "w"
    _q_pol = (_q_P.Preferred, _q_P.Preferred)
    _q_hint = None  # (w, h) of a default size the page cannot know
    _q_late = _q_kept_hid = False
    _q_paints = False

    def __init__(self, parent=None, flags=None, **kw):
        self._q_id = 0
        self._q_hid = False
        self._q_shown = False  # (a window)
        self._q_new_shown = False
        self._q_lay = None
        self._q_sent, self._q_css, self._q_font_, self._q_pal, self._q_cur = {}, "", None, None, None
        self._q_en, self._q_tip_, self._q_title_, self._q_icon_, self._q_focus_pol = True, "", "", None, 0
        self._q_min, self._q_max, self._q_geo, self._q_size, self._q_pos = [0, 0], [QWIDGETSIZE_MAX, QWIDGETSIZE_MAX], None, None, None
        self._q_policy = QSizePolicy(*self._q_pol)
        self._q_flags = int(flags or 0)
        self._q_attrs = set()
        self._q_tracking = self._q_watch = self._q_modified = False
        self._q_ops = None
        self._q_opac = 1.0
        self._q_ctxmenu = 0
        self._q_acts = []
        super().__init__(parent, **kw)
        if parent is not None and not self.isWindow() and parent.isVisible():
            self._q_hid = self._q_new_shown = True  # (as Qt: a child made later shows with show() or in a layout)

    # tree
    def setParent(self, parent, *flags):
        old = self._q_par
        if flags:
            self._q_flags = int(flags[0])
        if old is parent:
            return
        was = self.isVisible()
        if self in _windows:
            _windows.remove(self)
            bridge.send("hide", self._q_id)
        if old is not None and isinstance(old, QWidget) and old._q_lay is not None:
            old._q_lay._q_forget(self)
        super().setParent(parent)
        for p in (old, parent):
            if isinstance(p, QWidget):
                p._q_dirt()
        if isinstance(parent, QWidget):
            if parent._q_filters:
                deliver(parent, QtGui.QChildEvent(QEvent.Type.ChildAdded, self))
            if old is not None and not self.isWindow():
                pass
        elif was:
            self._q_shown = False
            _q_vis(self, False)

    def _q_take(self, host):
        """Placed in a layout of ``host``: its child, shown with it."""
        if self._q_par is not host:
            keep, lay = self._q_hid, self._q_par._q_lay if isinstance(self._q_par, QWidget) else None
            old = self._q_par
            if old is not None:
                if self in old._q_children:
                    old._q_children.remove(self)
                if isinstance(old, QWidget):
                    # (the page moves the element: should it come back while ``old`` is hidden, its places are the same
                    # as sent last – and have to be sent again nevertheless)
                    old._q_sent = {k: v for k, v in old._q_sent.items() if k not in _PLACES}
                    old._q_dirt()
            if lay is not None:  # (it leaves the layout it was in: no empty place stays there)
                lay._q_forget(self)
            if self in _windows:
                _windows.remove(self)
            self._q_par, self._q_hid = host, keep or self._q_kept_hid
            host._q_children.append(self)
        if self._q_new_shown:
            self._q_new_shown = self._q_hid = False
            if host.isVisible():
                _q_vis(self, True)

    def isWidgetType(self): return True
    def parentWidget(self): return self._q_par if isinstance(self._q_par, QWidget) else None
    def window(self):
        w = self
        while not w.isWindow() and w.parentWidget() is not None:
            w = w._q_par
        return w
    def topLevelWidget(self): return self.window()
    def isWindow(self): return self._q_par is None or bool(self._q_flags & 1) and (self._q_flags & 0xff) != 0
    def windowHandle(self): return _qwindow
    def winId(self): return self._q_id
    def nativeParentWidget(self): return self.window()
    def isAncestorOf(self, w):
        while w is not None:
            w = w._q_par
            if w is self:
                return True
        return False
    def childAt(self, *_q_a): return None
    def screen(self): return QtGui._q_screen
    def layout(self): return self._q_lay
    def setLayout(self, l):
        if self._q_lay is l:
            return
        self._q_lay, l._q_host = l, self
        l._q_par = self
        self._q_children.append(l)
        if type(l).count is QLayout.count or hasattr(l, "_q_items"):  # (a layout of the program has no items while it is made)
            l._q_adopt()
        self._q_dirt()

    # shown or not
    def isVisible(self):
        w = self
        while True:
            if w.isWindow():
                return w._q_shown
            if w._q_hid:
                return False
            w = w._q_par
            if w is None:
                return False
    def isHidden(self): return self._q_hid if not self.isWindow() else not self._q_shown
    def isVisibleTo(self, a):
        w = self
        while w is not None and w is not a:
            if w.isHidden():
                return False
            w = w._q_par
        return True
    def setVisible(self, on):
        on = bool(on)
        self._q_new_shown = False
        self._q_kept_hid = not on
        if self.isWindow():
            if on == self._q_shown:
                return
            self._q_shown = self._q_hid = False
            self._q_shown = on
            if on:
                _windows.append(self)
                self._q_mount()
                _q_vis(self, True)
                self._q_sync()
                bridge.send("show", self._q_id, self._q_window_spec())
            else:
                if self in _windows:
                    _windows.remove(self)
                bridge.send("hide", self._q_id)
                _q_vis(self, False)
            return
        if on != self._q_hid:
            return
        above = self._q_par.isVisible() if isinstance(self._q_par, QWidget) else False
        self._q_hid = not on
        if above:
            _q_vis(self, on)
            _q_sizes_changed(self)
        if isinstance(self._q_par, QWidget):
            self._q_par._q_dirt()
    def show(self): self.setVisible(True)
    def hide(self): self.setVisible(False)
    def setHidden(self, on): self.setVisible(not on)
    def showNormal(self): self.show()
    showMaximized = showFullScreen = showNormal
    def showMinimized(self): pass
    def isMinimized(self): return False
    def isMaximized(self): return False
    def isFullScreen(self): return False
    def windowState(self): return Qt.WindowState(0)
    def setWindowState(self, _q_s): pass
    def raise_(self):
        p = self._q_par
        if self.isWindow():
            if self._q_shown and self in _windows:
                _windows.remove(self); _windows.append(self)
                bridge.send("raise", self._q_id)
        elif p is not None and p._q_children[-1] is not self:
            p._q_children.remove(self); p._q_children.append(self)
            p._q_dirt()
    def lower(self):
        p = self._q_par
        if p is not None and p._q_children[0] is not self:
            p._q_children.remove(self); p._q_children.insert(0, self)
            p._q_dirt()
    def activateWindow(self): self.window().raise_()
    def isActiveWindow(self): return True
    def close(self):
        e = QtGui.QCloseEvent()
        if not deliver(self, e) and not e.isAccepted():
            return False
        if not e.isAccepted():
            return False
        self.hide()
        if Qt.WidgetAttribute.WA_DeleteOnClose in self._q_attrs:
            self.deleteLater()
        return True

    # window
    def _q_window_spec(self):
        t = self._q_flags & 0xff
        g = {"title": self._q_full_title(), "popup": int(t == 9), "tool": int(t in (11, 13)), "bare": int(bool(self._q_flags & 0x800)), "main": int(isinstance(self, QMainWindow)),
             "modal": int(getattr(self, "_q_modal", False)), "size": self._q_size, "pos": self._q_pos}
        return g
    def _q_full_title(self): return self._q_title_.replace("[*]", "*" if self._q_modified else "")
    def _q_win(self):
        if self._q_shown and self.isWindow():
            bridge.send("win", self._q_id, self._q_window_spec())
    def setWindowTitle(self, t):
        if t != self._q_title_:
            self._q_title_ = t
            self._q_win()
            self.windowTitleChanged.emit(t)
    def windowTitle(self): return self._q_title_
    def setWindowModified(self, on):
        if on != self._q_modified:
            self._q_modified = bool(on)
            self._q_win()
    def isWindowModified(self): return self._q_modified
    def setWindowIcon(self, i): self._q_icon_ = i
    def windowIcon(self): return self._q_icon_ or QIcon()
    def setWindowFlags(self, f): self._q_flags = int(f)
    def setWindowFlag(self, f, on=True): self._q_flags = self._q_flags | int(f) if on else self._q_flags & ~int(f)
    def windowFlags(self): return Qt.WindowType(self._q_flags)
    def windowType(self): return Qt.WindowType(self._q_flags & 0xff)
    def setWindowModality(self, m): self._q_modal = int(m) != 0
    def setWindowOpacity(self, _q_o): pass
    def setWindowFilePath(self, _q_p): pass
    def saveGeometry(self): return QByteArray(repr([*(self._q_size or (0, 0))]).encode())
    def restoreGeometry(self, _q_g): return True

    # size and place
    def _q_ask_geo(self):
        """[x, y, w, h] on the page (None: not on show)."""
        if self._q_id in _mounted and self.isVisible():
            return bridge.ask("geo", self._q_id)
        return None
    def _q_wh(self):
        if self._q_min[0] == self._q_max[0] and self._q_min[1] == self._q_max[1]:
            return self._q_min
        if self._q_geo is not None:
            return self._q_geo
        g = self._q_ask_geo()
        if g:
            self._q_geo = [round(g[2]), round(g[3])]
            if not self._q_watch:
                self._q_watch = True
                self._q_dirt()
            return self._q_geo
        if self._q_size:
            return self._q_size
        return (max(self._q_min[0], 100), max(self._q_min[1], 30)) if self._q_par else (640, 480)
    def width(self): return self._q_wh()[0]
    def height(self): return self._q_wh()[1]
    def size(self): return QSize(*self._q_wh())
    def rect(self): return QRect(0, 0, *self._q_wh())
    contentsRect = rect
    def frameSize(self): return self.size()
    def _q_xy(self): g = self._q_ask_geo(); return (round(g[4]), round(g[5])) if g else (0, 0)
    def x(self): return self._q_xy()[0]
    def y(self): return self._q_xy()[1]
    def pos(self): return QPoint(*self._q_xy())
    def geometry(self): return QRect(*self._q_xy(), *self._q_wh())
    normalGeometry = frameGeometry = geometry
    def mapToGlobal(self, p): g = self._q_ask_geo() or (0, 0); return type(p)(p.x() + round(g[0]), p.y() + round(g[1]))
    def mapFromGlobal(self, p): g = self._q_ask_geo() or (0, 0); return type(p)(p.x() - round(g[0]), p.y() - round(g[1]))
    def mapTo(self, w, p): return w.mapFromGlobal(self.mapToGlobal(p))
    def mapFrom(self, w, p): return self.mapFromGlobal(w.mapToGlobal(p))
    def resize(self, *a):
        self._q_size = [a[0].width(), a[0].height()] if len(a) == 1 else [int(a[0]), int(a[1])]
        if self.isWindow():
            self._q_win()
        elif self._q_pos is not None:
            self._q_geo = list(self._q_size); self._q_par._q_dirt()
    def move(self, *a):
        self._q_pos = [a[0].x(), a[0].y()] if len(a) == 1 else [int(a[0]), int(a[1])]
        if self.isWindow():
            self._q_win()
        elif isinstance(self._q_par, QWidget):
            self._q_par._q_dirt()
    def setGeometry(self, *a):
        x, y, w, h = a[0].getRect() if len(a) == 1 else a
        if self._q_pos == [int(x), int(y)] and self._q_size == [int(w), int(h)]:
            return
        self._q_pos, self._q_size, self._q_geo = [int(x), int(y)], [int(w), int(h)], [int(w), int(h)]
        if self.isWindow():
            self._q_win()
        elif isinstance(self._q_par, QWidget):
            self._q_par._q_dirt()
            self.update()
    def adjustSize(self):
        self._q_size = None
        if self.isWindow():
            self._q_geo = None
            self._q_win()
        elif self._q_pos is not None:
            s = self.sizeHint()
            self.resize(s)
    _q_marks, _q_used, _q_again = None, False, False
    _q_unsure = False  # it asked for the size of a child while the page could not tell: placed again when shown
    _q_known = None  # its size hint when the page was asked last: valid also while it is hidden, as in Qt
    def sizeHint(self):
        if QWidget._q_marks is self:
            self._q_used = True
            return QSize(-1001, -1002)
        if self._q_hint:
            return QSize(*self._q_hint)
        g = bridge.ask("hint", self._q_id) if self._q_id in _mounted and self.isVisible() else None
        if g:
            self._q_known = g
        elif self._q_pos is not None:  # (placed by hand, by this size)
            g = self._q_known
        if not g and isinstance(self._q_par, QWidget):
            self._q_par._q_unsure = True
        return QSize(*map(math.ceil, g)) if g else QSize(max(self._q_min[0], 0), max(self._q_min[1], 0)) if any(self._q_min) else QSize(-1, -1)
    def minimumSizeHint(self): return self.sizeHint()
    def heightForWidth(self, w):
        g = bridge.ask("hfw", self._q_id, w) if self._q_id in _mounted and self.isVisible() else None
        return math.ceil(g) if g else -1
    def hasHeightForWidth(self): return self._q_lay is not None or isinstance(self, QLabel)
    def _q_lim(self): self._q_dirt()
    def setMinimumWidth(self, w): self._q_min = [int(w), self._q_min[1]]; self._q_lim()
    def setMinimumHeight(self, h): self._q_min = [self._q_min[0], int(h)]; self._q_lim()
    def setMaximumWidth(self, w): self._q_max = [int(w), self._q_max[1]]; self._q_lim()
    def setMaximumHeight(self, h): self._q_max = [self._q_max[0], int(h)]; self._q_lim()
    def setMinimumSize(self, *a): self._q_min = [a[0].width(), a[0].height()] if len(a) == 1 else [int(v) for v in a]; self._q_lim()
    def setMaximumSize(self, *a): self._q_max = [a[0].width(), a[0].height()] if len(a) == 1 else [int(v) for v in a]; self._q_lim()
    def setFixedSize(self, *a): self.setMinimumSize(*a); self._q_max = list(self._q_min); self._q_lim()
    def setFixedWidth(self, w): self._q_min, self._q_max = [int(w), self._q_min[1]], [int(w), self._q_max[1]]; self._q_lim()
    def setFixedHeight(self, h): self._q_min, self._q_max = [self._q_min[0], int(h)], [self._q_max[0], int(h)]; self._q_lim()
    def minimumWidth(self): return self._q_min[0]
    def minimumHeight(self): return self._q_min[1]
    def maximumWidth(self): return self._q_max[0]
    def maximumHeight(self): return self._q_max[1]
    def minimumSize(self): return QSize(*self._q_min)
    def maximumSize(self): return QSize(*self._q_max)
    def setBaseSize(self, *_q_a): pass
    def setSizePolicy(self, *a):
        self._q_policy = a[0] if len(a) == 1 else QSizePolicy(*a)
        self._q_dirt()
    def sizePolicy(self):
        p = QSizePolicy(self._q_policy.h, self._q_policy.v)
        p.hs, p.vs, p.keep = self._q_policy.hs, self._q_policy.vs, self._q_policy.keep
        return p
    def updateGeometry(self): self._q_dirt()
    def setContentsMargins(self, *a): self._q_cm = a if len(a) == 4 else a[0].v; self._q_dirt()
    def contentsMargins(self): return QtCore.QMargins(*getattr(self, "_q_cm", (0,) * 4))

    # looks
    def setStyleSheet(self, css):
        if css != self._q_css:
            self._q_css = css
            if self._q_id in _mounted:
                bridge.send("css", self._q_id, qss.convert(css, self._q_id))
    def styleSheet(self): return self._q_css
    def setObjectName(self, n): super().setObjectName(n); self._q_dirt()
    def setProperty(self, n, v): super().setProperty(n, v); self._q_dirt(); return False
    def style(self): return _q_style
    def setStyle(self, _q_s): pass
    def ensurePolished(self): pass
    def setPalette(self, p): self._q_pal = QPalette(p); self.update(); self._q_dirt()
    def palette(self):
        w = self
        while w is not None:
            if getattr(w, "_q_pal", None) is not None:
                return QPalette(w._q_pal)
            w = w._q_par
        return QPalette(QGuiApplication._q_palette)
    def foregroundRole(self): return QPalette.ColorRole.WindowText
    def backgroundRole(self): return QPalette.ColorRole.Window
    def setForegroundRole(self, _q_r): pass
    setBackgroundRole = setForegroundRole
    def setAutoFillBackground(self, on): self._q_fill = bool(on); self._q_dirt()
    def setFont(self, f): self._q_font_ = QFont(f); self._q_dirt(); self.update()
    def font(self):
        w = self
        while w is not None:
            if getattr(w, "_q_font_", None) is not None:
                return QFont(w._q_font_)
            w = w._q_par
        return QFont(QGuiApplication._q_font)
    def fontMetrics(self): return QFontMetrics(qss.font_of(self))
    def setCursor(self, c): c = int(c.s if isinstance(c, QCursor) else c); self._q_cur != c and (setattr(self, "_q_cur", c), self._q_dirt())
    def unsetCursor(self): self._q_cur = None; self._q_dirt()
    def cursor(self): return QCursor(self._q_cur or 0)
    def setGraphicsEffect(self, e): self._q_opac = getattr(e, "o", 1.0); self._q_dirt()
    def devicePixelRatio(self): return bridge.dpr
    devicePixelRatioF = devicePixelRatio
    def logicalDpiX(self): return 96
    logicalDpiY = physicalDpiX = physicalDpiY = logicalDpiX
    def setAttribute(self, a, on=True): self._q_attrs.add(a) if on else self._q_attrs.discard(a); a == Qt.WidgetAttribute.WA_TransparentForMouseEvents and self._q_dirt()
    def testAttribute(self, a): return a in self._q_attrs
    def setLocale(self, l): self._q_loc = l
    def locale(self): return getattr(self, "_q_loc", None) or QtCore.QLocale(name=QtCore._q_system_locale)
    def setLayoutDirection(self, _q_d): pass
    def layoutDirection(self): return Qt.LayoutDirection.LeftToRight
    def setToolTip(self, t):
        if t != self._q_tip_:
            self._q_tip_ = t
            self._q_dirt()
    def toolTip(self): return self._q_tip_
    def setToolTipDuration(self, _q_d): pass
    def setStatusTip(self, _q_t): pass
    def setWhatsThis(self, _q_t): pass
    def setAccessibleName(self, n): self._q_aria = n; self._q_dirt()
    def setAccessibleDescription(self, _q_n): pass
    def accessibleName(self): return getattr(self, "_q_aria", "")

    # enabled, focus, mouse
    def setEnabled(self, on):
        if bool(on) != self._q_en:
            self._q_en = bool(on)
            self._q_dirt()
            _q_changed_state(self)
    def setDisabled(self, on): self.setEnabled(not on)
    def isEnabled(self):
        w = self
        while w is not None:
            if isinstance(w, QWidget) and not w._q_en:
                return False
            if isinstance(w, QWidget) and w.isWindow():
                break
            w = w._q_par
        return True
    def isEnabledTo(self, _q_w): return self._q_en
    def setFocusPolicy(self, p): self._q_focus_pol = int(p); self._q_dirt()
    def focusPolicy(self): return Qt.FocusPolicy(self._q_focus_pol)
    def setFocus(self, *_q_a):
        if self.isVisible():
            self._q_mount()
            bridge.send("focus", self._q_id)
        else:
            self._q_want_focus = True
        _q_focus_to(self, Qt.FocusReason.OtherFocusReason)
    def clearFocus(self): bridge.send("blur", self._q_id); QApplication._q_focus is self and _q_focus_to(None, 7)
    def hasFocus(self): return QApplication._q_focus is self or (QApplication._q_focus is not None and getattr(self, "_q_edit", None) is QApplication._q_focus)
    def setFocusProxy(self, w): self._q_proxy = w
    def focusProxy(self): return getattr(self, "_q_proxy", None)
    def focusWidget(self): return QApplication._q_focus
    def nextInFocusChain(self): return None
    @staticmethod
    def setTabOrder(*_q_a): pass  # (the page: Tab in the order shown)
    def setMouseTracking(self, on): self._q_tracking = bool(on); self._q_dirt()
    def hasMouseTracking(self): return self._q_tracking
    def underMouse(self):
        w = QApplication._q_under
        while w is not None:
            if w is self:
                return True
            w = w._q_par
        return False
    def grabMouse(self): pass
    def releaseMouse(self): pass
    def grabKeyboard(self): pass
    def releaseKeyboard(self): pass
    def setAcceptDrops(self, _q_on): pass
    def setContextMenuPolicy(self, p): self._q_ctxmenu = int(p); self._q_dirt()
    def grab(self, *_q_a): return QPixmap(1, 1)
    def addAction(self, *a):
        act = a[0] if isinstance(a[0], QAction) else QAction(*[v for v in a if isinstance(v, (str, QIcon))], self)
        for v in a:
            if callable(v) and not isinstance(v, (QAction, QIcon)):
                act.triggered.connect(v)
        self._q_acts.append(act)
        act.__dict__.setdefault("_hosts", []).append(self)
        self._q_dirt()
        return act
    def addActions(self, acts): [self.addAction(a) for a in acts]
    def insertAction(self, before, a):
        self.addAction(a)
        if before in self._q_acts:
            self._q_acts.remove(a); self._q_acts.insert(self._q_acts.index(before), a)
    def removeAction(self, a): a in self._q_acts and self._q_acts.remove(a); self._q_dirt()
    def actions(self): return list(self._q_acts)
    def addSeparator(self): a = QAction(self); a._q_sep = True; return self.addAction(a)
    def setUpdatesEnabled(self, _q_on): pass
    def updatesEnabled(self): return True

    # events (the page sends those somebody listens to)
    def event(self, e):
        h = _HANDLERS.get(e._q_type)
        if h is None:
            return False
        getattr(self, h)(e)
        return e._q_accepted
    def _q_nothing(self, _e): pass
    def _q_pass(self, e): e.ignore()
    enterEvent = leaveEvent = resizeEvent = moveEvent = showEvent = hideEvent = paintEvent = changeEvent = focusInEvent = focusOutEvent = closeEvent = actionEvent = _q_nothing
    mousePressEvent = mouseReleaseEvent = mouseMoveEvent = mouseDoubleClickEvent = wheelEvent = keyPressEvent = keyReleaseEvent = contextMenuEvent = dragEnterEvent = dropEvent = _q_pass
    def _q_events_changed(self): self._q_dirt()
    def _q_evflags(self):
        c, f = type(self), self._q_filters
        own = lambda *n: any(_q_own(c, k) for k in n)
        ev = own("event")
        s = ""
        if f or own("enterEvent", "leaveEvent"): s += "e"
        if f or ev or own("mousePressEvent", "mouseReleaseEvent"): s += "m"
        if own("mouseMoveEvent"): s += "M" if self._q_tracking else "D"  # D: only with a button down
        if f or own("mouseDoubleClickEvent"): s += "d"
        if own("wheelEvent") and not isinstance(self, (QComboBox, QAbstractSpinBox, QTextEdit)): s += "w"
        if f or own("keyPressEvent", "keyReleaseEvent"): s += "k"
        if f or own("focusInEvent", "focusOutEvent"): s += "f"
        if ev: s += "t"  # its tooltip depends on the place
        if self._q_watch or f or own("resizeEvent", "paintEvent") or self._q_lay is not None and _q_own(type(self._q_lay), "setGeometry"): s += "r"
        return s

    # painting
    def update(self, *_q_a):
        self._q_repaint = True
        self._q_dirt()
    def repaint(self, *_q_a): self.update(); flush()
    def _q_painted_now(self):
        if not _q_own(type(self), "paintEvent"):
            return
        w, h = self._q_wh_known()
        if w <= 0 or h <= 0:
            if getattr(self, "_q_painted", None):  # (made invisible by a width of 0: its last picture goes)
                self._q_painted = []
                bridge.send("paint", self._q_id, [])
            return
        self._q_repaint = False
        self._q_painted = []
        self._q_std = False
        try:
            self.paintEvent(QPaintEvent(QRect(0, 0, w, h)))
        except Exception:  # (as in Qt: reported, the program goes on)
            sys.excepthook(*sys.exc_info())
        bridge.send("paint", self._q_id, self._q_painted)
    def _q_wh_known(self):
        if self._q_geo is not None:
            return self._q_geo
        return self._q_min if self._q_min[0] == self._q_max[0] and self._q_min[1] == self._q_max[1] else (0, 0)
    def initPainter(self, _q_p): pass
    def initStyleOption(self, _q_o): pass

    # to the page
    def _q_dirt(self):
        if self._q_id and not self._q_deleted:
            _dirty[self] = None
    def _q_mount(self):
        if not self._q_id:
            self._q_id = next(QtCore._q_ids)
            _mounted[self._q_id] = self
            QtCore._q_registry[self._q_id] = self
            bridge.send("new", self._q_id, self._q_kind, " ".join(_q_classes(type(self))))
            if self._q_css:
                bridge.send("css", self._q_id, qss.convert(self._q_css, self._q_id))
            self._q_repaint = True
            self._q_sync()
        return self._q_id
    def _q_spec(self):
        m, s = self._q_min, {}
        s["n"] = self._q_name
        s["q"] = {k: ("true" if v is True else "false" if v is False else v) for k, v in self._q_props.items() if isinstance(v, (str, bool, int))}
        s["d"] = int(not self._q_en)
        s["tip"] = self._q_tip_
        s["sz"] = [*m, *(v if v < QWIDGETSIZE_MAX else -1 for v in self._q_max)]
        p = self._q_policy
        s["po"] = [int(p.h), int(p.v), p.hs, p.vs]
        s["cur"] = self._q_cur
        s["ev"] = self._q_evflags()
        s["font"] = self._q_font_.css() if self._q_font_ is not None else None
        s["fp"] = self._q_focus_pol
        s["ctx"] = self._q_ctxmenu
        s["pal"] = {r: self._q_pal.color(QPalette.ColorRole[r]).css() for r in ("Window", "WindowText", "Base", "Text")} if self._q_pal is not None and not _q_own(type(self), "paintEvent") else None
        s["glass"] = int(Qt.WidgetAttribute.WA_TransparentForMouseEvents in self._q_attrs)
        s["fill"] = int(getattr(self, "_q_fill", False))
        s["op"] = self._q_opac
        s["aria"] = getattr(self, "_q_aria", "")
        s["cm"] = getattr(self, "_q_cm", None)
        if _q_own(type(self), "sizeHint"):
            s["sh"] = self._q_probe("sizeHint")
        else:
            s["sh"] = self._q_hint
        s["mi"] = self._q_probe("minimumSizeHint") if _q_own(type(self), "minimumSizeHint") else None
        s["lay"] = self._q_lay._q_spec() if self._q_lay is not None else None
        s["abs"] = self._q_abs()
        return s
    def _q_probe(self, name):
        """A size the program's class gives itself; what it takes over from Qt stays a mark for the page (always up to date there)."""
        QWidget._q_marks, self._q_used = self, False
        try:
            h = getattr(type(self), name)(self)
        finally:
            QWidget._q_marks = None
        h = [h.width(), h.height()]
        if self._q_used and h[1] >= 0 and (h[1] != self._q_min[1] or not h[1]):  # (it compares with it: the true height)
            h[1] = getattr(type(self), name)(self).height()
            self._q_again = True
        if any(-1100 < v < 0 and v not in (-1001, -1002) for v in h):  # (it calculates with it)
            h = getattr(type(self), name)(self)
            h = [h.width(), h.height()]
        return h
    def _q_abs(self):
        """Children placed by hand, over the layout."""
        inside = _q_laid(self._q_lay) if self._q_lay is not None else set()
        inside |= self._q_placed()
        return [[c._q_mount(), *(c._q_pos or (0, 0)), *(c._q_size or (-1, -1))] for c in self._q_children
                if isinstance(c, QWidget) and not c._q_hid and not c.isWindow() and c not in inside]
    def _q_placed(self): return set()
    def _q_sync(self):
        _dirty.pop(self, None)
        late = isinstance(self, QTabBar)  # (it paints where the page put its tabs)
        if not late and getattr(self, "_q_repaint", False):
            self._q_painted_now()
        s = self._q_spec()
        old, self._q_sent = self._q_sent, s
        d = {k: v for k, v in s.items() if old.get(k, _none) != v}
        if d:
            bridge.send("set", self._q_id, d)
            if not d.keys() <= _NO_SIZE:
                _q_sizes_changed(self)
                if self._q_again and d.keys() - {"sh", "mi"}: self._q_dirt()  # (its natural size is known to the page only now)
        if late and getattr(self, "_q_repaint", False):
            self._q_painted_now()
        if getattr(self, "_q_want_focus", False):
            self._q_want_focus = False
            bridge.send("focus", self._q_id)
    def _q_drop(self):
        for c in list(self._q_children):
            c._q_drop()
        if self._q_deleted:
            return
        self._q_deleted = True
        if isinstance(self._q_par, QWidget):
            if self._q_par._q_lay is not None:
                self._q_par._q_lay._q_forget(self)
            self._q_par._q_dirt()
        if self in _windows:
            _windows.remove(self)
        if self._q_id:
            _mounted.pop(self._q_id, None)
            QtCore._q_registry.pop(self._q_id, None)
            bridge.send("del", self._q_id)
    def _q_on(self, kind, data):
        """An event of the page that belongs to this kind of widget."""


_none = object()
_qwindow = QWindow()
_class_names: dict = {}
_HANDLERS = {getattr(QEvent.Type, a): b for a, b in dict(
    Enter="enterEvent", Leave="leaveEvent", Resize="resizeEvent", Move="moveEvent", Show="showEvent", Hide="hideEvent", Paint="paintEvent", FocusIn="focusInEvent", FocusOut="focusOutEvent", Close="closeEvent",
    MouseButtonPress="mousePressEvent", MouseButtonRelease="mouseReleaseEvent", MouseMove="mouseMoveEvent", MouseButtonDblClick="mouseDoubleClickEvent", Wheel="wheelEvent", KeyPress="keyPressEvent",
    KeyRelease="keyReleaseEvent", ContextMenu="contextMenuEvent", FontChange="changeEvent", StyleChange="changeEvent", PaletteChange="changeEvent", EnabledChange="changeEvent").items()}


def _q_classes(cls):
    v = _class_names.get(cls)
    if v is None:
        v = _class_names[cls] = [c.__name__ for c in cls.__mro__ if issubclass(c, QWidget)]
    return v


def _q_laid(l):
    out = set()
    for i in range(l.count()):
        it = l.itemAt(i)
        if it is None:
            continue
        if it.widget() is not None:
            out.add(it.widget())
        elif it.layout() is not None:
            out |= _q_laid(it.layout())
    return out


def _q_vis(w, on):
    """The subtree of ``w`` came on show or went off it: its show and hide events."""
    if w._q_late and on:
        w._q_late = False
        _dirty[w] = None
    if w._q_unsure and on:
        w._q_unsure = False
        if _q_own(type(w), "resizeEvent"):
            _q_ask_soon(w, True)
    app = QCoreApplication._q_inst
    if (app is not None and app._q_filters) or w._q_filters or _q_own(type(w), "showEvent" if on else "hideEvent"):
        deliver(w, QtGui.QShowEvent() if on else QtGui.QHideEvent())
    for c in list(w._q_children):
        if isinstance(c, QWidget) and not c._q_hid and not c.isWindow():
            _q_vis(c, on)


def _q_changed_state(w):
    if _q_own(type(w), "changeEvent"):
        deliver(w, QEvent(QEvent.Type.EnabledChange))
    if _q_own(type(w), "paintEvent"):
        w.update()
    for c in w._q_children:
        if isinstance(c, QWidget):
            _q_changed_state(c)


def _q_focus_to(w, reason):
    old = QApplication._q_focus
    if old is w:
        return
    QApplication._q_focus = w
    if old is not None and not old._q_deleted:
        deliver(old, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason(reason)))
        old._q_focus_out()
    if w is not None:
        deliver(w, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason(reason)))
    if QApplication._q_inst is not None:
        QApplication._q_inst.focusChanged.emit(old, w)


QWidget._q_focus_out = lambda self: None


# ------------------------------------------------------------------ application
class QStyleClass:
    pass


@enums
class QStyle(QObject):
    _q_std = {"SP_FileIcon": '<path d="M4 1h8l4 4v14H4z" fill="#fff" stroke="#7a8699"/><path d="M12 1v4h4" fill="#dfe5ee" stroke="#7a8699"/>',
            "SP_DialogOpenButton": '<path d="M1 4h6l2 2h8v2H4L1 16z" fill="#e3a63a" stroke="#a8761c"/><path d="M4 8h15l-3 9H1z" fill="#ffd57a" stroke="#a8761c"/>',
            "SP_DialogSaveButton": '<path d="M2 2h14l2 2v14H2z" fill="#3f74b5" stroke="#28507f"/><path d="M6 2h8v6H6z" fill="#e8eef6"/><path d="M11 3h2v4h-2z" fill="#3f74b5"/><path d="M5 11h10v7H5z" fill="#fff"/>',
            "SP_MessageBoxWarning": '<path d="M10 2 19 18H1z" fill="#f5b52e" stroke="#b97f0a"/><path d="M9 7h2v6H9zM9 14.5h2v2H9z" fill="#3a2a00"/>',
            "SP_MessageBoxCritical": '<circle cx="10" cy="10" r="9" fill="#d8392f"/><path d="M6 6l8 8M14 6l-8 8" stroke="#fff" stroke-width="2"/>',
            "SP_MessageBoxInformation": '<circle cx="10" cy="10" r="9" fill="#2f7fd8"/><path d="M9 9h2v6H9zM9 5h2v2H9z" fill="#fff"/>',
            "SP_MessageBoxQuestion": '<circle cx="10" cy="10" r="9" fill="#2f7fd8"/><text x="10" y="15" font-size="13" font-weight="bold" fill="#fff" text-anchor="middle" font-family="Segoe UI,sans-serif">?</text>'}
    def standardIcon(self, k, *_q_a):
        body = self._q_std.get(QStyle.StandardPixmap(k).name, '<circle cx="10" cy="10" r="6" fill="#8a94a6"/>')
        p = QPixmap()
        p.loadFromData(f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 20 20">{body}</svg>'.encode())
        return QIcon(p)
    def standardPixmap(self, k, *_q_a): return self.standardIcon(k).pixmap(32, 32)
    def pixelMetric(self, m, *_q_a): return {"PM_ScrollBarExtent": 10, "PM_SliderLength": 14, "PM_SliderThickness": 15, "PM_SmallIconSize": 16, "PM_IndicatorWidth": 14}.get(QStyle.PixelMetric(m).name, 6)
    def unpolish(self, _q_w): pass
    def polish(self, w): isinstance(w, QWidget) and w._q_dirt()
    def styleHint(self, *_q_a): return 0
    def subControlRect(self, _q_c, opt, sub, w=None):
        r = w.rect() if w is not None else QRect()
        if isinstance(opt, QStyleOptionSlider):
            if sub == QStyle.SubControl.SC_SliderHandle:
                x = QStyle.sliderPositionFromValue(w._q_lo, w._q_hi, w._q_v, r.width() - 14)
                return QRect(x, r.height() // 2 - 8, 14, 16)
            return QRect(0, 0, r.width(), r.height())
        return r
    def drawControl(self, *_q_a): pass
    drawComplexControl = drawPrimitive = drawControl
    def name(self): return "fusion"
    @staticmethod
    def sliderPositionFromValue(lo, hi, v, span, upside=False):
        k = (v - lo) / (hi - lo) if hi > lo else 0
        return round((1 - k if upside else k) * span)
    @staticmethod
    def sliderValueFromPosition(lo, hi, p, span, upside=False): return round(lo + (hi - lo) * min(max(p / max(span, 1), 0), 1))


_q_style = QStyle()


class QStyleFactory:
    @staticmethod
    def create(_q_n): return _q_style
    @staticmethod
    def keys(): return ["Fusion"]


class QStyleOption:
    def initFrom(self, w): self.rect = w.rect()


class QStyleOptionSlider(QStyleOption): pass


class QStyleOptionComboBox(QStyleOption):
    currentText, currentIcon, iconSize = "", QIcon(), QSize(16, 16)


QStyleOptionButton = QStyleOptionTab = QStyleOptionViewItem = QStyleOptionFrame = QStyleOption


class QStylePainter(QPainter):
    def drawControl(self, el, opt):
        if el == QStyle.ControlElement.CE_ComboBoxLabel:
            self.dev._q_shown_text = opt.currentText
    def drawComplexControl(self, *_q_a): pass
    drawPrimitive = drawComplexControl


@enums
class QApplication(QGuiApplication):
    focusChanged = Signal(object, object)
    _q_focus = None
    _q_under = None
    _q_sheet = ""
    def __init__(self, *_q_a):
        super().__init__()
        self._q_style = _q_style
    @staticmethod
    def setStyleSheet(css):
        QApplication._q_sheet = css
        qss.app_sheet = css
        qss._q_fonts.clear()
        bridge.send("css", 0, qss.convert(css, 0), qss.theme_vars(QGuiApplication._q_palette))
        for w in list(_mounted.values()):
            if _q_own(type(w), "paintEvent"):
                w.update()
        for w in list(_mounted.values()):
            if _q_own(type(w), "changeEvent"):
                deliver(w, QEvent(QEvent.Type.StyleChange))
    @staticmethod
    def styleSheet(): return QApplication._q_sheet
    @staticmethod
    def setStyle(_q_s): return _q_style
    @staticmethod
    def style(): return _q_style
    @staticmethod
    def setPalette(p, *_q_a):
        QGuiApplication._q_palette = QPalette(p)
        for w in list(_mounted.values()):
            if _q_own(type(w), "paintEvent"):
                w.update()
            if _q_own(type(w), "changeEvent"):
                deliver(w, QEvent(QEvent.Type.PaletteChange))
    @staticmethod
    def palette(*_q_a): return QPalette(QGuiApplication._q_palette)
    @staticmethod
    def setFont(f, *_q_a):
        QGuiApplication._q_font = QFont(f)
        if QApplication._q_sheet: QApplication.setStyleSheet(QApplication._q_sheet)  # (the page gets the font with the sheet)
    @staticmethod
    def font(*_q_a): return QFont(QGuiApplication._q_font)
    @staticmethod
    def fontMetrics(): return QFontMetrics(QGuiApplication._q_font)
    @staticmethod
    def allWidgets():
        out = []
        def walk(w):
            out.append(w)
            for c in w._q_children:
                if isinstance(c, QWidget): walk(c)
        for w in _windows: walk(w)
        return out
    @staticmethod
    def topLevelWidgets(): return list(_windows)
    @staticmethod
    def activeWindow(): return next((w for w in reversed(_windows) if (w._q_flags & 0xff) != 9), None)
    @staticmethod
    def activeModalWidget(): return next((w for w in reversed(_windows) if getattr(w, "_q_modal", False)), None)
    @staticmethod
    def activePopupWidget(): return next((w for w in reversed(_windows) if (w._q_flags & 0xff) == 9), None)
    @staticmethod
    def focusWidget(): return QApplication._q_focus
    @staticmethod
    def widgetAt(*_q_a): return QApplication._q_under
    topLevelAt = widgetAt
    @staticmethod
    def setQuitOnLastWindowClosed(_q_on): pass
    @staticmethod
    def beep(): pass
    @staticmethod
    def doubleClickInterval(): return 400
    @staticmethod
    def alert(*_q_a): pass
    @staticmethod
    def closeAllWindows(): [w.close() for w in list(_windows)]


class QToolTip:
    @staticmethod
    def showText(p, text, w=None, *_q_a): bridge.send("tip", p.x(), p.y(), text, w._q_id if w is not None else 0)
    @staticmethod
    def hideText(): bridge.send("tip", 0, 0, "", 0)
    @staticmethod
    def isVisible(): return False
    @staticmethod
    def setFont(_q_f): pass
    @staticmethod
    def setPalette(_q_p): pass


# ------------------------------------------------------------------ frames, labels
@enums
class QFrame(QWidget):
    _q_shape = 0
    def setFrameShape(self, s): self._q_shape = int(s); self._q_dirt()
    def frameShape(self): return QFrame.Shape(self._q_shape)
    def setFrameShadow(self, _q_s): pass
    def setFrameStyle(self, s): self.setFrameShape(int(s) & 15)
    def setLineWidth(self, _q_w): pass
    def setMidLineWidth(self, _q_w): pass
    def frameWidth(self): return 1 if self._q_shape else 0
    def _q_spec(self): return super()._q_spec() | {"fr": self._q_shape}


def _q_index_sizes(t):
    """Qt draws an index at 2/3 of the font size it is given."""
    return re.sub(r"(<su[bp] style='[^']*font-size: ?)([\d.]+)px", lambda m: f"{m[1]}{float(m[2]) * 2 / 3:.1f}px", t)


class QLabel(QFrame):
    linkActivated = Signal(str)
    linkHovered = Signal(str)
    _q_kind = "label"
    def __init__(self, *a, **kw):
        self._q_t, self._q_pm, self._q_al, self._q_wrap, self._q_fmt, self._q_ind, self._q_mg, self._q_int, self._q_buddy, self._q_ext = "", None, 0x81, False, 2, -1, 0, 0, None, False
        par = None
        for v in a:
            if isinstance(v, str): self._q_t = v
            elif isinstance(v, QWidget): par = v
        super().__init__(par, **kw)
    def setText(self, t):
        t = str(t)
        if t != self._q_t or self._q_pm is not None:
            self._q_t, self._q_pm = t, None
            self._q_dirt()
    def text(self): return self._q_t
    def clear(self): self.setText("")
    def setNum(self, n): self.setText(str(n))
    def setPixmap(self, p): self._q_pm = QPixmap(p); self._q_t = ""; self._q_dirt()
    def pixmap(self): return self._q_pm or QPixmap()
    def setAlignment(self, a): self._q_al = int(a); self._q_dirt()
    def alignment(self): return Qt.AlignmentFlag(self._q_al)
    def setWordWrap(self, on): self._q_wrap = bool(on); self._q_dirt()
    def wordWrap(self): return self._q_wrap
    def setTextFormat(self, f): self._q_fmt = int(f); self._q_dirt()
    def textFormat(self): return Qt.TextFormat(self._q_fmt)
    def setIndent(self, i): self._q_ind = i; self._q_dirt()
    def indent(self): return self._q_ind
    def setMargin(self, m): self._q_mg = m; self._q_dirt()
    def margin(self): return self._q_mg
    def setTextInteractionFlags(self, f): self._q_int = int(f); self._q_dirt()
    def textInteractionFlags(self): return Qt.TextInteractionFlag(self._q_int)
    def setOpenExternalLinks(self, on): self._q_ext = bool(on)
    def setBuddy(self, w): self._q_buddy = w
    def setScaledContents(self, _q_on): pass
    def selectedText(self): return ""
    def hasSelectedText(self): return False
    def _q_rich(self): return self._q_fmt == 1 or self._q_fmt == 2 and bool(re.search(r"<(\w+)[^>]*>|&\w+;", self._q_t))
    def sizeHint(self):
        if QWidget._q_marks is self:
            self._q_used = True
            return QSize(-1001, -1002)
        if self._q_pm is not None:
            return QSize(round(self._q_pm.width() / self._q_pm._q_dpr), round(self._q_pm.height() / self._q_pm._q_dpr))
        fm = self.fontMetrics()
        t = re.sub(r"<br ?/?>", "\n", self._q_t) if self._q_rich() else self._q_t
        t = _q_html.unescape(re.sub(r"<[^>]+>", "", t)) if self._q_rich() else t
        ls = t.split("\n")
        return QSize(max(math.ceil(fm.horizontalAdvance(l)) for l in ls) + 2 * self._q_mg, fm.height() * len(ls))
    def minimumSizeHint(self): return self.sizeHint()
    def _q_spec(self):
        s = super()._q_spec() | {"t": _q_index_sizes(self._q_t) if self._q_rich() else self._q_t, "rich": int(self._q_rich()), "al": self._q_al, "wrap": int(self._q_wrap), "ind": self._q_ind, "mg": self._q_mg, "sel": self._q_int & 3}
        if self._q_pm is not None:
            s["pm"] = [self._q_pm._q_ref(), self._q_pm.width() / self._q_pm._q_dpr, self._q_pm.height() / self._q_pm._q_dpr] if not self._q_pm.isNull() else None
        else:
            s["pm"] = None
        if not _q_own(type(self), "sizeHint"):
            s["sh"] = None
        return s
    def _q_on(self, k, d):
        if k == "link":
            if self._q_ext and re.match(r"^(https?|mailto):", d):
                QtGui.QDesktopServices.openUrl(QUrl(d))
            else:
                self.linkActivated.emit(d)


class QGroupBox(QWidget):
    toggled = Signal(bool)
    clicked = Signal(bool)
    _q_kind = "group"
    def __init__(self, *a, **kw):
        self._q_t, self._q_ck, self._q_on_ = next((v for v in a if isinstance(v, str)), ""), False, True
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
    def setTitle(self, t): self._q_t = t; self._q_dirt()
    def title(self): return self._q_t
    def setFlat(self, _q_on): pass
    def setAlignment(self, _q_a): pass
    def setCheckable(self, on): self._q_ck = on; self._q_dirt()
    def isCheckable(self): return self._q_ck
    def setChecked(self, on):
        if bool(on) != self._q_on_:
            self._q_on_ = bool(on); self._q_dirt(); self.toggled.emit(self._q_on_)
    def isChecked(self): return self._q_on_
    def _q_spec(self): return super()._q_spec() | {"t": self._q_t.replace("&&", "\0").replace("&", "").replace("\0", "&"), "ck": int(self._q_ck), "on": int(self._q_on_), "own": int(_q_own(type(self), "paintEvent"))}
    def _q_on(self, k, d):
        if k == "click": self.setChecked(not self._q_on_)


# ------------------------------------------------------------------ buttons
@enums
class QAbstractButton(QWidget):
    clicked = Signal(bool)
    pressed = Signal()
    released = Signal()
    toggled = Signal(bool)
    _q_kind = "button"
    _q_pol = (_q_P.Minimum, _q_P.Fixed)
    _q_std = True  # Qt's own picture is wanted (False: the program's class paints all of it)
    def paintEvent(self, _q_e): self._q_std = True
    _q_able = False
    def __init__(self, *a, **kw):
        self._q_t, self._q_ic, self._q_is, self._q_ck, self._q_v, self._q_grp, self._q_ex, self._q_key, self._q_down = "", None, None, self._q_able, False, None, False, None, False
        par = None
        for v in a:
            if isinstance(v, str): self._q_t = v
            elif isinstance(v, QIcon): self._q_ic = v
            elif isinstance(v, QWidget): par = v
        super().__init__(par, **kw)
        self._q_focus_pol = 11
    def setText(self, t):
        if t != self._q_t: self._q_t = str(t); self._q_dirt()
    def text(self): return self._q_t
    def setIcon(self, i): self._q_ic = i; self._q_dirt()
    def icon(self): return self._q_ic or QIcon()
    def setIconSize(self, s): self._q_is = [s.width(), s.height()]; self._q_dirt()
    def iconSize(self): return QSize(*(self._q_is or (16, 16)))
    def setCheckable(self, on): self._q_ck = bool(on); self._q_dirt()
    def isCheckable(self): return self._q_ck
    def isChecked(self): return self._q_v
    def setChecked(self, on):
        on = bool(on)
        if not self._q_ck or on == self._q_v:
            return
        g = self._q_grp
        if not on and g is not None and g._q_excl and g.checkedButton() is self and not g._q_switching:
            return
        self._q_v = on
        self._q_dirt()
        if on:
            if g is not None and g._q_excl:
                g._q_switching = True
                try:
                    for b in g._q_btns:
                        if b is not self and b._q_v: b.setChecked(False)
                finally:
                    g._q_switching = False
            elif g is None and (self._q_ex or isinstance(self, QRadioButton)) and isinstance(self._q_par, QWidget):
                for b in self._q_par._q_children:
                    if b is not self and isinstance(b, QAbstractButton) and b._q_grp is None and b._q_v and (b._q_ex or isinstance(b, QRadioButton)): b.setChecked(False)
        if _q_own(type(self), "paintEvent"): self.update()
        self.toggled.emit(on)
        if g is not None and not g._q_blocked:
            g.buttonToggled.emit(self, on); g.idToggled.emit(g.id(self), on)
    def toggle(self): self.setChecked(not self._q_v)
    def nextCheckState(self):
        if self._q_ck:
            excl = (self._q_grp._q_excl if self._q_grp is not None else self._q_ex or isinstance(self, QRadioButton))
            self.setChecked(True if excl else not self._q_v)
    def click(self):
        if not self.isEnabled(): return
        self.pressed.emit(); self.nextCheckState(); self.released.emit()
        self.clicked.emit(self._q_v)
        if self._q_grp is not None and not self._q_deleted:
            self._q_grp.buttonClicked.emit(self); self._q_grp.idClicked.emit(self._q_grp.id(self))
    animateClick = click
    def setAutoExclusive(self, on): self._q_ex = on
    def autoExclusive(self): return self._q_ex
    def setAutoRepeat(self, _q_on): pass
    def setDown(self, on): self._q_down = on
    def isDown(self): return self._q_down
    def group(self): return self._q_grp
    def setShortcut(self, k): self._q_key = QShortcut(k, self, activated=self.click)
    def _q_spec(self):
        i = self._q_ic
        ic = None
        if i is not None and not i.isNull():
            w, h = self._q_is or (16, 16)
            p = i.pixmap(QSize(w, h), QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled)
            if not p.isNull(): ic = [p._q_ref(), w, h, p.width() / p._q_dpr, p.height() / p._q_dpr]
        return super()._q_spec() | {"t": self._q_t.replace("&&", "\0").replace("&", "").replace("\0", "&"), "ic": ic, "ck": int(self._q_ck), "on": int(self._q_v)}
    def _q_on(self, k, d):
        if k == "click":
            if d is not None and "on" in self._q_sent: self._q_sent["on"] = d  # (the page shows it already)
            self.click()
            self._q_dirt()
        elif k == "down": self.pressed.emit()
        elif k == "up": self.released.emit()


class QPushButton(QAbstractButton):
    _q_menu = None
    def setDefault(self, on): self._q_def = on; self._q_dirt()
    def isDefault(self): return getattr(self, "_q_def", False)
    def setAutoDefault(self, _q_on): pass
    def setFlat(self, on): self._q_flat = on; self._q_dirt()
    def setMenu(self, m): self._q_menu = m; m._q_anchor = self; self._q_dirt()
    def menu(self): return self._q_menu
    def showMenu(self): self._q_menu and self._q_menu._q_open_at(self)
    def click(self): self.showMenu() if self._q_menu else super().click()
    def _q_spec(self): return super()._q_spec() | {"bare": int(not self._q_std), "menu": int(self._q_menu is not None), "def": int(self.isDefault()), "flat": int(getattr(self, "_q_flat", False))}


@enums
class QToolButton(QAbstractButton):
    triggered = Signal(object)
    _q_pol = (_q_P.Fixed, _q_P.Fixed)
    def __init__(self, *a, **kw):
        self._q_sty, self._q_arrow, self._q_pop, self._q_menu, self._q_raise, self._q_act = 0, 0, 0, None, False, None
        super().__init__(*a, **kw)
        self._q_focus_pol = 1
    def setToolButtonStyle(self, s): self._q_sty = int(s); self._q_dirt()
    def toolButtonStyle(self): return Qt.ToolButtonStyle(self._q_sty)
    def setArrowType(self, a): self._q_arrow = int(a); self._q_dirt()
    def setPopupMode(self, m): self._q_pop = int(m); self._q_dirt()
    def setAutoRaise(self, on): self._q_raise = bool(on); self._q_dirt()
    def setMenu(self, m): self._q_menu = m; m._q_anchor = self; self._q_dirt()
    def menu(self): return self._q_menu
    def showMenu(self): self._q_menu and self._q_menu._q_open_at(self)
    def setDefaultAction(self, a):
        self._q_act = a; self._q_ck = a._q_ck
        def follow():
            self._q_t, self._q_ic, self._q_ck, self._q_en = a._q_text, a._q_icon, a._q_ck, a._q_en
            if self._q_v != a._q_on: self._q_v = a._q_on
            self._q_tip_ = a.toolTip(); self._q_dirt()
        a.changed.connect(follow); follow(); self.clicked.connect(a.trigger)
    def defaultAction(self): return self._q_act
    def nextCheckState(self): None if self._q_act is not None else super().nextCheckState()
    def click(self): self.showMenu() if self._q_menu is not None and self._q_pop == 2 else super().click()
    def _q_spec(self): return super()._q_spec() | {"bare": int(not self._q_std), "sty": self._q_sty, "arrow": self._q_arrow, "menu": (2 if self._q_pop == 1 else 1) if self._q_menu is not None else 0, "raise": int(self._q_raise)}
    def _q_on(self, k, d): self.showMenu() if k == "menu" else super()._q_on(k, d)


class QCheckBox(QAbstractButton):
    stateChanged = Signal(int)
    checkStateChanged = Signal(object)
    _q_kind, _q_able = "check", True
    _q_tri = False
    def setTristate(self, on=True): self._q_tri = on
    def checkState(self): return Qt.CheckState.Checked if self._q_v else Qt.CheckState.PartiallyChecked if getattr(self, "_q_part", False) else Qt.CheckState.Unchecked
    def setCheckState(self, s): self._q_part = s == Qt.CheckState.PartiallyChecked; self.setChecked(s == Qt.CheckState.Checked); self._q_dirt()
    def setChecked(self, on):
        v = self._q_v; super().setChecked(on)
        if v != self._q_v: self.stateChanged.emit(2 if self._q_v else 0); self.checkStateChanged.emit(self.checkState())
    def _q_spec(self): return super()._q_spec() | {"part": int(getattr(self, "_q_part", False))}


class QRadioButton(QAbstractButton):
    _q_kind, _q_able = "radio", True


class QButtonGroup(QObject):
    buttonClicked = Signal(object)
    idClicked = Signal(int)
    buttonToggled = Signal(object, bool)
    idToggled = Signal(int, bool)
    def __init__(self, parent=None, **kw): self._q_btns, self._q_idm, self._q_excl, self._q_switching = [], {}, True, False; super().__init__(parent, **kw)
    def addButton(self, b, id=-1):
        self._q_btns.append(b); b._q_grp = self
        self._q_idm[b] = id if id != -1 else min([*self._q_idm.values(), -1]) - 1
        if b._q_v and self._q_excl:
            for o in self._q_btns:
                if o is not b and o._q_v: self._q_switching = True; o.setChecked(False); self._q_switching = False
    def removeButton(self, b): b in self._q_btns and (self._q_btns.remove(b), self._q_idm.pop(b, None)); b._q_grp = None
    def buttons(self): return list(self._q_btns)
    def button(self, i): return next((b for b, k in self._q_idm.items() if k == i), None)
    def id(self, b): return self._q_idm.get(b, -1)
    def setId(self, b, i): self._q_idm[b] = i
    def checkedButton(self): return next((b for b in self._q_btns if b._q_v), None)
    def checkedId(self): b = self.checkedButton(); return self._q_idm[b] if b is not None else -1
    def setExclusive(self, on): self._q_excl = bool(on)
    def exclusive(self): return self._q_excl


# ------------------------------------------------------------------ input fields
@enums
class QLineEdit(QWidget):
    textChanged = Signal(str)
    textEdited = Signal(str)
    editingFinished = Signal()
    returnPressed = Signal()
    selectionChanged = Signal()
    cursorPositionChanged = Signal(int, int)
    _q_kind, _q_pol = "line", (_q_P.Expanding, _q_P.Fixed)
    def __init__(self, *a, **kw):
        self._q_t, self._q_ph, self._q_ro, self._q_echo, self._q_clr, self._q_al, self._q_val, self._q_maxl, self._q_told = next((v for v in a if isinstance(v, str)), ""), "", False, 0, False, 0, None, 32767, True
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
        self._q_focus_pol = 11
    def text(self): return self._q_t
    displayText = text
    def setText(self, t):
        t = str(t)
        if t != self._q_t:
            self._q_t = t; self._q_dirt(); self.textChanged.emit(t)
    def clear(self): self.setText("")
    def setPlaceholderText(self, t): self._q_ph = t; self._q_dirt()
    def setReadOnly(self, on): self._q_ro = bool(on); self._q_dirt()
    def isReadOnly(self): return self._q_ro
    def setEchoMode(self, m): self._q_echo = int(m); self._q_dirt()
    def setClearButtonEnabled(self, on): self._q_clr = bool(on); self._q_dirt()
    def setAlignment(self, a): self._q_al = int(a); self._q_dirt()
    def setValidator(self, v): self._q_val = v
    def setMaxLength(self, n): self._q_maxl = n
    def selectAll(self): bridge.send("select", self._q_mount()) if self.isVisible() else None
    def deselect(self): pass
    def setSelection(self, *_q_a): pass
    def setCursorPosition(self, _q_p): pass
    def cursorPosition(self): return len(self._q_t)
    def setFrame(self, _q_on): pass
    def setCompleter(self, _q_c): pass
    _q_tm = (0, 0, 0, 0)
    def setTextMargins(self, *a): self._q_tm = tuple(a) if len(a) == 4 else tuple(a[0].v); self._q_dirt(); isinstance(self._q_par, QWidget) and self._q_par._q_dirt()
    def textMargins(self): return QtCore.QMargins(*self._q_tm)
    def hasAcceptableInput(self): return True
    def insert(self, t): self.setText(self._q_t + t)
    def setInputMask(self, _q_m): pass
    def setModified(self, _q_on): pass
    def _q_spec(self): return super()._q_spec() | {"t": self._q_t, "ph": self._q_ph, "ro": int(self._q_ro), "pw": int(self._q_echo == 2), "clr": int(self._q_clr), "al": self._q_al, "tm": self._q_tm}
    def _q_on(self, k, d):
        if k == "edit":
            self._q_sent["t"] = d
            if d != self._q_t:
                self._q_t = d; self._q_told = False
                self.textEdited.emit(d); self.textChanged.emit(d)
            self._q_dirt()
        elif k == "enter":
            self.returnPressed.emit(); self._q_told = True; self.editingFinished.emit()
    def _q_focus_out(self): self.editingFinished.emit()


def _q_spin_text_width(texts, special, width_of):
    """Width in px that shows all texts; very long numbers are cut to 20 characters."""
    def shorten(text):
        # Only the number is cut, so prefix and suffix keep their room.
        return re.sub(r"\d(?:[\d.,'\s]*\d)?", lambda m: m[0][:20], text)

    shown = [shorten(t) for t in texts]
    if special:
        shown.append(special)
    return math.ceil(max(map(width_of, shown), default=0))


@enums
class QAbstractSpinBox(QWidget):
    editingFinished = Signal()
    _q_kind, _q_pol = "spin", (_q_P.Minimum, _q_P.Fixed)
    def __init__(self, parent=None, **kw):
        self._q_v, self._q_lo, self._q_hi, self._q_step, self._q_pre, self._q_suf, self._q_spec_t, self._q_track, self._q_ro, self._q_btns, self._q_al, self._q_typed, self._q_pend = self._q_zero, self._q_zero, self._q_top, self._q_one, "", "", "", True, False, 0, 0, None, False
        super().__init__(parent, **kw)
        self._q_focus_pol = 15
        self._q_edit = QLineEdit(); self._q_edit._q_par = self; self._q_edit._q_spin = self
    def lineEdit(self): return self._q_edit
    def value(self): return self._q_v
    def text(self): return self._q_typed if self._q_typed is not None else self._q_show()
    def cleanText(self): return self.textFromValue(self._q_v)
    def _q_show(self): return self._q_spec_t if self._q_spec_t and self._q_v == self._q_lo else self._q_pre + self.textFromValue(self._q_v) + self._q_suf
    def _q_clip(self, v): return min(max(v, self._q_lo), self._q_hi)
    def setValue(self, v): self._q_set(self._q_round(v)); 
    def _q_set(self, v, keep=False):
        v = self._q_clip(v)
        old, self._q_v = self._q_v, v
        if not keep: self._q_typed = None
        if v != old:
            self._q_pend = False
            self._q_dirt(); self._q_emit()
        elif not keep: self._q_dirt()
    def _q_emit(self): self.valueChanged.emit(self._q_v); self.textChanged.emit(self.text())
    def setRange(self, a, b): self._q_lo, self._q_hi = self._q_round(a), max(self._q_round(a), self._q_round(b)); self._q_set(self._q_v); self._q_dirt()
    def setMinimum(self, a): self.setRange(a, max(self._q_hi, a))
    def setMaximum(self, b): self.setRange(min(self._q_lo, b), b)
    def minimum(self): return self._q_lo
    def maximum(self): return self._q_hi
    def setSingleStep(self, s): self._q_step = s; self._q_dirt()
    def singleStep(self): return self._q_step
    def setPrefix(self, p): self._q_pre = p; self._q_dirt()
    def setSuffix(self, p): self._q_suf = p; self._q_dirt()
    def prefix(self): return self._q_pre
    def suffix(self): return self._q_suf
    def setSpecialValueText(self, t): self._q_spec_t = t; self._q_dirt()
    def specialValueText(self): return self._q_spec_t
    def setKeyboardTracking(self, on): self._q_track = bool(on)
    def keyboardTracking(self): return self._q_track
    def setReadOnly(self, on): self._q_ro = bool(on); self._q_dirt()
    def isReadOnly(self): return self._q_ro
    def setButtonSymbols(self, b): self._q_btns = int(b); self._q_dirt()
    def setAlignment(self, a): self._q_al = int(a); self._q_dirt()
    def setAccelerated(self, _q_on): pass
    def setWrapping(self, on): self._q_wrapv = on
    def setCorrectionMode(self, _q_m): pass
    def setGroupSeparatorShown(self, _q_on): pass
    def setStepType(self, _q_t): pass
    def setFrame(self, _q_on): pass
    def selectAll(self): bridge.send("select", self._q_mount()) if self.isVisible() else None
    def clear(self): self._q_typed = ""; self._q_dirt()
    def stepBy(self, n):
        v = self._q_round(self._q_v + n * self._q_step)
        if getattr(self, "_q_wrapv", False): v = self._q_hi if v < self._q_lo else self._q_lo if v > self._q_hi else v
        self._q_set(v)
    def stepUp(self): self.stepBy(1)
    def stepDown(self): self.stepBy(-1)
    def interpretText(self):
        """What was typed becomes the value – or the text goes back to it."""
        if self._q_typed is None: return
        t = self._q_typed
        st = self._q_state(t)
        if st != QValidator.State.Acceptable:
            f = self.fixup(t)
            t = f if isinstance(f, str) else t
            st = self._q_state(t)
        self._q_typed = None
        if st == QValidator.State.Acceptable:
            v = self._q_spec_t and t == self._q_spec_t and self._q_lo
            old = self._q_v
            self._q_v = self._q_clip(self._q_round(v if v not in ("", None, False) else self.valueFromText(t)))
            if old != self._q_v or self._q_pend: self._q_pend = False; self._q_emit()
        self._q_sent.pop("t", None)
        self._q_dirt()
    def _q_state(self, t):
        r = self.validate(t, len(t))
        return r[0] if isinstance(r, tuple) else r
    def _q_core(self, t):
        t = t.strip()
        if self._q_pre and t.startswith(self._q_pre): t = t[len(self._q_pre):]
        if self._q_suf and t.endswith(self._q_suf): t = t[:-len(self._q_suf)]
        elif self._q_suf.strip() and t.endswith(self._q_suf.strip()): t = t[:-len(self._q_suf.strip())]
        return t.strip()
    def validate(self, t, pos):
        c = QAbstractSpinBox._q_core(self, t)
        S = QValidator.State
        if self._q_spec_t and t == self._q_spec_t: return S.Acceptable, t, pos
        if c in ("", "-", "+", "."): return S.Intermediate, t, pos
        try: v = self._q_parse(c)
        except ValueError: return S.Invalid, t, pos
        return (S.Acceptable if self._q_lo <= v <= self._q_hi else S.Intermediate), t, pos
    def fixup(self, t): return t
    def valueFromText(self, t):
        try: return self._q_parse(QAbstractSpinBox._q_core(self, t))
        except ValueError: return self._q_v
    def _q_spec(self):
        css = self.font().css()
        tw = _q_spin_text_width([self._q_pre + self.textFromValue(v) + self._q_suf for v in (self._q_lo, self._q_hi)], self._q_spec_t, lambda t: bridge.text_width(css, t))
        return super()._q_spec() | {"t": self.text(), "ro": int(self._q_ro), "nb": int(self._q_btns == 2), "al": self._q_al, "tw": tw, "tm": self._q_edit._q_tm}
    def _q_on(self, k, d):
        if k == "edit":
            self._q_sent["t"], self._q_typed = d, d
            st = self._q_state(d)
            if st == QValidator.State.Acceptable and self._q_track:
                v = self._q_clip(self._q_round(self.valueFromText(d)))
                if v != self._q_v: self._q_v = v; self._q_emit()
        elif k == "enter": self.interpretText(); self._q_sent.pop("t", None); self.editingFinished.emit(); self._q_dirt()
        elif k == "step":
            if not self._q_ro: self.interpretText(); self.stepBy(d)
            self._q_sent.pop("t", None); self._q_dirt()
    def _q_focus_out(self):
        self.interpretText(); self.editingFinished.emit()


class QSpinBox(QAbstractSpinBox):
    valueChanged = Signal(int)
    textChanged = Signal(str)
    _q_zero, _q_top, _q_one = 0, 99, 1
    @staticmethod
    def _q_round(v): return int(v)
    @staticmethod
    def _q_parse(c): return int(c.replace(",", "") if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", c) else c)
    def textFromValue(self, v): return str(v)


class QDoubleSpinBox(QAbstractSpinBox):
    valueChanged = Signal(float)
    textChanged = Signal(str)
    _q_zero, _q_top, _q_one, _q_dec = 0.0, 99.99, 1.0, 2
    def _q_round(self, v): return round(float(v), self._q_dec)
    @staticmethod
    def _q_parse(c):
        if not re.fullmatch(r"[+-]?(\d[\d,]*\.?\d*|\.\d+)", c): raise ValueError(c)
        return float(c.replace(",", ""))
    def setDecimals(self, n): self._q_dec = n; self._q_lo, self._q_hi = self._q_round(self._q_lo), self._q_round(self._q_hi); self._q_set(self._q_round(self._q_v)); self._q_dirt()
    def decimals(self): return self._q_dec
    def textFromValue(self, v): return f"{v:.{self._q_dec}f}"


class _ListModelItem:
    def __init__(self, box, i): self.b, self.i = box, i
    def _q_s(self, k, v): self.b._q_items[self.i][k] = v; self.b._q_dirt()
    def setEnabled(self, on): self._q_s("en", bool(on))
    def isEnabled(self): return self.b._q_items[self.i].get("en", True)
    def setFont(self, f): self._q_s("bold", f.bold())
    def setForeground(self, b): self._q_s("fg", QBrush(b).css())
    def setBackground(self, b): self._q_s("bg", QBrush(b).css())
    def setToolTip(self, t): self._q_s("tip", t)
    def setSelectable(self, on): self._q_s("en", bool(on))
    def setFlags(self, f): self._q_s("en", bool(int(f) & 32))
    def flags(self): return Qt.ItemFlag(33 if self.isEnabled() else 0)
    def setData(self, v, role=256): self.b.setItemData(self.i, v, role)
    def data(self, role=256): return self.b.itemData(self.i, role)
    def text(self): return self.b.itemText(self.i)
    def setText(self, t): self.b.setItemText(self.i, t)
    def setSizeHint(self, _q_s): pass


class _ComboModel:
    def __init__(self, box): self.b = box
    def item(self, i, _q_c=0): return _ListModelItem(self.b, i) if 0 <= i < len(self.b._q_items) else None
    def rowCount(self, *_q_a): return len(self.b._q_items)
    def index(self, r, c=0, *_q_a): return QtCore.QModelIndex(r, c)
    def setData(self, idx, v, role=256): self.b.setItemData(idx.row(), v, role); return True


class _ComboView:
    """The drop-down list of a combo box."""
    def __init__(self, box): self.b, self._q_mw = box, 0
    def setMinimumWidth(self, w): self._q_mw = w; self.b._q_dirt()
    def minimumWidth(self): return self._q_mw
    def sizeHintForColumn(self, _q_c): return max((round(bridge.text_width(QFont(self.b.font()).css(), i["t"])) + 8 for i in self.b._q_items), default=0)
    def sizeHintForRow(self, _q_r): return 24
    def isVisible(self): return self.b._q_open
    def window(self): return self
    def setRowHidden(self, r, on): self.b._q_items[r]["hid"] = bool(on); self.b._q_dirt()
    def isRowHidden(self, r): return self.b._q_items[r].get("hid", False)
    def currentIndex(self): return QtCore.QModelIndex(self.b._q_cur_, 0)
    def viewport(self): return self
    def __getattr__(self, n):
        if n.startswith("set") or n in ("installEventFilter", "removeEventFilter", "update"): return lambda *_q_a, **_q_k: None
        raise AttributeError(n)


@enums
class QComboBox(QWidget):
    currentIndexChanged = Signal(int)
    currentTextChanged = Signal(str)
    activated = Signal(int)
    textActivated = Signal(str)
    highlighted = Signal(int)
    textHighlighted = Signal(str)
    editTextChanged = Signal(str)
    _q_kind, _q_pol = "combo", (_q_P.Preferred, _q_P.Fixed)
    _q_shown_text = None
    def __init__(self, parent=None, **kw):
        self._q_items, self._q_cur_, self._q_ed, self._q_adj, self._q_minc, self._q_maxv, self._q_open, self._q_is, self._q_view, self._q_ph = [], -1, None, 1, 0, 10, False, [16, 16], None, ""
        super().__init__(parent, **kw)
        self._q_focus_pol = 15
    def _q_put(self, at, a):
        ic = a[0] if a and isinstance(a[0], QIcon) else None
        a = a[1:] if ic is not None else a
        self._q_items.insert(at, {"t": str(a[0]), "ic": ic, "d": {256: a[1] if len(a) > 1 else None}})
        if self._q_cur_ >= at and len(self._q_items) > 1: self._q_cur_ += 1
        self._q_dirt()
        if self._q_cur_ < 0 and len(self._q_items) == 1: self.setCurrentIndex(0)
    def addItem(self, *a): self._q_put(len(self._q_items), a)
    def addItems(self, ts): [self.addItem(t) for t in ts]
    def insertItem(self, i, *a): self._q_put(i, a)
    def insertItems(self, i, ts): [self._q_put(i + k, (t,)) for k, t in enumerate(ts)]
    def insertSeparator(self, i): self._q_put(i, ("",)); self._q_items[i]["sep"] = 1; self._q_items[i]["en"] = False
    def removeItem(self, i):
        del self._q_items[i]
        if i < self._q_cur_ or self._q_cur_ >= len(self._q_items): self._q_cur_ -= 1; self._q_dirt(); self._q_chg()
        self._q_dirt()
    def clear(self):
        had = self._q_cur_ >= 0
        self._q_items, self._q_cur_ = [], -1
        self._q_dirt()
        if had: self._q_chg()
    def count(self): return len(self._q_items)
    def currentIndex(self): return self._q_cur_
    def currentText(self): return self.itemText(self._q_cur_) if self._q_ed is None else self._q_ed.text()
    def currentData(self, role=256): return self.itemData(self._q_cur_, role)
    def itemText(self, i): return self._q_items[i]["t"] if 0 <= i < len(self._q_items) else ""
    def itemData(self, i, role=256): return self._q_items[i]["d"].get(int(role)) if 0 <= i < len(self._q_items) else None
    def itemIcon(self, i): return self._q_items[i]["ic"] or QIcon()
    def setItemText(self, i, t): self._q_items[i]["t"] = t; self._q_dirt()
    def setItemIcon(self, i, ic): self._q_items[i]["ic"] = ic; self._q_dirt()
    def setItemData(self, i, v, role=256):
        it, r = self._q_items[i], int(role)
        it["d"][r] = v
        if r == 3: it["tip"] = v
        elif r == 6: it["bold"] = v.bold()
        elif r == 9: it["fg"] = QBrush(v).css()
        self._q_dirt(); self.update()
    def _q_chg(self):
        self.update()
        self.currentIndexChanged.emit(self._q_cur_); self.currentTextChanged.emit(self.currentText())
    def setCurrentIndex(self, i):
        i = i if 0 <= i < len(self._q_items) else -1
        if i != self._q_cur_:
            self._q_cur_ = i
            if self._q_ed is not None and i >= 0: self._q_ed._q_t = self._q_items[i]["t"]
            self._q_dirt(); self._q_chg()
    def setCurrentText(self, t):
        if self._q_ed is not None: self._q_ed.setText(t); self._q_dirt()
        i = self.findText(t)
        if i >= 0: self.setCurrentIndex(i)
    def findText(self, t, *_q_f): return next((i for i, it in enumerate(self._q_items) if it["t"] == t), -1)
    def findData(self, v, role=256, *_q_f): return next((i for i, it in enumerate(self._q_items) if type(it["d"].get(int(role))) is type(v) and it["d"].get(int(role)) == v or it["d"].get(int(role)) is v or it["d"].get(int(role)) == v), -1)
    def setEditable(self, on): self._q_ed = QLineEdit() if on else None; self._q_dirt()
    def isEditable(self): return self._q_ed is not None
    def lineEdit(self): return self._q_ed
    def setEditText(self, t): self._q_ed.setText(t); self._q_dirt()
    def setInsertPolicy(self, _q_p): pass
    def setSizeAdjustPolicy(self, p): self._q_adj = int(p); self._q_dirt()
    def setMinimumContentsLength(self, n): self._q_minc = n; self._q_dirt()
    def setMaxVisibleItems(self, n): self._q_maxv = n; self._q_dirt()
    def setMaxCount(self, _q_n): pass
    def setDuplicatesEnabled(self, _q_on): pass
    def setIconSize(self, s): self._q_is = [s.width(), s.height()]; self._q_dirt()
    def iconSize(self): return QSize(*self._q_is)
    def initStyleOption(self, o): o.rect, o.currentText, o.currentIcon, o.iconSize = self.rect(), self.currentText(), self.itemIcon(self._q_cur_) if self._q_cur_ >= 0 else QIcon(), self.iconSize()
    def setFrame(self, _q_on): pass
    def setPlaceholderText(self, t): self._q_ph = t; self._q_dirt()
    def setModel(self, _q_m): pass
    def setView(self, _q_v): pass
    def setItemDelegate(self, _q_d): pass
    def setCompleter(self, _q_c): pass
    def setValidator(self, _q_v): pass
    def model(self): return _ComboModel(self)
    def view(self):
        if self._q_view is None: self._q_view = _ComboView(self)
        return self._q_view
    def showPopup(self): self._q_open or bridge.send("drop", self._q_mount()); self._q_open = True
    def hidePopup(self): self._q_open = False
    def _q_spec(self):
        def ic(p):
            if p is None or p.isNull(): return 0
            q = p.pixmap(QSize(*self._q_is)); return q._q_ref()
        its = [[i["t"], int(i.get("en", True)), int(i.get("bold", False)), ic(i["ic"]), i.get("fg") or 0, i.get("tip") or 0, int(i.get("hid", False)), int(i.get("sep", 0))] for i in self._q_items]
        own = _q_own(type(self), "paintEvent")
        return super()._q_spec() | {"items": its, "cur_": self._q_cur_, "tx": self._q_shown_text if own else self._q_ed.text() if self._q_ed is not None else None, "ed": int(self._q_ed is not None), "is": list(self._q_is), "minc": self._q_minc if self._q_adj == 2 else 0, "adj": self._q_adj, "maxv": self._q_maxv,
                                  "vw": self._q_view._q_mw if self._q_view else 0, "ph": self._q_ph}
    def _q_on(self, k, d):
        if k == "pick":
            self._q_sent["cur_"] = d
            self.setCurrentIndex(d); self.activated.emit(d); self.textActivated.emit(self.itemText(d)); self._q_dirt()
        elif k == "hi": self.highlighted.emit(d); self.textHighlighted.emit(self.itemText(d))
        elif k == "open": self._q_open = True; self.showPopup()
        elif k == "closed": self.hidePopup(); self._q_open = False
        elif k == "edit" and self._q_ed is not None: self._q_ed._q_on("edit", d); self.editTextChanged.emit(d); self._q_sent["tx"] = d
        elif k == "enter" and self._q_ed is not None: self._q_ed._q_on("enter", None)


class QFontComboBox(QComboBox): pass


@enums
class QAbstractSlider(QWidget):
    valueChanged = Signal(int)
    sliderMoved = Signal(int)
    sliderPressed = Signal()
    sliderReleased = Signal()
    rangeChanged = Signal(int, int)
    actionTriggered = Signal(int)
    def __init__(self, *a, **kw):
        self._q_o, self._q_v, self._q_lo, self._q_hi, self._q_st, self._q_pg, self._q_dn, self._q_tk = "v", 0, 0, 99, 1, 10, False, True
        par = None
        for v in a:
            if isinstance(v, Qt.Orientation): self._q_o = "h" if v == Qt.Orientation.Horizontal else "v"
            else: par = v
        super().__init__(par, **kw)
        self._q_focus_pol = 15
    def value(self): return self._q_v
    sliderPosition = value
    def setValue(self, v):
        v = min(max(int(v), self._q_lo), self._q_hi)
        if v != self._q_v: self._q_v = v; self._q_dirt(); _q_own(type(self), "paintEvent") and self.update(); self.valueChanged.emit(v)
    setSliderPosition = setValue
    def setRange(self, a, b): self._q_lo, self._q_hi = int(a), max(int(a), int(b)); self._q_dirt(); self.setValue(self._q_v)
    def setMinimum(self, a): self.setRange(a, max(a, self._q_hi))
    def setMaximum(self, b): self.setRange(min(self._q_lo, b), b)
    def minimum(self): return self._q_lo
    def maximum(self): return self._q_hi
    def setSingleStep(self, s): self._q_st = s; self._q_dirt()
    def setPageStep(self, s): self._q_pg = s
    def singleStep(self): return self._q_st
    def pageStep(self): return self._q_pg
    def setTracking(self, on): self._q_tk = on
    def hasTracking(self): return self._q_tk
    def isSliderDown(self): return self._q_dn
    def setSliderDown(self, on): self._q_dn = on
    def setOrientation(self, o): self._q_o = "h" if o == Qt.Orientation.Horizontal else "v"; self._q_dirt()
    def orientation(self): return Qt.Orientation.Horizontal if self._q_o == "h" else Qt.Orientation.Vertical
    def setInvertedAppearance(self, _q_on): pass
    def triggerAction(self, _q_a): pass
    def _q_spec(self): return super()._q_spec() | {"v": self._q_v, "lo": self._q_lo, "hi": self._q_hi, "st": self._q_st, "o": self._q_o}
    def _q_on(self, k, d):
        if k == "slide":
            self._q_sent["v"] = d
            if self._q_dn: self.sliderMoved.emit(d)
            self.setValue(d); self._q_dirt()
        elif k == "sdown": self._q_dn = True; self.sliderPressed.emit()
        elif k == "sup": self._q_dn = False; self.sliderReleased.emit()


@enums
class QSlider(QAbstractSlider):
    _q_kind, _q_pol = "slider", (_q_P.Expanding, _q_P.Fixed)
    _q_ticks, _q_tint = 0, 0
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self._q_o == "v": self._q_policy = QSizePolicy(_q_P.Fixed, _q_P.Expanding)
    def setTickPosition(self, p): self._q_ticks = int(p); self._q_dirt()
    def setTickInterval(self, n): self._q_tint = n; self._q_dirt()
    def tickPosition(self): return QSlider.TickPosition(self._q_ticks)
    def tickInterval(self): return self._q_tint
    def initStyleOption(self, o): o.rect = self.rect()
    def _q_spec(self): return super()._q_spec() | {"ticks": self._q_ticks, "tint": self._q_tint or self._q_st}


class QDial(QSlider): pass


class QScrollBar(QAbstractSlider):
    """The scroll bar of a view: its place on the page."""
    _q_view = None
    def value(self):
        s = bridge.ask("scroll", self._q_view._q_id) if self._q_view is not None and self._q_view._q_id in _mounted else None
        return round(s[0 if self._q_o == "v" else 2]) if s else self._q_v
    def maximum(self):
        s = bridge.ask("scroll", self._q_view._q_id) if self._q_view is not None and self._q_view._q_id in _mounted else None
        return round(s[1 if self._q_o == "v" else 3]) if s else 0
    def setValue(self, v):
        self._q_v = v
        if self._q_view is not None and self._q_view.isVisible():
            self._q_view._q_mount(); bridge.send("scroll", self._q_view._q_id, self._q_o, v)


@enums
class QProgressBar(QWidget):
    valueChanged = Signal(int)
    _q_kind, _q_pol = "progress", (_q_P.Expanding, _q_P.Fixed)
    def __init__(self, *a, **kw): self._q_v, self._q_lo, self._q_hi, self._q_fmt, self._q_tv = -1, 0, 100, "%p%", True; super().__init__(*a, **kw)
    def setValue(self, v): self._q_v = int(v); self._q_dirt()
    def value(self): return self._q_v
    def setRange(self, a, b): self._q_lo, self._q_hi = a, b; self._q_dirt()
    def setMinimum(self, a): self.setRange(a, self._q_hi)
    def setMaximum(self, b): self.setRange(self._q_lo, b)
    def minimum(self): return self._q_lo
    def maximum(self): return self._q_hi
    def reset(self): self._q_v = -1; self._q_dirt()
    def setFormat(self, f): self._q_fmt = f; self._q_dirt()
    def setTextVisible(self, on): self._q_tv = on; self._q_dirt()
    def setAlignment(self, _q_a): pass
    def setInvertedAppearance(self, _q_on): pass
    def text(self):
        p = 100 * (self._q_v - self._q_lo) / max(self._q_hi - self._q_lo, 1)
        return self._q_fmt.replace("%p", str(round(max(p, 0)))).replace("%v", str(self._q_v)).replace("%m", str(self._q_hi))
    def _q_spec(self): return super()._q_spec() | {"v": self._q_v, "lo": self._q_lo, "hi": self._q_hi, "t": self.text() if self._q_tv else ""}


# ------------------------------------------------------------------ containers
class _Viewport(QWidget):
    """What scrolls in a view: only its size and its cursor are asked for."""
    def __init__(self, view): self._q_v_ = view; super().__init__(None); self._q_par = view
    def _q_wh(self): g = bridge.ask("viewport", self._q_v_._q_id) if self._q_v_._q_id in _mounted and self._q_v_.isVisible() else None; return [round(v) for v in g] if g else self._q_v_._q_wh()
    def update(self, *_q_a): self._q_v_.update() if _q_own(type(self._q_v_), "paintEvent") else self._q_v_._q_dirt()
    def isVisible(self): return self._q_v_.isVisible()
    def _q_dirt(self): pass


@enums
class QAbstractScrollArea(QFrame):
    _q_pol = (_q_P.Expanding, _q_P.Expanding)
    _q_shape = 6
    def __init__(self, *a, **kw):
        self._q_hb, self._q_vb, self._q_vpm = 0, 0, (0,) * 4
        super().__init__(*a, **kw)
        self._q_vs, self._q_hsb = QScrollBar(Qt.Orientation.Vertical), QScrollBar(Qt.Orientation.Horizontal)
        self._q_vs._q_view = self._q_hsb._q_view = self
        self._q_vp = _Viewport(self)
    def viewport(self): return self._q_vp
    def verticalScrollBar(self): return self._q_vs
    def horizontalScrollBar(self): return self._q_hsb
    def setHorizontalScrollBarPolicy(self, p): self._q_hb = int(p); self._q_dirt()
    def setVerticalScrollBarPolicy(self, p): self._q_vb = int(p); self._q_dirt()
    def setViewportMargins(self, *a): self._q_vpm = tuple(a); self._q_dirt()
    def viewportMargins(self): return QtCore.QMargins(*self._q_vpm)
    def setSizeAdjustPolicy(self, p): self._q_sap = int(p); self._q_dirt()
    def setCornerWidget(self, _q_w): pass
    def addScrollBarWidget(self, *_q_a): pass
    def _q_spec(self): return super()._q_spec() | {"hb": self._q_hb, "vb": self._q_vb, "vpm": self._q_vpm, "sap": getattr(self, "_q_sap", 0)}
    def _q_on(self, k, d):
        if k == "scrolled":
            self._q_vs._q_v = d; self._q_vs.sliderMoved.emit(d); self._q_vs.valueChanged.emit(d)


class QScrollArea(QAbstractScrollArea):
    _q_kind = "scroll"
    def __init__(self, *a, **kw): self._q_w, self._q_rs, self._q_al = None, False, 0; super().__init__(*a, **kw)
    def setWidget(self, w): self._q_w = w; w._q_take(self); w._q_hid = False; self._q_dirt()
    def widget(self): return self._q_w
    def takeWidget(self): w, self._q_w = self._q_w, None; w and w.setParent(None); return w
    def setWidgetResizable(self, on): self._q_rs = bool(on); self._q_dirt()
    def setAlignment(self, a): self._q_al = int(a); self._q_dirt()
    def ensureWidgetVisible(self, w, *_q_a): w.isVisible() and (w._q_mount(), flush(), bridge.send("reveal", w._q_id))
    def ensureVisible(self, *_q_a): pass
    def _q_placed(self): return {self._q_w}
    def _q_spec(self): return super()._q_spec() | {"w": self._q_w._q_mount() if self._q_w is not None and not self._q_w._q_hid else 0, "rs": int(self._q_rs)}


class QStackedWidget(QFrame):
    currentChanged = Signal(int)
    widgetRemoved = Signal(int)
    _q_kind = "stack"
    def __init__(self, *a, **kw): self._q_pages, self._q_k = [], -1; super().__init__(*a, **kw)
    def addWidget(self, w): return self.insertWidget(len(self._q_pages), w)
    def insertWidget(self, i, w):
        w._q_hid, w._q_new_shown = True, False
        w._q_take(self); w._q_hid = True
        i = len(self._q_pages) if i < 0 else i
        self._q_pages.insert(i, w)
        if self._q_k < 0: self.setCurrentIndex(0)
        elif i <= self._q_k: self._q_k += 1
        self._q_dirt()
        return i
    def removeWidget(self, w):
        if w in self._q_pages:
            i = self._q_pages.index(w); self._q_pages.pop(i); w._q_hid = True
            if i == self._q_k: self._q_k = -1; self._q_pages and self.setCurrentIndex(min(i, len(self._q_pages) - 1))
            elif i < self._q_k: self._q_k -= 1
            self._q_dirt()
    def count(self): return len(self._q_pages)
    def widget(self, i): return self._q_pages[i] if 0 <= i < len(self._q_pages) else None
    def indexOf(self, w): return self._q_pages.index(w) if w in self._q_pages else -1
    def currentIndex(self): return self._q_k
    def currentWidget(self): return self.widget(self._q_k)
    def setCurrentIndex(self, i):
        if i == self._q_k or not 0 <= i < len(self._q_pages): return
        old = self.currentWidget(); self._q_k = i
        if old is not None: old.setVisible(False)
        self._q_pages[i].setVisible(True)
        self._q_dirt()
        self.currentChanged.emit(i)
    def setCurrentWidget(self, w): self.setCurrentIndex(self.indexOf(w))
    def _q_placed(self): return set(self._q_pages)
    def _q_spec(self): w = self.currentWidget(); return super()._q_spec() | {"pg": w._q_mount() if w is not None and not w._q_hid else 0}


@enums
class QTabBar(QWidget):
    currentChanged = Signal(int)
    tabBarClicked = Signal(int)
    tabBarDoubleClicked = Signal(int)
    tabCloseRequested = Signal(int)
    tabMoved = Signal(int, int)
    _q_kind, _q_pol = "tabbar", (_q_P.Preferred, _q_P.Fixed)
    _q_tw = None
    def __init__(self, *a, **kw): self._q_tabs, self._q_k, self._q_scr, self._q_el = [], -1, True, 0; super().__init__(*a, **kw); self._q_focus_pol = 11
    def addTab(self, *a): return self.insertTab(len(self._q_tabs), *a)
    def insertTab(self, i, *a):
        i = len(self._q_tabs) if i < 0 else min(i, len(self._q_tabs))
        ic = next((v for v in a if isinstance(v, QIcon)), None)
        self._q_tabs.insert(i, {"t": next(v for v in a if isinstance(v, str)), "ic": ic, "vis": True, "en": True, "tip": "", "d": None})
        if self._q_k < 0: self._q_sel(0)
        elif i <= self._q_k: self._q_k += 1
        self._q_dirt(); self.update(); return i
    def removeTab(self, i):
        self._q_tabs.pop(i)
        if i < self._q_k or self._q_k >= len(self._q_tabs): self._q_k -= 1
        self._q_dirt()
    def count(self): return len(self._q_tabs)
    def currentIndex(self): return self._q_k
    def _q_sel(self, i):
        if i != self._q_k and 0 <= i < len(self._q_tabs):
            self._q_k = i; self._q_dirt(); self.update()
            if self._q_tw is not None: self._q_tw._q_to(i)
            self.currentChanged.emit(i)
    setCurrentIndex = _q_sel
    def _q_g(self, i, k, d=None): return self._q_tabs[i][k] if 0 <= i < len(self._q_tabs) else d
    def _q_p(self, i, k, v):
        if 0 <= i < len(self._q_tabs) and self._q_tabs[i][k] != v: self._q_tabs[i][k] = v; self._q_dirt(); self.update()
    def tabText(self, i): return self._q_g(i, "t", "")
    def setTabText(self, i, t): self._q_p(i, "t", t)
    def setTabIcon(self, i, ic): self._q_p(i, "ic", ic)
    def tabIcon(self, i): return self._q_g(i, "ic") or QIcon()
    def setTabToolTip(self, i, t): self._q_p(i, "tip", t)
    def tabToolTip(self, i): return self._q_g(i, "tip", "")
    def isTabVisible(self, i): return self._q_g(i, "vis", False)
    def setTabVisible(self, i, on):
        on = bool(on)
        if not 0 <= i < len(self._q_tabs) or self._q_tabs[i]["vis"] == on: return
        self._q_p(i, "vis", on)
        if i == self._q_k and not on:
            n = next((j for j in [*range(i + 1, len(self._q_tabs)), *range(i - 1, -1, -1)] if self._q_tabs[j]["vis"]), -1)
            if n >= 0: self._q_sel(n)
    def isTabEnabled(self, i): return self._q_g(i, "en", False)
    def setTabEnabled(self, i, on): self._q_p(i, "en", bool(on))
    def setTabData(self, i, d): self._q_p(i, "d", d)
    def tabData(self, i): return self._q_g(i, "d")
    def setTabTextColor(self, i, c): pass
    def tabAt(self, p): return next((i for i in range(len(self._q_tabs)) if self.tabRect(i).contains(p)), -1)
    def tabRect(self, i):
        if self._q_id not in _mounted or not self.isVisible(): return QRect()
        r = bridge.ask("tab", self._q_id, i)
        return QRect(*map(round, r)) if r else QRect()
    def setUsesScrollButtons(self, on): self._q_scr = on; self._q_dirt()
    def setElideMode(self, m): self._q_el = m; self._q_dirt()  # (Qt: lays the tabs out again)
    def tabSizeHint(self, i): r = self.tabRect(i); return QSize(r.width(), r.height())
    def setExpanding(self, _q_on): pass
    def setDrawBase(self, _q_on): pass
    def setMovable(self, _q_on): pass
    def setTabsClosable(self, _q_on): pass
    def setShape(self, _q_s): pass
    def setDocumentMode(self, _q_on): pass
    _q_is = [16, 16]
    def setIconSize(self, s): self._q_is = [s.width(), s.height()]; self._q_dirt()
    def setTabButton(self, *_q_a): pass
    def tabButton(self, *_q_a): return None
    def setSelectionBehaviorOnRemove(self, _q_b): pass
    def _q_spec(self):
        def ic(p): return p.pixmap(QSize(*self._q_is))._q_ref() if p is not None and not p.isNull() else 0
        return super()._q_spec() | {"tabs": [[t["t"], ic(t["ic"]), int(t["vis"]), int(t["en"]), t["tip"]] for t in self._q_tabs], "k": self._q_k, "is": list(self._q_is), "szs": [[z.width(), z.height()] for z in map(self.tabSizeHint, range(len(self._q_tabs)))] if _q_own(type(self), "tabSizeHint") else None}
    def _q_on(self, k, d):
        if k == "tab":
            self._q_sent["k"] = d
            self.tabBarClicked.emit(d); self._q_sel(d); self._q_dirt()


@enums
class QTabWidget(QWidget):
    currentChanged = Signal(int)
    tabBarClicked = Signal(int)
    tabCloseRequested = Signal(int)
    _q_kind, _q_pol = "tabs", (_q_P.Expanding, _q_P.Expanding)
    def __init__(self, *a, **kw):
        self._q_pages, self._q_bar, self._q_shown_k, self._q_corner, self._q_doc, self._q_tpos = [], None, -1, None, False, 0
        super().__init__(*a, **kw)
        self.setTabBar(QTabBar())
        self._q_focus_pol = 11
    def setTabBar(self, b):
        self._q_bar = b; b._q_tw = self
        b._q_take(self); b._q_hid = False
        self._q_dirt()
    def tabBar(self): return self._q_bar
    def _q_to(self, i):
        old = self._q_pages[self._q_shown_k] if 0 <= self._q_shown_k < len(self._q_pages) else None
        self._q_shown_k = i
        if old is not None and old is not self._q_pages[i]: old.setVisible(False)
        self._q_pages[i].setVisible(True)
        self._q_dirt()
        self.currentChanged.emit(i)
    def addTab(self, w, *a): return self.insertTab(len(self._q_pages), w, *a)
    def insertTab(self, i, w, *a):
        i = len(self._q_pages) if i < 0 else min(i, len(self._q_pages))
        w._q_hid, w._q_new_shown = True, False
        w._q_take(self); w._q_hid = True
        self._q_pages.insert(i, w)
        if i <= self._q_shown_k: self._q_shown_k += 1
        self._q_bar.insertTab(i, *a)
        self._q_dirt(); return i
    def removeTab(self, i):
        w = self._q_pages.pop(i); w._q_hid = True; cur = i == self._q_shown_k
        if i < self._q_shown_k: self._q_shown_k -= 1
        elif cur: self._q_shown_k = -1
        self._q_bar.removeTab(i)
        if cur and self._q_pages: self._q_bar._q_k = -1; self._q_bar._q_sel(min(i, len(self._q_pages) - 1))
        self._q_dirt()
    def clear(self):
        while self._q_pages: self.removeTab(0)
    def count(self): return len(self._q_pages)
    def widget(self, i): return self._q_pages[i] if 0 <= i < len(self._q_pages) else None
    def indexOf(self, w): return self._q_pages.index(w) if w in self._q_pages else -1
    def currentIndex(self): return self._q_bar._q_k
    def currentWidget(self): return self.widget(self._q_bar._q_k)
    def setCurrentIndex(self, i): self._q_bar._q_sel(i)
    def setCurrentWidget(self, w): self.setCurrentIndex(self.indexOf(w))
    def setCornerWidget(self, w, corner=None): self._q_corner = w; w._q_take(self); w._q_hid = False; w._q_corner_of = self; self._q_dirt()
    def cornerWidget(self, *_q_a): return self._q_corner
    def setDocumentMode(self, on): self._q_doc = on; self._q_dirt()
    def setTabPosition(self, p): self._q_tpos = int(p); self._q_dirt()
    def setUsesScrollButtons(self, on): self._q_bar.setUsesScrollButtons(on)
    def setElideMode(self, _q_m): pass
    def setMovable(self, _q_on): pass
    def setTabsClosable(self, _q_on): pass
    def setTabShape(self, _q_s): pass
    def setIconSize(self, s): self._q_bar.setIconSize(s)
    def setTabBarAutoHide(self, _q_on): pass
    def _q_placed(self): return {*self._q_pages, self._q_bar, self._q_corner}
    def _q_spec(self):
        w = self.currentWidget()
        return super()._q_spec() | {"bar": self._q_bar._q_mount() if not self._q_bar._q_hid else 0, "corner": self._q_corner._q_mount() if self._q_corner is not None and not self._q_corner._q_hid else 0, "pg": w._q_mount() if w is not None and not w._q_hid else 0, "doc": int(self._q_doc)}


for _q_n in "tabText setTabText setTabIcon tabIcon setTabToolTip tabToolTip isTabVisible setTabVisible isTabEnabled setTabEnabled".split():
    setattr(QTabWidget, _q_n, (lambda n: lambda self, *a: getattr(self._q_bar, n)(*a))(_q_n))
    getattr(QTabWidget, _q_n).__module__ = __name__


class QToolBox(QTabWidget): pass


class QSplitterHandle(QWidget): pass


class QSplitter(QFrame):
    splitterMoved = Signal(int, int)
    _q_kind, _q_pol = "split", (_q_P.Expanding, _q_P.Preferred)
    def __init__(self, *a, **kw):
        self._q_o = "v" if Qt.Orientation.Vertical in [v for v in a if isinstance(v, Qt.Orientation)] else "h"
        self._q_ws, self._q_sizes, self._q_stf, self._q_hw, self._q_coll, self._q_ver = [], None, {}, 4, True, 0
        super().__init__(*[v for v in a if not isinstance(v, Qt.Orientation)], **kw)
        if self._q_o == "v": self._q_policy = QSizePolicy(_q_P.Preferred, _q_P.Expanding)
    def addWidget(self, w): self.insertWidget(len(self._q_ws), w)
    def insertWidget(self, i, w):
        if w in self._q_ws: self._q_ws.remove(w)
        w._q_take(self); self._q_ws.insert(i if i >= 0 else len(self._q_ws), w); self._q_dirt()
    def replaceWidget(self, i, w): old = self._q_ws[i]; self._q_ws[i] = w; w._q_take(self); self._q_dirt(); return old
    def count(self): return len(self._q_ws)
    def widget(self, i): return self._q_ws[i] if 0 <= i < len(self._q_ws) else None
    def indexOf(self, w): return self._q_ws.index(w) if w in self._q_ws else -1
    def setSizes(self, s): self._q_sizes = [int(v) for v in s]; self._q_ver += 1; self._q_dirt()
    def sizes(self):
        g = bridge.ask("split", self._q_id) if self._q_id in _mounted and self.isVisible() else None
        return [round(v) for v in g] if g else list(self._q_sizes or [100] * len(self._q_ws))
    def setStretchFactor(self, i, k): self._q_stf[i] = k; self._q_dirt()
    def setCollapsible(self, _q_i, _q_on): pass
    def setChildrenCollapsible(self, on): self._q_coll = on
    def setHandleWidth(self, w): self._q_hw = w; self._q_dirt()
    def handleWidth(self): return self._q_hw
    def handle(self, _q_i): return QSplitterHandle()
    def setOrientation(self, o): self._q_o = "h" if o == Qt.Orientation.Horizontal else "v"; self._q_dirt()
    def orientation(self): return Qt.Orientation.Horizontal if self._q_o == "h" else Qt.Orientation.Vertical
    def setOpaqueResize(self, _q_on=True): pass
    def saveState(self): return QByteArray(repr(self.sizes()).encode())
    def restoreState(self, s):
        try: self.setSizes([int(v) for v in bytes(s).decode().strip("[]").split(",")]); return True
        except ValueError: return False
    def _q_placed(self): return set(self._q_ws)
    def _q_spec(self): return super()._q_spec() | {"o": self._q_o, "ws": [[w._q_mount(), self._q_stf.get(i, 0)] for i, w in enumerate(self._q_ws) if not w._q_hid], "szs": list(self._q_sizes), "ver": self._q_ver, "hw": self._q_hw}
    def _q_on(self, k, d):
        if k == "moved": self._q_sizes = [round(v) for v in d]; self._q_sent["szs"] = list(self._q_sizes); self.splitterMoved.emit(self._q_sizes[0], 1)


@enums
class QMainWindow(QWidget):
    _q_cw = None
    def setCentralWidget(self, w): self._q_cw = w; w._q_take(self); w._q_hid = False; self._q_dirt()
    def centralWidget(self): return self._q_cw
    def statusBar(self): return QStatusBar(self)
    def menuBar(self): return QMenuBar(self)
    def addToolBar(self, *_q_a): return QToolBar()
    def _q_placed(self): return {self._q_cw}
    def _q_spec(self): return super()._q_spec() | {"cw": self._q_cw._q_mount() if self._q_cw is not None else 0}


class QStatusBar(QWidget):
    def showMessage(self, *_q_a): pass
class QMenuBar(QWidget): pass


class QToolBar(QWidget):
    actionTriggered = Signal(object)
    orientationChanged = Signal(object)
    _q_kind, _q_pol = "toolbar", (_q_P.Preferred, _q_P.Fixed)
    def __init__(self, *a, **kw): self._q_is = [24, 24]; self._q_extra = {}; super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
    def setIconSize(self, s): self._q_is = [s.width(), s.height()]; self._q_dirt()
    def iconSize(self): return QSize(*self._q_is)
    def addWidget(self, w):
        a = QAction(self); w._q_take(self); w._q_hid = False; self._q_extra[a] = w; self.addAction(a); return a
    def insertWidget(self, before, w): a = self.addWidget(w); self._q_acts.remove(a); self._q_acts.insert(self._q_acts.index(before) if before in self._q_acts else len(self._q_acts), a); self._q_dirt(); return a
    def widgetForAction(self, a): return self._q_extra.get(a) or _ActionButton(a)
    def clear(self): self._q_acts.clear(); self._q_extra.clear(); self._q_dirt()
    def setMovable(self, _q_on): pass
    def setFloatable(self, _q_on): pass
    def setAllowedAreas(self, _q_a): pass
    def toggleViewAction(self): return QAction(self)
    def setToolButtonStyle(self, _q_s): pass
    def setOrientation(self, _q_o): pass
    def layout(self): return _BarLayout(self)
    def _q_placed(self): return set(self._q_extra.values())
    def _q_spec(self):
        out = []
        for a in self._q_acts:
            if not a._q_vis: continue
            w = self._q_extra.get(a)
            if w is not None: w._q_hid or out.append({"w": w._q_mount(), "po": int(w._q_policy.h)})
            elif a._q_sep: out.append({"sep": 1})
            else:
                i = a._q_icon; p = i.pixmap(QSize(*self._q_is)) if i is not None and not i.isNull() else None
                out.append({"a": self._q_acts.index(a), "t": a._q_text, "tip": a.toolTip(), "ic": [p._q_ref(), *self._q_is] if p is not None else 0, "ck": int(a._q_ck), "on": int(a._q_on), "en": int(a._q_en)})
        return super()._q_spec() | {"acts": out, "gap": getattr(self, "_q_gap", 0)}
    def _q_on(self, k, d):
        if k == "act": self._q_acts[d].trigger(); self._q_sent.pop("acts", None); self._q_dirt()


class _BarLayout:
    """The layout of a tool bar: only its spacing is set."""
    def __init__(self, bar): self._q_bar = bar
    def setSpacing(self, n): self._q_bar._q_gap = int(n); self._q_bar._q_dirt()
    def spacing(self): return getattr(self._q_bar, "_q_gap", 0)
    def setContentsMargins(self, *_q_a): pass


class _ActionButton:
    def __init__(self, a): self.a = a
    def setToolTip(self, t): self.a.setToolTip(t)
    def setPopupMode(self, _q_m): pass
    def setVisible(self, on): self.a.setVisible(on)


# ------------------------------------------------------------------ text views
@enums
class QTextEdit(QAbstractScrollArea):
    textChanged = Signal()
    cursorPositionChanged = Signal()
    _q_kind = "text"
    def __init__(self, *a, **kw):
        self._q_h, self._q_ro, self._q_ph, self._q_nowrap, self._q_isp, self._q_docu, self._q_doc_seen, self._q_n = "", False, "", False, isinstance(self, QPlainTextEdit), None, None, 0
        t = next((v for v in a if isinstance(v, str)), None)
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
        self._q_focus_pol = 15; self._q_app = []
        if t: self.setText(t)
    def setHtml(self, h): self._q_h, self._q_isp = h, False; self._q_app = []; self._q_n += 1; self._q_dirt(); self.textChanged.emit()
    def setPlainText(self, t): self._q_h, self._q_isp = t, True; self._q_app = []; self._q_n += 1; self._q_dirt(); self.textChanged.emit()
    def setText(self, t): self.setHtml(t) if re.search(r"<\w+[^>]*>", t) else self.setPlainText(t)
    def toPlainText(self): return self._q_h if self._q_isp else _q_html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br ?/?>|</p>|</div>|</tr>", "\n", self._q_h)))
    def toHtml(self): return self._q_h
    def clear(self): self.setPlainText("") if self._q_isp else self.setHtml("")
    def append(self, t): self._q_h += ("\n" if self._q_isp else "<br>" if self._q_h else "") + t; self._q_n += 1; self._q_dirt()
    appendPlainText = insertPlainText = append
    def appendHtml(self, t): self._q_isp = False; self.append(t)
    def insertHtml(self, t): self._q_h += t; self._q_n += 1; self._q_dirt()
    def setReadOnly(self, on): self._q_ro = bool(on); self._q_dirt()
    def isReadOnly(self): return self._q_ro
    def setPlaceholderText(self, t): self._q_ph = t; self._q_dirt()
    def setLineWrapMode(self, m): self._q_nowrap = int(m) == 0; self._q_dirt()
    def setWordWrapMode(self, _q_m): pass
    def setTextInteractionFlags(self, f): self._q_ro = not int(f) & 16; self._q_dirt()
    def setAcceptRichText(self, _q_on): pass
    def setUndoRedoEnabled(self, _q_on): pass
    def setMaximumBlockCount(self, _q_n): pass
    def setTabStopDistance(self, _q_d): pass
    def setTabChangesFocus(self, _q_on): pass
    def document(self):
        if self._q_docu is None: self._q_docu = QtGui.QTextDocument(); self._q_docu._q_m = 4.0
        if self._q_h: self._q_docu._q_html = self._q_h if not self._q_isp else _q_html.escape(self._q_h).replace("\n", "<br>")
        self._q_docu._q_f = self.font()
        return self._q_docu
    def setDocument(self, d): self._q_docu = d; self.setHtml(d.toHtml())
    def textCursor(self): return QtGui.QTextCursor()
    def setTextCursor(self, _q_c): self.verticalScrollBar().setValue(10**7)
    def moveCursor(self, *_q_a): self.verticalScrollBar().setValue(10**7)
    def ensureCursorVisible(self): pass
    def selectAll(self): bridge.send("select", self._q_mount()) if self.isVisible() else None
    def copy(self): bridge.send("copysel")
    def zoomIn(self, *_q_a): pass
    def find(self, *_q_a): return False
    def setAlignment(self, _q_a): pass
    def _q_spec(self): return super()._q_spec() | {"h": self._q_h, "plain": int(self._q_isp), "ro": int(self._q_ro), "ph": self._q_ph, "nowrap": int(self._q_nowrap), "ver": self._q_n}
    def _q_on(self, k, d):
        if k == "edit": self._q_h = self._q_sent["h"] = d; self._q_isp = True; self.textChanged.emit()
        elif k == "link": self._q_link(d)
        else: super()._q_on(k, d)
    def _q_link(self, d): pass


class QPlainTextEdit(QTextEdit): pass
enums(QPlainTextEdit)


class QTextBrowser(QTextEdit):
    anchorClicked = Signal(object)
    sourceChanged = Signal(object)
    backwardAvailable = Signal(bool)
    forwardAvailable = Signal(bool)
    historyChanged = Signal()
    def __init__(self, *a, **kw): self._q_url, self._q_hist, self._q_at, self._q_ext, self._q_open, self._q_imgs = QUrl(), [], -1, False, True, {}; super().__init__(*a, **kw); self._q_ro = True
    def setOpenExternalLinks(self, on): self._q_ext = on
    def setOpenLinks(self, on): self._q_open = on
    def setSearchPaths(self, _q_p): pass
    def loadResource(self, kind, url):
        if url.isLocalFile():
            try: return open(url.toLocalFile(), encoding="utf-8").read() if int(kind) == 1 else open(url.toLocalFile(), "rb").read()
            except OSError: return None
        return None
    def source(self): return self._q_url
    def _q_load(self, url):
        same = self._q_url._q_s == url._q_s and self._q_h
        old, self._q_url = self._q_url, QUrl(url); 
        self._q_url._q_f = url._q_f
        if not same: self.reload()
        if url._q_f: self.scrollToAnchor(url._q_f)
        elif not same: self.verticalScrollBar().setValue(0)
        if old != self._q_url: self.sourceChanged.emit(self._q_url)
        self.backwardAvailable.emit(self._q_at > 0); self.forwardAvailable.emit(self._q_at < len(self._q_hist) - 1)
    def setSource(self, url, *_q_t):
        if not self._q_hist or self._q_hist[self._q_at] != url: self._q_hist = self._q_hist[:self._q_at + 1] + [url]; self._q_at += 1
        self._q_load(url)
    def reload(self):
        t = self.loadResource(QtGui.QTextDocument.ResourceType.HtmlResource, self._q_url) or ""
        self._q_imgs = {}
        for src in set(re.findall(r'<img[^>]*?src="([^"]+)"', t)):
            im = self.loadResource(QtGui.QTextDocument.ResourceType.ImageResource, self._q_url.resolved(QUrl(src)))
            if isinstance(im, bytes): p = QPixmap(); p.loadFromData(im); im = p
            if im is not None and not im.isNull(): self._q_imgs[src] = im._q_ref()
        self.setHtml(t)
    def backward(self):
        if self._q_at > 0: self._q_at -= 1; self._q_load(self._q_hist[self._q_at])
    def forward(self):
        if self._q_at < len(self._q_hist) - 1: self._q_at += 1; self._q_load(self._q_hist[self._q_at])
    def home(self): self._q_at = 0; self._q_load(self._q_hist[0])
    def scrollToAnchor(self, a): self.isVisible() and (self._q_mount(), flush(), bridge.send("anchor", self._q_id, a)); self._q_anch = a
    def _q_spec(self): return super()._q_spec() | {"imgs": self._q_imgs}
    def _q_link(self, d):
        u = self._q_url.resolved(QUrl(d))
        self.anchorClicked.emit(u)
        if not self._q_open: return
        if re.match(r"^(https?|mailto):", d): self._q_ext and QtGui.QDesktopServices.openUrl(u)
        else: self.setSource(u)


# ------------------------------------------------------------------ item views
class _Item:
    def __init__(self): self._q_d, self._q_f, self._q_bold, self._q_ital, self._q_fg, self._q_bg, self._q_al, self._q_ck, self._q_ic = {}, 61, False, False, None, None, 0, None, None
    def _q_ch(self): pass


@enums
class QTableWidgetItem(_Item):
    def __init__(self, *a):
        super().__init__(); self._q_tb, self._q_sel = None, False
        self._q_d[0] = next((v for v in a if isinstance(v, str)), "")
        self._q_ic = next((v for v in a if isinstance(v, QIcon)), None)
    def _q_ch(self):
        if self._q_tb is not None: self._q_tb._q_item_ch(self)
    def text(self): return self._q_d.get(0, "")
    def setText(self, t): self.setData(0, str(t))
    def data(self, role): return self._q_d.get(int(role))
    def setData(self, role, v): r = int(role); r = 0 if r == 2 else r; self._q_d[r] = v if r else str(v); self._q_ch()
    def setTextAlignment(self, a): self._q_al = int(a); self._q_ch()
    def textAlignment(self): return self._q_al
    def setFont(self, f): self._q_bold, self._q_ital = f.bold(), f.italic(); self._q_ch()
    def font(self): f = QFont(); f.setBold(self._q_bold); return f
    def setForeground(self, b): self._q_fg = QBrush(b).css(); self._q_ch()
    def setBackground(self, b): self._q_bg = QBrush(b).css(); self._q_ch()
    def foreground(self): return QBrush(QColor(self._q_fg)) if self._q_fg else QBrush()
    background = foreground
    def setToolTip(self, t): self._q_d[3] = t; self._q_ch()
    def toolTip(self): return self._q_d.get(3, "")
    def setIcon(self, i): self._q_ic = i; self._q_ch()
    def setFlags(self, f): self._q_f = int(f); self._q_ch()
    def flags(self): return Qt.ItemFlag(self._q_f)
    def setCheckState(self, s): self._q_ck = int(s); self._q_ch()
    def checkState(self): return Qt.CheckState(self._q_ck or 0)
    def setSizeHint(self, _q_s): pass
    def setStatusTip(self, _q_t): pass
    def row(self): return next((r for r, row in enumerate(self._q_tb._q_cells) if self in row), -1) if self._q_tb else -1
    def column(self): r = self.row(); return self._q_tb._q_cells[r].index(self) if r >= 0 else -1
    def tableWidget(self): return self._q_tb
    def isSelected(self): return self._q_tb is not None and (self.row(), self.column()) in self._q_tb._q_sel
    def setSelected(self, on): t = self._q_tb; k = (self.row(), self.column()); t._q_sel.add(k) if on else t._q_sel.discard(k); t._q_dirt()
    def clone(self): i = QTableWidgetItem(); i.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_q_tb"}); i._q_d = dict(self._q_d); return i
    def _q_cell(self):
        ic = self._q_ic.pixmap(QSize(16, 16))._q_ref() if self._q_ic is not None and not self._q_ic.isNull() else 0
        c = [self.text(), self._q_al, (1 if self._q_bold else 0) | (2 if self._q_ital else 0), self._q_fg or 0, self._q_bg or 0, self._q_f, self._q_ck if self._q_ck is not None else -1, ic, self._q_d.get(3) or 0]
        while c and c[-1] in (0, -1) and len(c) > 1 and not (c[-1] == -1 and len(c) != 7): c.pop()
        return c


@enums
class QHeaderView(QWidget):
    sectionClicked = Signal(int)
    sectionResized = Signal(int, int, int)
    sectionDoubleClicked = Signal(int)
    def __init__(self, o, view): self._q_o, self._q_view_, self._q_modes, self._q_mode, self._q_w, self._q_def, self._q_last, self._q_hids, self._q_min_ = o, view, {}, 0, {}, 100 if o == "h" else 30, False, set(), 20; super().__init__(None)
    def _q_dirt(self): self._q_view_._q_dirt()
    def setSectionResizeMode(self, *a):
        if len(a) == 1: self._q_mode = int(a[0]); self._q_modes.clear()
        else: self._q_modes[a[0]] = int(a[1])
        self._q_dirt()
    def sectionResizeMode(self, i): return QHeaderView.ResizeMode(self._q_modes.get(i, self._q_mode))
    def setStretchLastSection(self, on): self._q_last = bool(on); self._q_dirt()
    def resizeSection(self, i, w): self._q_w[i] = int(w); self._q_dirt()
    def sectionSize(self, i):
        g = bridge.ask("cols", self._q_view_._q_id) if self._q_o == "h" and self._q_view_._q_id in _mounted and self._q_view_.isVisible() else None
        return round(g[i]) if g and i < len(g) else self._q_w.get(i, self._q_def)
    def sectionPosition(self, i): return sum(self.sectionSize(k) for k in range(i))
    def length(self): return sum(self.sectionSize(k) for k in range(self.count()))
    def count(self): return self._q_view_.columnCount() if self._q_o == "h" else self._q_view_.rowCount()
    def setDefaultSectionSize(self, n): self._q_def = n; self._q_dirt()
    def defaultSectionSize(self): return self._q_def
    def setMinimumSectionSize(self, n): self._q_min_ = n
    def setMaximumSectionSize(self, _q_n): pass
    def setSectionHidden(self, i, on): self._q_hids.add(i) if on else self._q_hids.discard(i); self._q_dirt()
    def hideSection(self, i): self.setSectionHidden(i, True)
    def isSectionHidden(self, i): return i in self._q_hids
    def setDefaultAlignment(self, a): self._q_al = int(a); self._q_dirt()
    def setHighlightSections(self, _q_on): pass
    def setSectionsClickable(self, _q_on): pass
    def setSectionsMovable(self, _q_on): pass
    def setSortIndicatorShown(self, _q_on): pass
    def setCascadingSectionResizes(self, _q_on): pass
    def resizeSections(self, *_q_a): pass
    def setVisible(self, on): self._q_hid = not on; self._q_dirt()
    def _q_h(self): return {"m": [self._q_modes.get(i, self._q_mode) for i in range(self.count())] if self._q_o == "h" else self._q_mode, "w": dict(self._q_w), "d": self._q_def, "last": int(self._q_last), "hid": sorted(self._q_hids), "off": int(self._q_hid), "al": getattr(self, "_q_al", 0)}


@enums
class QAbstractItemView(QAbstractScrollArea):
    clicked = Signal(object)
    doubleClicked = Signal(object)
    activated = Signal(object)
    _q_alt, _q_edit_, _q_selm, _q_selb, _q_wrapw = False, 11, 3, 0, True
    _q_dg = None  # an item delegate: one with a paint() of its own draws every cell
    def _q_draws(self): return self._q_dg is not None and _q_own(type(self._q_dg), "paint")
    def _q_option(self, r, c, w, h):
        o = QStyleOptionViewItem(); o.rect = QRect(0, 0, int(w), int(h)); o.font = self.font(); o.palette = self.palette(); o.state = QStyle.StateFlag.State_Enabled
        return o
    def _q_cell_ops(self, r, c, w, h, on, hover=False):
        o = self._q_option(r, c, w, h)
        if on: o.state |= QStyle.StateFlag.State_Selected
        if hover: o.state |= QStyle.StateFlag.State_MouseOver
        dev = _CellPaper(self); p = QPainter(dev); self._q_dg.paint(p, o, _ViewIndex(self, r, c)); p.end()
        return dev._q_painted
    def _q_sync(self):
        super()._q_sync()
        if self._q_draws(): self._q_draw_cells()
    def setAlternatingRowColors(self, on): self._q_alt = bool(on); self._q_dirt()
    def setEditTriggers(self, t): self._q_edit_ = int(t); self._q_dirt()
    def editTriggers(self): return QAbstractItemView.EditTrigger(self._q_edit_)
    def setSelectionMode(self, m): self._q_selm = int(m); self._q_dirt()
    def setSelectionBehavior(self, b): self._q_selb = int(b); self._q_dirt()
    def setWordWrap(self, on): self._q_wrapw = bool(on); self._q_dirt()
    def setTextElideMode(self, _q_m): pass
    def setVerticalScrollMode(self, _q_m): pass
    def setHorizontalScrollMode(self, _q_m): pass
    def setIconSize(self, _q_s): pass
    def setDragDropMode(self, _q_m): pass
    def setDragEnabled(self, _q_on): pass
    def setTabKeyNavigation(self, _q_on): pass
    def setItemDelegate(self, d): self._q_dg = d; self._q_watch = True; self._q_dirt()
    def itemDelegate(self, *_q_a): return self._q_dg
    def setItemDelegateForColumn(self, *_q_a): pass
    def setAutoScroll(self, _q_on): pass
    def scrollToTop(self): self.verticalScrollBar().setValue(0)
    def scrollToBottom(self): self.verticalScrollBar().setValue(10**7)
    def setUniformItemSizes(self, _q_on): pass
    def setSpacing(self, _q_n): pass
    def selectionModel(self): return self
    def sizeHintForColumn(self, _q_c): return 100
    def sizeHintForRow(self, _q_r): return 24
    def _q_spec(self): return super()._q_spec() | {"alt": int(self._q_alt), "edt": self._q_edit_, "selm": self._q_selm, "selb": self._q_selb, "ww": int(self._q_wrapw)}


class _CellPaper:
    """What a delegate paints a cell on."""
    def __init__(self, view): self._q_painted, self._q_v = [], view
    def font(self): return self._q_v.font()


class _ViewIndex(QtCore.QModelIndex):
    """A cell of a table or list for its delegate."""
    def __init__(self, view, r, c): super().__init__(r, c); self._q_v = view
    def _q_item(self): v = self._q_v; return v.item(self.r) if isinstance(v, QListWidget) else v.item(self.r, self.c)
    def siblingAtColumn(self, c): return _ViewIndex(self._q_v, self.r, c)
    def data(self, role=0):
        i, role = self._q_item(), int(role)
        if i is None: return None
        if role == 1: return i._q_ic
        if role == 6: return i.font()
        if role == 7: return i._q_al or None
        if role == 9: return i.foreground() if i._q_fg else None
        return i.data(role)


class QTableView(QAbstractItemView): pass


class QTableWidget(QTableView):
    cellChanged = Signal(int, int)
    itemChanged = Signal(object)
    cellClicked = Signal(int, int)
    cellDoubleClicked = Signal(int, int)
    cellEntered = Signal(int, int)
    cellActivated = Signal(int, int)
    cellPressed = Signal(int, int)
    itemClicked = Signal(object)
    itemDoubleClicked = Signal(object)
    itemActivated = Signal(object)
    itemSelectionChanged = Signal()
    currentCellChanged = Signal(int, int, int, int)
    currentItemChanged = Signal(object, object)
    _q_kind = "table"
    def __init__(self, *a, **kw):
        n = [v for v in a if isinstance(v, int)]
        self._q_cells, self._q_nc, self._q_hl, self._q_vl, self._q_spans, self._q_sel, self._q_cc, self._q_grid = [], 0, {}, {}, {}, set(), (-1, -1), True
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
        self._q_hh, self._q_vh = QHeaderView("h", self), QHeaderView("v", self)
        self._q_focus_pol = 15
        if n: self.setColumnCount(n[1]); self.setRowCount(n[0])
    def _q_item_ch(self, it):
        self._q_dirt()
        if self._q_blocked: return
        if self.itemChanged.slots or self.cellChanged.slots:
            r = it.row()
            if r >= 0: self.itemChanged.emit(it); self.cellChanged.emit(r, it.column())
    def horizontalHeader(self): return self._q_hh
    def verticalHeader(self): return self._q_vh
    def rowCount(self): return len(self._q_cells)
    def columnCount(self): return self._q_nc
    def setRowCount(self, n):
        self._q_cells = self._q_cells[:n] + [[None] * self._q_nc for _ in range(n - len(self._q_cells))]
        self._q_sel = {k for k in self._q_sel if k[0] < n}; self._q_dirt()
    def setColumnCount(self, n): self._q_cells = [(r + [None] * n)[:n] for r in self._q_cells]; self._q_nc = n; self._q_dirt()
    def insertRow(self, r): self._q_cells.insert(r, [None] * self._q_nc); self._q_dirt()
    def removeRow(self, r): self._q_cells.pop(r); self._q_sel = set(); self._q_dirt()
    def insertColumn(self, c): [r.insert(c, None) for r in self._q_cells]; self._q_nc += 1; self._q_dirt()
    def removeColumn(self, c): [r.pop(c) for r in self._q_cells]; self._q_nc -= 1; self._q_dirt()
    def setItem(self, r, c, it):
        if 0 <= r < len(self._q_cells) and 0 <= c < self._q_nc: it._q_tb = self; self._q_cells[r][c] = it; self._q_item_ch(it)
    def item(self, r, c): return self._q_cells[r][c] if 0 <= r < len(self._q_cells) and 0 <= c < self._q_nc else None
    def takeItem(self, r, c): it = self._q_cells[r][c]; self._q_cells[r][c] = None; self._q_dirt(); return it
    def clearContents(self): self._q_cells = [[None] * self._q_nc for _ in self._q_cells]; self._q_dirt()
    def clear(self): self.clearContents(); self._q_hl, self._q_vl = {}, {}
    def setHorizontalHeaderLabels(self, ls): self._q_hl = {i: QTableWidgetItem(str(t)) for i, t in enumerate(ls)}; self._q_dirt()
    def setVerticalHeaderLabels(self, ls): self._q_vl = {i: QTableWidgetItem(str(t)) for i, t in enumerate(ls)}; self._q_dirt()
    def setHorizontalHeaderItem(self, i, it): self._q_hl[i] = it; self._q_dirt()
    def setVerticalHeaderItem(self, i, it): self._q_vl[i] = it; self._q_dirt()
    def horizontalHeaderItem(self, i): return self._q_hl.get(i)
    def verticalHeaderItem(self, i): return self._q_vl.get(i)
    def setSpan(self, r, c, rs, cs): self._q_spans[(r, c)] = (rs, cs); self._q_dirt()
    def clearSpans(self): self._q_spans = {}; self._q_dirt()
    def rowSpan(self, r, c): return self._q_spans.get((r, c), (1, 1))[0]
    def columnSpan(self, r, c): return self._q_spans.get((r, c), (1, 1))[1]
    def setColumnWidth(self, c, w): self._q_hh.resizeSection(c, w)
    def columnWidth(self, c): return self._q_hh.sectionSize(c)
    def setRowHeight(self, r, h): self._q_vh._q_w[r] = int(h); self._q_dirt()
    def rowHeight(self, r): return self._q_vh._q_w.get(r, self._q_vh._q_def)
    def setRowHidden(self, r, on): self._q_vh.setSectionHidden(r, on)
    def isRowHidden(self, r): return r in self._q_vh._q_hids
    def setColumnHidden(self, c, on): self._q_hh.setSectionHidden(c, on)
    def isColumnHidden(self, c): return c in self._q_hh._q_hids
    def resizeRowsToContents(self): self._q_fit = True; self._q_dirt()
    def resizeRowToContents(self, _q_r): pass
    def resizeColumnsToContents(self): [self._q_hh._q_modes.setdefault(i, 3) for i in range(self._q_nc)]; self._q_dirt()
    def resizeColumnToContents(self, c): self._q_hh._q_modes[c] = 3; self._q_dirt()
    def setShowGrid(self, on): self._q_grid = bool(on); self._q_dirt()
    def setSortingEnabled(self, _q_on): pass
    def setCornerButtonEnabled(self, _q_on): pass
    def sortItems(self, *_q_a): pass
    def currentRow(self): return self._q_cc[0]
    def currentColumn(self): return self._q_cc[1]
    def currentItem(self): return self.item(*self._q_cc)
    def currentIndex(self): return QtCore.QModelIndex(*self._q_cc)
    def _q_current(self, r, c):
        o, self._q_cc = self._q_cc, (r, c)
        if o != (r, c): self.currentCellChanged.emit(r, c, *o); self.currentItemChanged.emit(self.item(r, c), self.item(*o))
    def setCurrentCell(self, r, c, *_q_a): self._q_cells_sel({(r, c)}); self._q_current(r, c)
    def setCurrentItem(self, it): it is not None and self.setCurrentCell(it.row(), it.column())
    def _q_cells_sel(self, s):
        if self._q_selb == 1: s = {(r, c) for r, _ in s for c in range(self._q_nc)}
        if s != self._q_sel: self._q_sel = s; self._q_dirt(); self.itemSelectionChanged.emit()
    def selectRow(self, r): self._q_cells_sel({(r, c) for c in range(self._q_nc)}); self._q_current(r, 0)
    def selectColumn(self, c): self._q_cells_sel({(r, c) for r in range(len(self._q_cells))})
    def selectAll(self): self._q_cells_sel({(r, c) for r in range(len(self._q_cells)) for c in range(self._q_nc)})
    def clearSelection(self): self._q_cells_sel(set())
    def selectedIndexes(self): return [QtCore.QModelIndex(r, c) for r, c in sorted(self._q_sel)]
    selectedRows = lambda self, *_q_a: [QtCore.QModelIndex(r, 0) for r in sorted({r for r, _ in self._q_sel})]
    def selectedItems(self): return [i for r, c in sorted(self._q_sel) if (i := self.item(r, c))]
    def scrollToItem(self, it, *_q_a): it is not None and self.isVisible() and (flush(), bridge.send("torow", self._q_mount(), it.row()))
    def editItem(self, it): self.isVisible() and (flush(), bridge.send("editcell", self._q_mount(), it.row(), it.column()))
    def setCellWidget(self, *_q_a): raise NotImplementedError("setCellWidget")
    def cellWidget(self, *_q_a): return None
    def itemAt(self, *_q_a): return None
    def _q_draw_cells(self):
        ws = bridge.ask("cols", self._q_id) or [self._q_hh._q_w.get(c, 100) for c in range(self._q_nc)]
        out = []
        for r, row in enumerate(self._q_cells):
            h, skip = self._q_vh._q_w.get(r, self._q_vh._q_def), 0
            for c, it in enumerate(row):
                if skip: skip -= 1; continue
                skip = self.columnSpan(r, c) - 1
                w = sum(ws[c:c + skip + 1])
                if it is not None and w > 0:
                    cut = c == 0 and QFontMetrics(self.font()).horizontalAdvance(it.text()) > w - 8
                    out.append([r, c, round(w), h, self._q_cell_ops(r, c, round(w), h, (r, c) in self._q_sel), 0, it.toolTip() or (it.text() if cut else "")])
        bridge.send("cells", self._q_id, out)
    def _q_spec(self):
        if self._q_draws():  # (rows as tall as the delegate wants them)
            for r in range(len(self._q_cells)):
                self._q_vh._q_w[r] = max([self._q_vh._q_min_] + [self._q_dg.sizeHint(self._q_option(r, c, 100, 30), _ViewIndex(self, r, c)).height() for c in range(self._q_nc) if self._q_cells[r][c] is not None])
        return super()._q_spec() | {"dg": int(self._q_draws()), "rows": [[(i._q_cell() if i is not None else 0) for i in r] for r in self._q_cells], "nc": self._q_nc, "hl": [self._q_hl[i]._q_cell() if i in self._q_hl else [str(i + 1)] for i in range(self._q_nc)],
                                  "vl": [self._q_vl[i]._q_cell() if i in self._q_vl else [str(i + 1)] for i in range(len(self._q_cells))] if not self._q_vh._q_hid else 0, "hh": self._q_hh._q_h(), "vh": self._q_vh._q_h(),
                                  "spans": [[*k, *v] for k, v in self._q_spans.items()], "sel": sorted(map(list, self._q_sel)), "grid": int(self._q_grid), "fit": int(getattr(self, "_q_fit", False))}
    def _q_on(self, k, d):
        if k == "cell":
            r, c, mods = d
            it = self.item(r, c)
            if mods & 0x02000000 and self._q_cc[0] >= 0 and self._q_selm in (2, 3): a, b = self._q_cc; s = {(i, j) for i in range(min(a, r), max(a, r) + 1) for j in range(min(b, c), max(b, c) + 1)}
            elif mods & 0x04000000 and self._q_selm in (2, 3): s = self._q_sel ^ {(r, c)}
            else: s = {(r, c)}
            if self._q_selm: self._q_cells_sel(s)
            if not mods & 0x02000000: self._q_current(r, c)
            self.cellPressed.emit(r, c); self.cellClicked.emit(r, c)
            if it is not None: self.itemClicked.emit(it)
        elif k == "range": r0, c0, r1, c1 = d; self._q_cells_sel({(i, j) for i in range(min(r0, r1), max(r0, r1) + 1) for j in range(min(c0, c1), max(c0, c1) + 1)})
        elif k == "celldbl": self.cellDoubleClicked.emit(*d); (i := self.item(*d)) and self.itemDoubleClicked.emit(i)
        elif k == "celltext":
            r, c, t = d; it = self.item(r, c)
            if it is None: it = QTableWidgetItem(); it._q_tb = self; self._q_cells[r][c] = it
            it.setText(t)
        elif k == "cellcheck": r, c, on = d; self.item(r, c).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        elif k == "colw": self._q_hh._q_w[d[0]] = round(d[1]); self._q_hh.sectionResized.emit(d[0], 0, round(d[1]))
        elif k == "head": self._q_hh.sectionClicked.emit(d)
        else: super()._q_on(k, d)


@enums
class QListWidgetItem(QTableWidgetItem):
    _q_h = False
    def __init__(self, *a): super().__init__(*a); p = next((v for v in a if isinstance(v, QListWidget)), None); p and p.addItem(self)
    def setHidden(self, on): self._q_h = bool(on); self._q_ch()
    def isHidden(self): return self._q_h
    def setSelected(self, on): self._q_tb._q_pick({self._q_tb._q_its.index(self)} if on else set())
    def isSelected(self): return self._q_tb._q_its.index(self) in self._q_tb._q_ks
    def row(self): return self._q_tb._q_its.index(self)
    def listWidget(self): return self._q_tb


@enums
class QListView(QAbstractItemView): pass


class QListWidget(QListView):
    currentRowChanged = Signal(int)
    currentItemChanged = Signal(object, object)
    currentTextChanged = Signal(str)
    itemClicked = Signal(object)
    itemDoubleClicked = Signal(object)
    itemActivated = Signal(object)
    itemChanged = Signal(object)
    itemSelectionChanged = Signal()
    _q_kind = "list"
    def __init__(self, *a, **kw): self._q_its, self._q_r, self._q_ks = [], -1, set(); super().__init__(*a, **kw); self._q_selm = 1; self._q_focus_pol = 15
    def _q_item_ch(self, it): self._q_dirt(); self.itemChanged.emit(it)
    def addItem(self, i): self.insertItem(len(self._q_its), i)
    def addItems(self, l): [self.addItem(t) for t in l]
    def insertItem(self, k, i): i = QListWidgetItem(i) if isinstance(i, str) else i; i._q_tb = self; self._q_its.insert(k, i); self._q_dirt()
    def takeItem(self, k): i = self._q_its.pop(k); self._q_ks = set(); self._q_r = min(self._q_r, len(self._q_its) - 1); self._q_dirt(); return i
    def clear(self): self._q_its, self._q_ks = [], set(); self._q_dirt(); o, self._q_r = self._q_r, -1; o != -1 and self.currentRowChanged.emit(-1)
    def count(self): return len(self._q_its)
    rowCount = count
    def item(self, k): return self._q_its[k] if 0 <= k < len(self._q_its) else None
    def row(self, i): return self._q_its.index(i) if i in self._q_its else -1
    def currentRow(self): return self._q_r
    def currentItem(self): return self.item(self._q_r)
    def _q_pick(self, s): s != self._q_ks and (setattr(self, "_q_ks", s), self._q_dirt(), self.itemSelectionChanged.emit())
    def setCurrentRow(self, k):
        o = self._q_r
        if k != o:
            self._q_r = k; self._q_pick({k} if k >= 0 else set()); self._q_dirt()
            self.currentRowChanged.emit(k); self.currentItemChanged.emit(self.item(k), self.item(o)); self.currentTextChanged.emit(self.item(k).text() if self.item(k) else "")
    def setCurrentItem(self, i): self.setCurrentRow(self.row(i))
    def selectedItems(self): return [self._q_its[k] for k in sorted(self._q_ks)]
    def clearSelection(self): self._q_pick(set())
    def findItems(self, t, *_q_f): return [i for i in self._q_its if i.text() == t]
    def scrollToItem(self, i, *_q_a): self.isVisible() and (flush(), bridge.send("torow", self._q_mount(), self.row(i)))
    def setItemWidget(self, *_q_a): raise NotImplementedError("setItemWidget")
    def _q_heights(self): return [self._q_dg.sizeHint(self._q_option(r, 0, 100, 30), _ViewIndex(self, r, 0)).height() for r in range(len(self._q_its))]
    def _q_draw_cells(self):
        g = bridge.ask("viewport", self._q_id); w = round(g[0]) if g else self._q_wh_known()[0]
        if w <= 0: return
        out = []
        for r, (it, h) in enumerate(zip(self._q_its, self._q_heights())):
            if not it._q_h: out.append([r, 0, w, h, self._q_cell_ops(r, 0, w, h, r in self._q_ks), self._q_cell_ops(r, 0, w, h, r in self._q_ks, True), it.toolTip() or it.text()])
        bridge.send("cells", self._q_id, out)
    def _q_spec(self): return super()._q_spec() | {"dg": int(self._q_draws()), "rh": self._q_heights() if self._q_draws() else 0, "rows": [[i._q_cell(), int(i._q_h)] for i in self._q_its], "sel": sorted(self._q_ks), "k": self._q_r}
    def _q_on(self, k, d):
        if k == "row":
            r, mods = d
            if mods & 0x04000000 and self._q_selm in (2, 3): self._q_pick(self._q_ks ^ {r}); self._q_r = r
            elif mods & 0x02000000 and self._q_selm in (2, 3): self._q_pick(set(range(min(self._q_r, r), max(self._q_r, r) + 1)))
            else: self.setCurrentRow(r); self._q_pick({r})
            self.itemClicked.emit(self._q_its[r])
        elif k == "rowdbl": self.itemDoubleClicked.emit(self._q_its[d]); self.itemActivated.emit(self._q_its[d])
        elif k == "rowcheck": self._q_its[d[0]].setCheckState(Qt.CheckState.Checked if d[1] else Qt.CheckState.Unchecked)
        else: super()._q_on(k, d)


@enums
class QTreeWidgetItem(_Item):
    def __init__(self, *a):
        super().__init__(); self._q_k, self._q_pi, self._q_tr, self._q_x, self._q_h, self._q_c, self._q_cd = [], None, None, False, False, {}, {}
        for v in a:
            if isinstance(v, (list, tuple)): self._q_c = {i: str(t) for i, t in enumerate(v)}
            elif isinstance(v, QTreeWidget): v.addTopLevelItem(self)
            elif isinstance(v, QTreeWidgetItem): v.addChild(self)
    def _q_ch(self): t = self.treeWidget(); t and t._q_dirt()
    def treeWidget(self):
        i = self
        while i._q_pi is not None: i = i._q_pi
        return i._q_tr
    def text(self, c): return self._q_c.get(c, "")
    def setText(self, c, t): self._q_c[c] = str(t); self._q_ch()
    def data(self, c, role): return self._q_cd.get((c, int(role))) if int(role) else self.text(c)
    def setData(self, c, role, v): self._q_cd[(c, int(role))] = v
    def setFont(self, _q_c, f): self._q_bold = f.bold(); self._q_ch()
    def font(self, _q_c): f = QFont(); f.setBold(self._q_bold); return f
    def setForeground(self, _q_c, b): self._q_fg = QBrush(b).css(); self._q_ch()
    def setBackground(self, _q_c, b): self._q_bg = QBrush(b).css(); self._q_ch()
    def setToolTip(self, _q_c, t): self._q_d[3] = t; self._q_ch()
    def setIcon(self, _q_c, i): self._q_ic = i; self._q_ch()
    def setTextAlignment(self, _q_c, a): self._q_al = int(a)
    def setFlags(self, f): self._q_f = int(f); self._q_ch()
    def flags(self): return Qt.ItemFlag(self._q_f)
    def setCheckState(self, _q_c, s): self._q_ck = int(s); self._q_ch()
    def checkState(self, _q_c): return Qt.CheckState(self._q_ck or 0)
    def addChild(self, i): i._q_pi = self; self._q_k.append(i); self._q_ch()
    def addChildren(self, l): [self.addChild(i) for i in l]
    def child(self, i): return self._q_k[i] if 0 <= i < len(self._q_k) else None
    def childCount(self): return len(self._q_k)
    def takeChildren(self): k, self._q_k = self._q_k, []; self._q_ch(); return k
    def removeChild(self, i): self._q_k.remove(i); self._q_ch()
    def indexOfChild(self, i): return self._q_k.index(i)
    def parent(self): return self._q_pi
    def setExpanded(self, on): self._q_x = bool(on); self._q_ch()
    def isExpanded(self): return self._q_x
    def setHidden(self, on): self._q_h = bool(on); self._q_ch()
    def isHidden(self): return self._q_h
    def setSelected(self, on): t = self.treeWidget(); t.setCurrentItem(self) if on else None
    def setFirstColumnSpanned(self, _q_on): pass
    def setExpanded_(self): pass


class QTreeView(QAbstractItemView): pass


class QTreeWidget(QTreeView):
    itemClicked = Signal(object, int)
    itemDoubleClicked = Signal(object, int)
    itemActivated = Signal(object, int)
    itemChanged = Signal(object, int)
    itemExpanded = Signal(object)
    itemCollapsed = Signal(object)
    itemSelectionChanged = Signal()
    currentItemChanged = Signal(object, object)
    _q_kind = "tree"
    def __init__(self, *a, **kw): self._q_top, self._q_cit, self._q_hdr, self._q_nc, self._q_deco = [], None, None, 1, True; super().__init__(*a, **kw); self._q_hh = QHeaderView("h", self); self._q_hh._q_last = True; self._q_hoff = False; self._q_wrapw = False; self._q_focus_pol = 15
    def addTopLevelItem(self, i): i._q_tr = self; self._q_top.append(i); self._q_dirt()
    def addTopLevelItems(self, l): [self.addTopLevelItem(i) for i in l]
    def topLevelItem(self, i): return self._q_top[i] if 0 <= i < len(self._q_top) else None
    def topLevelItemCount(self): return len(self._q_top)
    def invisibleRootItem(self): r = QTreeWidgetItem(); r._q_k = self._q_top; r._q_tr = self; return r
    def clear(self): self._q_top, self._q_cit = [], None; self._q_dirt()
    def setHeaderHidden(self, on): self._q_hoff = bool(on); self._q_dirt()
    def setHeaderLabels(self, l): self._q_hdr = list(l); self._q_nc = len(l); self._q_dirt()
    def setHeaderLabel(self, t): self.setHeaderLabels([t])
    def header(self): return self._q_hh
    def setColumnCount(self, n): self._q_nc = n; self._q_dirt()
    def columnCount(self): return self._q_nc
    def setColumnWidth(self, c, w): self._q_hh.resizeSection(c, w)
    def resizeColumnToContents(self, _q_c): pass
    def setRootIsDecorated(self, on): self._q_deco = bool(on); self._q_dirt()
    def setIndentation(self, _q_n): pass
    def setAnimated(self, _q_on): pass
    def setExpandsOnDoubleClick(self, _q_on): pass
    def setUniformRowHeights(self, _q_on): pass
    def currentItem(self): return self._q_cit
    def setCurrentItem(self, i, *_q_a):
        if i is not self._q_cit:
            o, self._q_cit = self._q_cit, i
            p = i._q_pi if i is not None else None
            while p is not None: p._q_x = True; p = p._q_pi
            self._q_dirt(); self.currentItemChanged.emit(i, o); self.itemSelectionChanged.emit()
    def selectedItems(self): return [self._q_cit] if self._q_cit is not None else []
    def scrollToItem(self, i, *_q_a): self.isVisible() and (flush(), bridge.send("torow", self._q_mount(), id(i)))
    def _q_all(self, l=None):
        for i in self._q_top if l is None else l: yield i; yield from self._q_all(i._q_k)
    def expandAll(self): [setattr(i, "_q_x", True) for i in self._q_all()]; self._q_dirt()
    def collapseAll(self): [setattr(i, "_q_x", False) for i in self._q_all()]; self._q_dirt()
    def expandItem(self, i): i.setExpanded(True)
    def findItems(self, t, *_q_f): return [i for i in self._q_all() if i.text(0) == t]
    def _q_spec(self):
        self._q_m_ = {}
        def row(i):
            self._q_m_[id(i)] = i
            return [id(i), [i.text(c) for c in range(self._q_nc)], int(i._q_x), (1 if i._q_bold else 0), i._q_fg or 0, i._q_f, i._q_d.get(3) or 0, [row(k) for k in i._q_k if not k._q_h], i._q_ck if i._q_ck is not None else -1]
        return super()._q_spec() | {"rows": [row(i) for i in self._q_top if not i._q_h], "k": id(self._q_cit) if self._q_cit is not None else 0, "hoff": int(self._q_hoff), "hdr": self._q_hdr or ["1"], "deco": int(self._q_deco), "nc": self._q_nc}
    def _q_on(self, k, d):
        i = self._q_m_.get(d if not isinstance(d, list) else d[0]) if d is not None and k != "scrolled" else None
        if k == "row" and i is not None: self.setCurrentItem(i); self._q_sent["k"] = id(i); self.itemClicked.emit(i, 0)
        elif k == "rowdbl" and i is not None: self.itemDoubleClicked.emit(i, 0); self.itemActivated.emit(i, 0)
        elif k == "fold" and i is not None: i._q_x = bool(d[1]); self._q_sent.pop("rows", None); (self.itemExpanded if i._q_x else self.itemCollapsed).emit(i); self._q_dirt()
        elif k == "rowcheck" and i is not None: i._q_ck = 2 if d[1] else 0; self._q_dirt(); self.itemChanged.emit(i, 0)
        else: super()._q_on(k, d)


# ------------------------------------------------------------------ menus
class QMenu(QWidget):
    aboutToShow = Signal()
    aboutToHide = Signal()
    triggered = Signal(object)
    hovered = Signal(object)
    _q_kind = "menu"
    def __init__(self, *a, **kw):
        self._q_mt = next((v for v in a if isinstance(v, str)), ""); self._q_ract, self._q_anchor, self._q_mic, self._q_loop, self._q_res, self._q_parent_menu = None, None, None, None, None, None
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
        self._q_flags = 9
        self._q_mact = None
    def isWindow(self): return True
    def title(self): return self._q_mt
    def setTitle(self, t): self._q_mt = t
    def setIcon(self, i): self._q_mic = i
    def addSection(self, *a): x = self.addSeparator(); x._q_text = next((v for v in a if isinstance(v, str)), ""); x._q_sec = True; self._q_dirt(); return x
    def addMenu(self, *a):
        m = a[0] if isinstance(a[0], QMenu) else QMenu(a[-1], self)
        act = QAction(m._q_mt, self); act._q_menu = m; m._q_parent_menu = self; self.addAction(act); m._q_mact = act
        return m if not isinstance(a[0], QMenu) else act
    def menuAction(self): return self._q_mact or QAction(self._q_mt, self)
    def clear(self): self._q_acts.clear(); self._q_dirt()
    def isEmpty(self): return not self._q_acts
    def activeAction(self): return self._q_ract
    def setActiveAction(self, a): self._q_ract = a
    def setToolTipsVisible(self, _q_on): pass
    def setTearOffEnabled(self, _q_on): pass
    def setDefaultAction(self, _q_a): pass
    def actionAt(self, _q_p): return self._q_ract
    def _q_open_at(self, w): self.popup(w.mapToGlobal(QPoint(0, w.height())))
    def popup(self, pos, *_q_a):
        self._q_pos = [pos.x(), pos.y()]
        self.aboutToShow.emit()
        self.show()
    def exec(self, pos=None, *_q_a):
        self._q_loop, self._q_res = QEventLoop(), None
        self.popup(pos or QCursor.pos())
        if self._q_shown: self._q_loop.exec()
        return self._q_res
    exec_ = exec
    def setVisible(self, on):
        was = self._q_shown
        super().setVisible(on)
        if was and not on:
            self.aboutToHide.emit()
            if self._q_loop is not None: self._q_loop.quit()
    def _q_items(self):
        out = []
        for i, a in enumerate(self._q_acts):
            if not a._q_vis: continue
            ic = a._q_icon.pixmap(QSize(16, 16))._q_ref() if a._q_icon is not None and not a._q_icon.isNull() else 0
            out.append([i, a._q_text.replace("&", ""), int(a._q_sep), int(a._q_ck), int(a._q_on), int(a._q_en), ic, a._q_menu._q_items() if a._q_menu is not None else 0, a._q_tip, a._q_key.t if a._q_key else "", int(bool(a._q_font and a._q_font.bold()))])
        return out
    def _q_spec(self): return super()._q_spec() | {"items": self._q_items()}
    def _q_on(self, k, d):
        m = self
        for i in d[:-1]: m = m._q_acts[i]._q_menu
        a = m._q_acts[d[-1]]
        m._q_ract = a
        if k == "hover": m.hovered.emit(a); a.hovered.emit(); return
        m.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease))
        self._q_dirt()
    def mouseReleaseEvent(self, _e):
        """(called with the entry under the mouse; the program's menus that stay open override it)"""
        a = self._q_ract
        self._q_fired = a
        top = self
        while top._q_parent_menu is not None: top = top._q_parent_menu
        if a is not None and a._q_en:
            top._q_res = a
            top.hide()
            a.trigger(); self.triggered.emit(a)
    def event(self, e): return super().event(e)


# ------------------------------------------------------------------ dialogs
@enums
class QDialog(QWidget):
    accepted = Signal()
    rejected = Signal()
    finished = Signal(int)
    _q_dloop = None
    def __init__(self, parent=None, flags=None, **kw): self._q_modal, self._q_res = False, 0; super().__init__(parent, flags or 3, **kw)
    def isWindow(self): return True
    def setModal(self, on): self._q_modal = bool(on)
    def isModal(self): return self._q_modal
    def exec(self):
        self._q_modal, self._q_res, self._q_dloop = True, 0, QEventLoop()
        self.show()
        if self._q_dloop is not None: self._q_dloop.exec()
        return self._q_res
    exec_ = exec
    def open(self): self._q_modal = True; self.show()
    def done(self, r):
        self._q_res = int(r)
        self.hide()
        if self._q_dloop is not None: l, self._q_dloop = self._q_dloop, None; l.quit()
        self.finished.emit(self._q_res)
        (self.accepted if r == 1 else self.rejected).emit() if r in (0, 1) else None
    def accept(self): self.done(1)
    def reject(self): self.done(0)
    def result(self): return self._q_res
    def setResult(self, r): self._q_res = r
    def setSizeGripEnabled(self, _q_on): pass
    def closeEvent(self, e): self.reject() if self._q_shown else None


_BTN = {"Ok": ("OK", 0), "Save": ("Save", 0), "SaveAll": ("Save All", 0), "Open": ("Open", 0), "Yes": ("Yes", 5), "YesToAll": ("Yes to All", 5), "No": ("No", 6), "NoToAll": ("No to All", 6), "Abort": ("Abort", 1), "Retry": ("Retry", 0),
        "Ignore": ("Ignore", 0), "Close": ("Close", 1), "Cancel": ("Cancel", 1), "Discard": ("Don't Save", 2), "Help": ("Help", 4), "Apply": ("Apply", 8), "Reset": ("Reset", 7), "RestoreDefaults": ("Restore Defaults", 7)}
_ORDER = {7: 0, 4: 1, 3: 3, 0: 4, 5: 4, 2: 5, 6: 6, 1: 8, 8: 7}  # (Windows: … | Yes/OK | Don't Save | No | Apply | Cancel)


@enums
class QDialogButtonBox(QWidget):
    clicked = Signal(object)
    accepted = Signal()
    rejected = Signal()
    helpRequested = Signal()
    _q_pol = (_q_P.Expanding, _q_P.Fixed)
    def __init__(self, *a, **kw):
        self._q_b = []
        super().__init__(next((v for v in a if isinstance(v, QWidget)), None), **kw)
        self._q_row = QHBoxLayout(self); self._q_row.setContentsMargins(0, 0, 0, 0)
        std = next((v for v in a if isinstance(v, QDialogButtonBox.StandardButton)), None)
        if std is not None: self.setStandardButtons(std)
    def setStandardButtons(self, f):
        self._q_b = [b for b in self._q_b if b[2] is None]
        for n, (_q_t, _q_r) in _BTN.items():
            s = getattr(QDialogButtonBox.StandardButton, n, None)
            if s is not None and int(f) & int(s): self.addButton(s)
        self._q_lay_out()
    def addButton(self, *a):
        v = a[0]
        if isinstance(v, QDialogButtonBox.StandardButton):
            t, r = _BTN[v.name]; b, std = QPushButton(t), v
        else:
            b, std = (v if isinstance(v, QAbstractButton) else QPushButton(v)), None; r = int(a[1])
        self._q_b.append((b, r, std))
        if r in (0, 5) and not any(x.isDefault() for x, *_ in self._q_b if isinstance(x, QPushButton)) and isinstance(b, QPushButton): b.setDefault(True)
        b.clicked.connect(lambda *_: self._q_hit(b, r))
        self._q_lay_out()
        return b
    def _q_hit(self, b, r):
        self.clicked.emit(b)
        if r in (0, 5): self.accepted.emit()
        elif r in (1, 6): self.rejected.emit()
        elif r == 4: self.helpRequested.emit()
    def _q_lay_out(self):
        l = self._q_row; l._q_its.clear()
        left = [x for x in self._q_b if x[1] in (7, 4)]
        for b, *_ in left: l.addWidget(b)
        l.addStretch(1)
        for b, *_ in sorted((x for x in self._q_b if x not in left), key=lambda x: _ORDER.get(x[1], 4)): l.addWidget(b)
    def button(self, s): return next((b for b, _q_r, k in self._q_b if k is not None and int(k) == int(s)), None)
    def buttons(self): return [b for b, *_ in self._q_b]
    def buttonRole(self, x): return QDialogButtonBox.ButtonRole(next(r for b, r, _q_k in self._q_b if b is x))
    def standardButton(self, x): return next((k for b, _q_r, k in self._q_b if b is x and k is not None), QDialogButtonBox.StandardButton(0))
    def removeButton(self, x): self._q_b = [e for e in self._q_b if e[0] is not x]; x.setParent(None); self._q_lay_out()
    def clear(self): self._q_b = []; self._q_lay_out()
    def setCenterButtons(self, _q_on): pass
    def setOrientation(self, _q_o): pass


@enums
class QMessageBox(QDialog):
    buttonClicked = Signal(object)
    def __init__(self, *a, parent=None, **kw):
        self._q_ico, self._q_title0, self._q_tx, std = 0, "", "", None
        s = [v for v in a if isinstance(v, str)]
        for v in a:
            if isinstance(v, QMessageBox.Icon): self._q_ico = int(v)
            elif isinstance(v, QMessageBox.StandardButton): std = v
            elif isinstance(v, QWidget): parent = v
        super().__init__(parent, **kw)
        g = QGridLayout(self); g.setHorizontalSpacing(14); g.setVerticalSpacing(10)
        self._q_il, self._q_tl, self._q_inf, self._q_det = QLabel(), QLabel(), QLabel(), None
        for l in (self._q_tl, self._q_inf): l.setWordWrap(True); l.setMinimumWidth(260); l.setMaximumWidth(560); l.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._q_inf.hide()
        g.addWidget(self._q_il, 0, 0, 2, 1, Qt.AlignmentFlag.AlignTop); g.addWidget(self._q_tl, 0, 1); g.addWidget(self._q_inf, 1, 1)
        self._q_bb = QDialogButtonBox(); g.addWidget(self._q_bb, 3, 0, 1, 2); self._q_g = g
        self._q_hit_b, self._q_esc = None, None
        if s: self.setWindowTitle(s[0])
        if len(s) > 1: self.setText(s[1])
        self.setIcon(self._q_ico)
        self._q_std = False
        if std is not None: self.setStandardButtons(std)
    def setIcon(self, i):
        self._q_ico = int(i); n = {1: "SP_MessageBoxInformation", 2: "SP_MessageBoxWarning", 3: "SP_MessageBoxCritical", 4: "SP_MessageBoxQuestion"}.get(self._q_ico)
        self._q_il.setPixmap(_q_style.standardPixmap(QStyle.StandardPixmap[n])) if n else None; self._q_il.setVisible(bool(n))
    def setIconPixmap(self, p): self._q_il.setPixmap(p); self._q_il.show()
    def setText(self, t): self._q_tl.setText(t)
    def text(self): return self._q_tl.text()
    def setInformativeText(self, t): self._q_inf.setText(t); self._q_inf.setVisible(bool(t))
    def informativeText(self): return self._q_inf.text()
    def setDetailedText(self, t):
        if self._q_det is None: self._q_det = QPlainTextEdit(); self._q_det.setReadOnly(True); self._q_det.setMinimumSize(420, 160); self._q_g.addWidget(self._q_det, 4, 0, 1, 2)
        self._q_det.setPlainText(t); self._q_det.setVisible(bool(t))
    def setTextFormat(self, f): self._q_tl.setTextFormat(f)
    def setTextInteractionFlags(self, f): self._q_tl.setTextInteractionFlags(f)
    def setCheckBox(self, c): self._q_cb = c; self._q_g.addWidget(c, 2, 1)
    def checkBox(self): return getattr(self, "_q_cb", None)
    def _q_wire(self, b): b.clicked.connect(lambda *_: self._q_chosen(b)); return b
    def setStandardButtons(self, f): self._q_std = True; self._q_bb.setStandardButtons(QDialogButtonBox.StandardButton(int(f))); [self._q_wire(b) for b in self._q_bb.buttons()]
    def addButton(self, *a):
        self._q_std = True
        a = [QDialogButtonBox.StandardButton(int(v)) if isinstance(v, QMessageBox.StandardButton) else int(v) if isinstance(v, QMessageBox.ButtonRole) else v for v in a]
        return self._q_wire(self._q_bb.addButton(*a))
    def button(self, s): return self._q_bb.button(s)
    def buttons(self): return self._q_bb.buttons()
    def _q_b_of(self, b): return b if isinstance(b, QAbstractButton) else self._q_bb.button(b)
    def setDefaultButton(self, b): [x.setDefault(False) for x in self._q_bb.buttons()]; (x := self._q_b_of(b)) is not None and x.setDefault(True)
    def setEscapeButton(self, b): self._q_esc = self._q_b_of(b)
    def clickedButton(self): return self._q_hit_b
    def standardButton(self, b): return QMessageBox.StandardButton(int(self._q_bb.standardButton(b)))
    def _q_chosen(self, b):
        self._q_hit_b = b; self.buttonClicked.emit(b)
        self.done(int(self._q_bb.standardButton(b)))
    def reject(self):
        bs = self._q_bb._q_b
        b = self._q_esc or next((x for x, r, _q_k in bs if r == 1), None) or next((x for x, r, _q_k in bs if r == 6), None) or (bs[0][0] if len(bs) == 1 else None)
        self._q_chosen(b) if b is not None else self.done(0)
    def exec(self):
        if not self._q_std: self.setStandardButtons(QMessageBox.StandardButton.Ok)
        return super().exec()
    def open(self): self._q_std or self.setStandardButtons(QMessageBox.StandardButton.Ok); super().open()
    def show(self): self._q_std or self.setStandardButtons(QMessageBox.StandardButton.Ok); super().show()


def _q_static(icon, std):
    def f(parent, title, text, buttons=None, default=None, *_q_a, defaultButton=None):
        b = QMessageBox(QMessageBox.Icon(icon), title, text, parent=parent)
        b.setStandardButtons(buttons if buttons is not None else std)
        if default or defaultButton: b.setDefaultButton(default or defaultButton)
        r = QMessageBox.StandardButton(b.exec()); b.deleteLater()
        return r
    f.__module__ = __name__
    return staticmethod(f)


QMessageBox.information = _q_static(1, QMessageBox.StandardButton.Ok)
QMessageBox.warning = _q_static(2, QMessageBox.StandardButton.Ok)
QMessageBox.critical = _q_static(3, QMessageBox.StandardButton.Ok)
QMessageBox.question = _q_static(4, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
QMessageBox.about = staticmethod(lambda p, t, x: QMessageBox.information(p, t, x))


FILES = {"in": "/files/in", "out": "/files/out"}  # chosen files are copied in here; files written to "out" are offered as downloads


@enums
class QFileDialog(QDialog):
    """Files of the user's computer: chosen by the page (copied to /files/in), written ones are downloaded by the browser."""
    @staticmethod
    def getOpenFileName(_q_p=None, title="", _q_dir="", flt="", *_q_a, **_q_k):
        r = _q_files(title, flt or _q_k.get("filter", ""), False)
        return (r[0], flt.split(";;")[0]) if r else ("", "")
    @staticmethod
    def getOpenFileNames(_q_p=None, title="", _q_dir="", flt="", *_q_a, **_q_k): r = _q_files(title, flt, True); return r, flt
    @staticmethod
    def getSaveFileName(p=None, title="", path="", flt="", sel="", *_q_a, **_q_k):
        import os
        kinds = [f for f in (flt or _q_k.get("filter", "")).split(";;") if f]
        d = QDialog(p); d.setWindowTitle(title or "Save"); v = QFormLayout(d)
        name = QLineEdit(os.path.basename(path.replace("\\", "/"))); name.setMinimumWidth(320); v.addRow("File name:", name)
        kind = QComboBox(); kind.addItems(kinds)
        first = sel or _q_k.get("selectedFilter", "")
        if first in kinds: kind.setCurrentText(first)
        if len(kinds) > 1: v.addRow("File type:", kind)
        note = QLabel("The browser puts the file into its download folder."); note.setObjectName("hint"); v.addRow(note)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); v.addRow(b)
        ext = lambda: (re.search(r"\*(\.\w+)", kind.currentText() if kinds else "") or [None, ""])[1]
        known = {e for f in kinds for e in re.findall(r"\*(\.\w+)", f)}
        def switch(*_):
            base, e = os.path.splitext(name.text())
            if (e in known or not e) and ext(): name.setText((base if e else name.text()) + ext())
        kind.currentIndexChanged.connect(switch)
        name.returnPressed.connect(d.accept)
        name.setFocus(); name.selectAll()
        ok = d.exec() == 1; d.deleteLater()
        t = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name.text().strip())
        b, e = os.path.splitext(t); t = b[:100].strip() + e[:20]  # (file systems end at 255 bytes)
        if not ok or not t: return "", ""
        if not os.path.splitext(t)[1]: t += ext()
        os.makedirs(FILES["out"], exist_ok=True)
        return f"{FILES['out']}/{t}", kind.currentText()
    @staticmethod
    def getExistingDirectory(_q_p=None, title="", *_q_a, **_q_k):
        """A folder to write into: comes back as one zip file."""
        import os
        t, ok = QInputDialog.getText(_q_p, title or "Folder", "Name of the folder (downloaded as one .zip file):", text="TorqueForge")
        if not ok or not t.strip(): return ""
        d = f"{FILES['out']}/{re.sub(r'[^\w .-]', '_', t.strip())[:100].strip('. ') or 'TorqueForge'}"
        os.makedirs(d, exist_ok=True)
        return d


def _q_files(title, flt, many):
    import os
    import shutil
    exts = sorted(set(re.findall(r"\*(\.\w+)", flt)))
    ev, got = QEventLoop(), []
    d = QDialog(QApplication.activeWindow()); d.setWindowTitle(title or "Open"); v = QVBoxLayout(d)
    v.addWidget(QLabel("Waiting for the choice of a file …"))
    b = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel); b.button(QDialogButtonBox.StandardButton.Open).setText("Choose file…"); v.addWidget(b)
    ask_ = lambda: bridge.send("pickfile", ",".join(exts), int(many))
    b.accepted.connect(ask_); b.rejected.connect(d.reject)
    _picked["f"] = lambda names: (got.extend(names), d.done(1) if names else d.done(0))
    ask_()
    d.exec(); d.deleteLater(); _picked["f"] = None
    return got


_picked: dict = {"f": None}


@enums
class QInputDialog(QDialog):
    @staticmethod
    def _q_run(p, title, label, w, value):
        d = QDialog(p); d.setWindowTitle(title); v = QVBoxLayout(d); l = QLabel(label); l.setWordWrap(True); v.addWidget(l); v.addWidget(w)
        b = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel); b.accepted.connect(d.accept); b.rejected.connect(d.reject); v.addWidget(b)
        w.setMinimumWidth(280); w.setFocus()
        ok = d.exec() == 1; r = value(); d.deleteLater()
        return r, ok
    @staticmethod
    def getText(p, title, label, _q_echo=None, text="", *_q_a, **_q_k): w = QLineEdit(text); r, ok = QInputDialog._q_run(p, title, label, w, w.text); return (r if ok else ""), ok
    @staticmethod
    def getMultiLineText(p, title, label, text="", *_q_a): w = QPlainTextEdit(); w.setPlainText(text); w.setMinimumHeight(180); r, ok = QInputDialog._q_run(p, title, label, w, w.toPlainText); return (r if ok else text), ok
    @staticmethod
    def getItem(p, title, label, items, cur=0, editable=True, *_q_a, **_q_k): w = QComboBox(); w.addItems(items); w.setCurrentIndex(cur); r, ok = QInputDialog._q_run(p, title, label, w, w.currentText); return r, ok
    @staticmethod
    def getInt(p, title, label, value=0, lo=-2147483647, hi=2147483647, step=1, *_q_a): w = QSpinBox(); w.setRange(lo, hi); w.setValue(value); w.setSingleStep(step); return QInputDialog._q_run(p, title, label, w, w.value)
    @staticmethod
    def getDouble(p, title, label, value=0, lo=-1e9, hi=1e9, dec=1, *_q_a, **_q_k): w = QDoubleSpinBox(); w.setDecimals(dec); w.setRange(lo, hi); w.setValue(value); return QInputDialog._q_run(p, title, label, w, w.value)


@enums
class QColorDialog(QDialog):
    @staticmethod
    def getColor(initial=None, parent=None, title="", *_q_a, **_q_k):
        w = _ColorInput(QColor(initial or "#ffffff").name())
        r, ok = QInputDialog._q_run(parent, title or "Select color", "Colour:", w, w.text)
        return QColor(r) if ok else QColor()


class _ColorInput(QLineEdit):
    _q_kind = "color"


class QProgressDialog(QDialog):
    canceled = Signal()
    def __init__(self, text="", cancel="", lo=0, hi=100, parent=None): super().__init__(parent); v = QVBoxLayout(self); self._q_l, self._q_p = QLabel(text), QProgressBar(); self._q_p.setRange(lo, hi); v.addWidget(self._q_l); v.addWidget(self._q_p); self._q_c = False
    def setValue(self, v): self._q_p.setValue(v); self._q_shown or self.show(); v >= self._q_p._q_hi and self.hide()
    def setLabelText(self, t): self._q_l.setText(t)
    def wasCanceled(self): return self._q_c


class QGraphicsOpacityEffect(QObject):
    def __init__(self, parent=None): super().__init__(parent); self.o, self._q_p_ = 1.0, parent
    def setOpacity(self, v): self.o = v; (w := self._q_p_) is not None and (setattr(w, "_q_opac", v), w._q_dirt())
    def opacity(self): return self.o


class QGraphicsDropShadowEffect(QObject):
    def __getattr__(self, n):
        if n.startswith("set"): return lambda *_q_a: None
        raise AttributeError(n)


class QCompleter(QObject): pass
class QStyledItemDelegate(QObject):
    """A delegate with a paint() of the program draws the cells; what it leaves out is the view's own."""
    def paint(self, *_q_a): pass
    def sizeHint(self, _q_o, _q_i): return QSize(100, 24)
    def helpEvent(self, *_q_a): return False
    def initStyleOption(self, *_q_a): pass
QItemDelegate = QStyledItemDelegate
class QDockWidget(QWidget): pass
class QSizeGrip(QWidget): pass
class QSystemTrayIcon(QObject): pass
QShortcut_ = QShortcut


# ------------------------------------------------------------------ events of the page
_T = QEvent.Type
_reason = {"mouse": Qt.FocusReason.MouseFocusReason, "tab": Qt.FocusReason.TabFocusReason, "other": Qt.FocusReason.OtherFocusReason}


def _q_up_chain(w, make):
    """Mouse, wheel and key events go to the parent until one takes them."""
    while w is not None:
        e = make(w)
        if w.isEnabled() and deliver(w, e) or e._q_accepted and w.isEnabled():
            return True
        if w.isWindow():
            return False
        w = w.parentWidget()
    return False


_PASSIVE = {"size", "scrolled", "moved", "colw", "focus", "blur", "closed", "release", "sup", "keyup", "hi", "hover"}


def _q_blocked_by_dialog(w):
    """As Qt: a modal dialog takes the input of the windows below it."""
    m = QApplication.activeModalWidget()
    if m is None: return False
    t = w.window()
    return t in _windows and _windows.index(t) < _windows.index(m)


def _q_handle(wid, kind, d):
    app = QApplication._q_inst
    w = _mounted.get(wid)
    if kind == "in":  # [ids entered, outermost first], [ids left], id under the mouse, x, y
        QCursor._q_pos = QPoint(round(d[3]), round(d[4]))
        QApplication._q_under = _mounted.get(d[2])
        for i in d[1]:
            if (x := _mounted.get(i)) is not None: deliver(x, QEvent(_T.Leave))
        for i in d[0]:
            if (x := _mounted.get(i)) is not None: deliver(x, QEnterEvent(_T.Enter, QPointF(), QPointF(d[3], d[4])))
        return
    if kind == "screen":
        bridge.screen, bridge.dpr = [round(d[0]), round(d[1])], d[2]
        return
    if kind == "theme":
        QtGui.QStyleHints.scheme = d; QtGui._q_hints.colorSchemeChanged.emit(QtGui._q_hints.colorScheme()); return
    if kind == "picked":
        f = _picked["f"]; f and f(d); return
    if kind == "shortcut":
        for s in reversed(QShortcut._q_all):
            p = s._q_par
            if s._q_key.t == d and s._q_en and not s._q_deleted and (p is None or not isinstance(p, QWidget) or p.isVisible() and (p.window() is QApplication.activeWindow() or p.window() in _windows and not QApplication.activeModalWidget())):
                if s._q_ctx == Qt.ShortcutContext.WidgetShortcut and QApplication._q_focus is not p: continue
                s.activated.emit(); return
        return
    if kind == "app":
        h = EXTRA.get(d[0]); h and h(*d[1:]); return
    if w is None or w._q_deleted:
        return
    if kind not in _PASSIVE and _q_blocked_by_dialog(w):  # (sent before the page showed the dialog: a double click, fast typing)
        w._q_sent = {}; w._q_dirt()  # (the page has changed it already: back to what it was)
        return
    if kind == "size":
        old = w._q_geo or [0, 0]
        w._q_geo = [round(d[0]), round(d[1])]
        if w.isWindow(): w._q_size_now = list(w._q_geo)
        deliver(w, QResizeEvent(QSize(*w._q_geo), QSize(*old)))
        if _q_own(type(w), "paintEvent"): w.update()
        elif isinstance(w, QAbstractItemView) and w._q_draws(): w._q_dirt()
        if w._q_lay is not None and _q_own(type(w._q_lay), "setGeometry") and w._q_geo: w._q_lay.setGeometry(QRect(0, 0, *w._q_geo))  # (a row that changes itself with its width)
    elif kind in ("press", "release", "move", "dbl"):
        x, y, gx, gy, b, bs, mods = d
        QGuiApplication._q_mods = mods; QCursor._q_pos = QPoint(round(gx), round(gy))
        t = {"press": _T.MouseButtonPress, "release": _T.MouseButtonRelease, "move": _T.MouseMove, "dbl": _T.MouseButtonDblClick}[kind]
        e = QMouseEvent(t, QPointF(x, y), QPointF(gx, gy), b, bs, mods)
        if w.isEnabled(): deliver(w, e)
    elif kind == "wheel":
        x, y, gx, gy, dx, dy, bs, mods = d
        QGuiApplication._q_mods = mods
        deliver(w, QWheelEvent(QPointF(x, y), QPointF(gx, gy), dx, dy, bs, mods))
    elif kind in ("key", "keyup"):
        k, mods, text, rep = d
        QGuiApplication._q_mods = mods
        _q_up_chain(w, lambda _q_x: QKeyEvent(_T.KeyPress if kind == "key" else _T.KeyRelease, _q_key(k), mods, text, bool(rep)))
    elif kind == "focus": _q_focus_to(w, _reason.get(d, 7))
    elif kind == "blur": QApplication._q_focus is w and _q_focus_to(None, 7)
    elif kind == "tip": deliver(w, QHelpEvent(QPointF(d[0], d[1]), QPointF(d[2], d[3])))
    elif kind == "menu?":
        if w._q_ctxmenu == 3: w.customContextMenuRequested.emit(QPoint(round(d[0]), round(d[1])))
        elif w._q_ctxmenu == 2 and w._q_acts: m = QMenu(w); m._q_acts = w._q_acts; m.exec(QPoint(round(d[2]), round(d[3])))
    elif kind == "close":
        if isinstance(w, QDialog): w.reject()
        else: w.close()
    elif kind == "default":  # Enter in a dialog
        b = next((b for b in w.findChildren(QPushButton) if b.isDefault() and b.isVisible()), None); b and b.click()
    else:
        w._q_on(kind, d)


EXTRA: dict = {}  # further events of the page: name -> function
QtCore.handle_event = _q_handle


def _q_key(k):
    if len(k) == 1:
        c = ord(k.upper())
        try: return Qt.Key(c)
        except ValueError: return c
    n = {"Enter": "Return", "ArrowLeft": "Left", "ArrowRight": "Right", "ArrowUp": "Up", "ArrowDown": "Down", " ": "Space"}.get(k, k)
    return getattr(Qt.Key, "Key_" + n, Qt.Key.Key_unknown)
