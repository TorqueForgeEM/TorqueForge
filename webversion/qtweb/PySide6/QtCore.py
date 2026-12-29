"""QObject, signals, events, timers, the event loop."""
import collections
import heapq
import inspect
import itertools
import json
import os
import re
import sys
import time
import traceback
import types
import weakref

from . import bridge
from ._base import apply_kwargs, enums

__version__ = "6.12.0"
__version_info__ = (6, 12, 0)


def qVersion():
    return __version__


@enums
class Qt:
    pass


def Slot(*_q_a, **_q_k):
    return lambda f: f


class ClassInfo:
    def __init__(self, *_q_a, **_q_k): pass
    def __call__(self, c): return c


def Property(_q_type, fget=None, fset=None, **_q_k):
    return property(fget, fset) if fget else (lambda f: property(f))


# ------------------------------------------------------------------ signals
_arity_cache: dict = weakref.WeakKeyDictionary()
_senders: list = []


def _q_arity(f):
    """How many positional arguments ``f`` takes (None: any number)."""
    func = f.__func__ if isinstance(f, types.MethodType) else f
    try:
        n = _arity_cache.get(func, -1)
    except TypeError:
        n = -1
    if n != -1:
        return n
    code = getattr(func, "__code__", None)
    if code is None:
        try:
            ps = inspect.signature(f).parameters.values()
            n = None if any(p.kind == p.VAR_POSITIONAL for p in ps) else sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in ps)
        except (TypeError, ValueError):
            n = None
        return n
    n = None if code.co_flags & inspect.CO_VARARGS else code.co_argcount - isinstance(f, types.MethodType)
    try:
        _arity_cache[func] = n
    except TypeError:
        pass
    return n


class SignalInstance:
    __slots__ = ("owner", "types", "slots", "name")

    def __init__(self, owner, types_, name=""):
        self.owner, self.types, self.slots, self.name = owner, types_, [], name

    def connect(self, slot, type=None):
        queued = type == Qt.ConnectionType.QueuedConnection
        if isinstance(slot, types.MethodType) and isinstance(slot.__self__, QObject):
            self.slots.append((slot, queued, slot.__self__))
        else:
            self.slots.append((slot, queued, None))
        return slot

    def disconnect(self, slot=None):
        if slot is None:
            if not self.slots:
                raise RuntimeError("Failed to disconnect")
            self.slots = []
            return True
        for i, (s, _q, _q_o) in enumerate(self.slots):
            if s == slot:
                self.slots = self.slots[:i] + self.slots[i + 1:]
                return True
        raise RuntimeError("Failed to disconnect")

    def emit(self, *args):
        o = self.owner
        if o._q_blocked or not self.slots:
            return
        for slot, queued, recv in list(self.slots):
            if recv is not None and recv._q_deleted:
                continue
            if queued:
                post(lambda s=slot, a=args, o=o: _q_call(s, a, o))
            else:
                _q_call(slot, args, o)

    __call__ = emit

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__


def _q_call(slot, args, sender):
    if isinstance(slot, SignalInstance):
        slot.emit(*args[:len(slot.types)] if slot.types is not None else args)
        return
    n = _q_arity(slot)
    _senders.append(sender)
    try:
        slot(*(args if n is None else args[:n]))
    except Exception:  # as Qt: said, the loop goes on
        sys.excepthook(*sys.exc_info())
    finally:
        _senders.pop()


class Signal:
    def __init__(self, *types_, name=None, arguments=None):
        self.types, self.name = types_, name

    def __set_name__(self, _cls, name):
        self.name = name

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        d = obj.__dict__
        k = "sig " + self.name
        s = d.get(k)
        if s is None:
            s = d[k] = SignalInstance(obj, self.types, self.name)
        return s


# ------------------------------------------------------------------ events
@enums
class QEvent:
    def __init__(self, type_=None):
        self._q_type, self._q_accepted = type_, True

    def type(self):
        return self._q_type

    def accept(self):
        self._q_accepted = True

    def ignore(self):
        self._q_accepted = False

    def isAccepted(self):
        return self._q_accepted

    def setAccepted(self, on):
        self._q_accepted = on

    def spontaneous(self):
        return True


_q_registry: dict = {}  # number -> widget (those the page knows)
_q_ids = itertools.count(1)


class QObject:
    destroyed = Signal()
    objectNameChanged = Signal(str)
    _q_blocked = False
    _q_deleted = False
    _q_filters = ()

    def __init__(self, parent=None, **kwargs):
        d = self.__dict__
        d.setdefault("_q_children", [])
        d.setdefault("_q_props", {})
        d.setdefault("_q_name", "")
        d.setdefault("_q_par", None)
        if parent is not None:
            self.setParent(parent)
        if kwargs:
            apply_kwargs(self, kwargs)

    # tree
    def parent(self):
        return self._q_par

    def setParent(self, parent):
        old = self._q_par
        if old is parent:
            return
        if old is not None and self in old._q_children:
            old._q_children.remove(self)
        self._q_par = parent
        if parent is not None:
            parent._q_children.append(self)

    def children(self):
        return list(self._q_children)

    def _q_find(self, cls, name):
        for c in self._q_children:
            if isinstance(c, cls) and (name is None or c._q_name == name):
                yield c
            yield from c._q_find(cls, name)

    def findChildren(self, cls, name=None, *_q_o):
        return list(self._q_find(cls, name))

    def findChild(self, cls, name=None, *_q_o):
        return next(self._q_find(cls, name), None)

    def isWidgetType(self):
        return False

    # properties
    def objectName(self):
        return self._q_name

    def setObjectName(self, name):
        self._q_name = name

    def property(self, name):
        return self._q_props.get(name)

    def setProperty(self, name, value):
        self._q_props[name] = value
        return False

    def dynamicPropertyNames(self):
        return [k.encode() for k in self._q_props]

    def blockSignals(self, on):
        old, self._q_blocked = self._q_blocked, bool(on)
        return old

    def signalsBlocked(self):
        return self._q_blocked

    def sender(self):
        return _senders[-1] if _senders else None

    def metaObject(self):
        return types.SimpleNamespace(className=lambda: type(self).__name__)

    def inherits(self, name):
        return any(c.__name__ == name for c in type(self).__mro__)

    def thread(self):
        return None

    def moveToThread(self, _q_t):
        pass

    def tr(self, text, *_q_a):
        return text

    # events
    def installEventFilter(self, f):
        self._q_filters = (f, *(x for x in self._q_filters if x is not f))
        self._q_events_changed()

    def removeEventFilter(self, f):
        self._q_filters = tuple(x for x in self._q_filters if x is not f)
        self._q_events_changed()

    def _q_events_changed(self):
        pass

    def eventFilter(self, _obj, _event):
        return False

    def event(self, _e):
        return False

    def startTimer(self, ms, *_q_a):
        t = QTimer(self, interval=ms)
        t.timeout.connect(lambda: self.timerEvent(None))
        t.start()
        self.__dict__.setdefault("_q_timers", {})[id(t)] = t
        return id(t)

    def killTimer(self, k):
        self._q_timers.pop(k).stop()

    def timerEvent(self, _e):
        pass

    def deleteLater(self):
        post(self._q_delete)

    def _q_delete(self):
        if self._q_deleted:
            return
        self.destroyed.emit()
        self._q_drop()
        self.setParent(None)

    def _q_drop(self):
        self._q_deleted = True
        for c in list(self._q_children):
            c._q_drop()

    def dumpObjectTree(self):
        pass


def deliver(obj, ev):
    """An event through the filters to its object; True: taken by a filter or the object."""
    app = QCoreApplication._q_inst
    if app is not None and app._q_filters:
        for f in app._q_filters:
            if not f._q_deleted and f.eventFilter(obj, ev):
                return True
    for f in obj._q_filters:
        if not f._q_deleted and f.eventFilter(obj, ev):
            return True
    return bool(obj.event(ev))


class QSignalBlocker:
    def __init__(self, obj):
        self.obj, self.old = obj, obj.blockSignals(True)

    def unblock(self):
        self.obj.blockSignals(self.old)

    def reblock(self):
        self.obj.blockSignals(True)

    def __enter__(self):
        return self

    def __exit__(self, *_e):
        self.unblock()

    def __del__(self):
        pass


# ------------------------------------------------------------------ the loop
_queue: list = []  # callables posted
_q_timers: list = []  # (due, number, timer)
_seq = itertools.count()
handle_event = None  # set by QtWidgets: (number, id, type, data)
flush_ui = lambda: None  # set by QtWidgets


def post(f):
    _queue.append(f)


def _q_run(f, *a):
    try:
        f(*a)
    except Exception:
        sys.excepthook(*sys.exc_info())


def _q_due():
    while _q_timers and _q_timers[0][2]._q_key != _q_timers[0][1]:
        heapq.heappop(_q_timers)
    return _q_timers[0][0] if _q_timers else None


_inbox: collections.deque = collections.deque()
after_turn = None  # (the page's own part of the program: files to hand over)


def _q_turn(block=True, limit=None):
    """One round: events of the page, what was posted, timers due, then the changes to the page. ``limit``: wait at most until."""
    now = time.monotonic()
    due = _q_due()
    if _queue or not block:
        wait = 0
    else:
        ends = [t for t in (due, limit) if t is not None]
        wait = max(min(ends) - now, 0) if ends else None
    if wait != 0 and not _inbox:
        flush_ui()  # (all that was done since the last round is on the page before the wait)
    events = bridge.wait(0 if _inbox else wait)
    _inbox.extend(events)
    while _inbox:  # (one that opens a dialog runs a loop of its own, which takes the next ones)
        n, wid, kind, data = _inbox.popleft()
        bridge.acked = n
        _q_run(handle_event, wid, kind, data)
    q, _queue[:] = _queue[:], []
    for f in q:
        _q_run(f)
    now = time.monotonic()
    ready = []
    while (d := _q_due()) is not None and d <= now:
        ready.append(heapq.heappop(_q_timers)[2])
    for t in ready:
        if t._q_key is not None and t._q_key != -1:
            if t._q_single:
                t._q_key = None
            else:
                t._q_arm()
            if t._q_par is None or not t._q_par._q_deleted:
                _q_run(t.timeout.emit)
    if after_turn is not None and (events or q or ready):
        _q_run(after_turn)
    flush_ui()
    return bool(events or q or ready)


@enums
class QEventLoop(QObject):
    _q_on = False
    _q_code = 0

    def exec(self, *_q_f):
        self._q_on, self._q_code = True, 0
        while self._q_on:
            _q_turn()
        return self._q_code

    def quit(self):
        self._q_on = False

    def exit(self, code=0):
        self._q_on, self._q_code = False, code

    def isRunning(self):
        return self._q_on

    def processEvents(self, *_q_a):
        return _q_turn(False)


class QTimer(QObject):
    timeout = Signal()
    _q_key = None

    def __init__(self, parent=None, **kw):
        self._q_single, self._q_ms = False, 0
        super().__init__(parent, **kw)

    def _q_arm(self):
        self._q_key = next(_seq)
        heapq.heappush(_q_timers, (time.monotonic() + self._q_ms / 1000, self._q_key, self))

    def start(self, ms=None):
        if ms is not None:
            self._q_ms = ms
        self._q_arm()

    def stop(self):
        self._q_key = None

    def isActive(self):
        return self._q_key is not None

    def setInterval(self, ms):
        self._q_ms = ms
        if self._q_key is not None:
            self._q_arm()

    def interval(self):
        return self._q_ms

    def remainingTime(self):
        return next((int(max(d - time.monotonic(), 0) * 1000) for d, k, t in _q_timers if t is self and k == self._q_key), -1)

    def setSingleShot(self, on):
        self._q_single = bool(on)

    def isSingleShot(self):
        return self._q_single

    def setTimerType(self, _q_t):
        pass

    def _q_drop(self):
        self.stop()
        super()._q_drop()

    @staticmethod
    def singleShot(ms, *a):
        f = a[-1]
        t = QTimer()
        t._q_single, t._q_ms = True, ms
        t.timeout.connect(f)
        t.start()


class QElapsedTimer:
    def start(self): self.t = time.perf_counter()
    def restart(self): e = self.elapsed(); self.start(); return e
    def elapsed(self): return int((time.perf_counter() - self.t) * 1000)
    def isValid(self): return hasattr(self, "t")


@enums
class QThread(QObject):
    """A run in the background. There are no threads here: the program's workers for FEMM runs go to the solver worker
    (``app_setup``); every other one runs in its turn of the event loop, the page stays alive meanwhile."""
    started = Signal()
    finished = Signal()
    _q_state = 0

    def start(self, *_q_a):
        self._q_state = 1
        post(self._q_go)

    def _q_go(self):
        self.started.emit()
        flush_ui()
        try:
            self.run()
        finally:
            self._q_end()

    def _q_end(self):
        self._q_state = 2
        self.finished.emit()

    def run(self):
        pass

    def isRunning(self):
        return self._q_state == 1

    def isFinished(self):
        return self._q_state == 2

    def wait(self, *a):
        end = time.monotonic() + (a[0] / 1000 if a and isinstance(a[0], (int, float)) else 1e9)
        while self._q_state == 1 and time.monotonic() < end:
            _q_turn(True, time.monotonic() + 0.05)
        return self._q_state != 1

    def quit(self): pass
    def terminate(self): pass
    def requestInterruption(self): self._q_stop_asked = True
    def isInterruptionRequested(self): return getattr(self, "_q_stop_asked", False)
    def setPriority(self, _q_p): pass

    @staticmethod
    def msleep(ms): time.sleep(ms / 1000)
    @staticmethod
    def currentThread(): return None
    @staticmethod
    def idealThreadCount(): return os.cpu_count() or 1


class QCoreApplication(QObject):
    aboutToQuit = Signal()
    _q_inst = None
    _q_app_name = _q_org = ""

    def __init__(self, *_q_a):
        super().__init__()
        QCoreApplication._q_inst = self
        self._q_loop = QEventLoop()

    @staticmethod
    def instance():
        return QCoreApplication._q_inst

    @staticmethod
    def processEvents(*_q_a):
        _q_turn(False)

    @staticmethod
    def sendEvent(obj, ev):
        return deliver(obj, ev)

    @staticmethod
    def postEvent(obj, ev, *_q_p):
        post(lambda: obj._q_deleted or deliver(obj, ev))

    @staticmethod
    def sendPostedEvents(*_q_a):
        pass

    @staticmethod
    def exec(*_q_a):
        return QCoreApplication._q_inst._q_loop.exec()

    @staticmethod
    def quit():
        QCoreApplication._q_inst._q_loop.quit()

    @staticmethod
    def exit(code=0):
        QCoreApplication._q_inst._q_loop.exit(code)

    @staticmethod
    def setApplicationName(n): QCoreApplication._q_app_name = n
    @staticmethod
    def applicationName(): return QCoreApplication._q_app_name
    @staticmethod
    def setOrganizationName(n): QCoreApplication._q_org = n
    @staticmethod
    def organizationName(): return QCoreApplication._q_org
    @staticmethod
    def setApplicationVersion(_q_v): pass
    @staticmethod
    def setAttribute(*_q_a): pass
    @staticmethod
    def testAttribute(*_q_a): return True
    @staticmethod
    def arguments(): return list(sys.argv)
    @staticmethod
    def translate(_q_c, t, *_q_a): return t


# ------------------------------------------------------------------ values
class _XY:
    __slots__ = ("_q_x", "_q_y")
    _q_t = float

    def __init__(self, x=0, y=None):
        if y is None and not isinstance(x, (int, float)):
            x, y = x.x(), x.y()
        self._q_x, self._q_y = self._q_t(x), self._q_t(y or 0)

    def x(self): return self._q_x
    def y(self): return self._q_y
    def setX(self, v): self._q_x = self._q_t(v)
    def setY(self, v): self._q_y = self._q_t(v)
    def isNull(self): return self._q_x == 0 and self._q_y == 0
    def manhattanLength(self): return abs(self._q_x) + abs(self._q_y)
    def toPoint(self): return QPoint(round(self._q_x), round(self._q_y))
    def toPointF(self): return QPointF(self._q_x, self._q_y)
    def toTuple(self): return self._q_x, self._q_y
    def __add__(self, o): return type(self)(self._q_x + o._q_x, self._q_y + o._q_y)
    def __sub__(self, o): return type(self)(self._q_x - o._q_x, self._q_y - o._q_y)
    def __mul__(self, f): return type(self)(self._q_x * f, self._q_y * f)
    __rmul__ = __mul__
    def __truediv__(self, f): return type(self)(self._q_x / f, self._q_y / f)
    def __neg__(self): return type(self)(-self._q_x, -self._q_y)
    def __eq__(self, o): return isinstance(o, _XY) and (self._q_x, self._q_y) == (o._q_x, o._q_y)
    def __hash__(self): return hash((self._q_x, self._q_y))
    def __repr__(self): return f"{type(self).__name__}({self._q_x}, {self._q_y})"


class QPointF(_XY):
    __slots__ = ()


class QPoint(_XY):
    __slots__ = ()
    _q_t = int


class QSizeF:
    _q_t = float
    __slots__ = ("_q_w", "_q_h")

    def __init__(self, w=-1, h=-1):
        if not isinstance(w, (int, float)):
            w, h = w.width(), w.height()
        self._q_w, self._q_h = self._q_t(w), self._q_t(h)

    def width(self): return self._q_w
    def height(self): return self._q_h
    def setWidth(self, w): self._q_w = self._q_t(w)
    def setHeight(self, h): self._q_h = self._q_t(h)
    def isValid(self): return self._q_w >= 0 and self._q_h >= 0
    def isEmpty(self): return self._q_w <= 0 or self._q_h <= 0
    def isNull(self): return self._q_w == 0 and self._q_h == 0
    def expandedTo(self, o): return type(self)(max(self._q_w, o._q_w), max(self._q_h, o._q_h))
    def boundedTo(self, o): return type(self)(min(self._q_w, o._q_w), min(self._q_h, o._q_h))
    def toSize(self): return QSize(round(self._q_w), round(self._q_h))
    def toTuple(self): return self._q_w, self._q_h
    def __add__(self, o): return type(self)(self._q_w + o._q_w, self._q_h + o._q_h)
    def __sub__(self, o): return type(self)(self._q_w - o._q_w, self._q_h - o._q_h)
    def __mul__(self, f): return type(self)(self._q_w * f, self._q_h * f)
    def __truediv__(self, f): return type(self)(self._q_w / f, self._q_h / f)
    def __eq__(self, o): return isinstance(o, QSizeF) and (self._q_w, self._q_h) == (o._q_w, o._q_h)
    def __hash__(self): return hash((self._q_w, self._q_h))
    def __repr__(self): return f"{type(self).__name__}({self._q_w}, {self._q_h})"


class QSize(QSizeF):
    __slots__ = ()
    _q_t = int


class QRectF:
    _q_t, _q_P, _q_S, _q_one = float, QPointF, QSizeF, 0
    __slots__ = ("_q_x", "_q_y", "_q_w", "_q_h")

    def __init__(self, *a):
        if len(a) == 4:
            x, y, w, h = a
        elif len(a) == 2:
            x, y = a[0].x(), a[0].y()
            if isinstance(a[1], QSizeF):
                w, h = a[1].width(), a[1].height()
            else:
                w, h = a[1].x() - x + self._q_one, a[1].y() - y + self._q_one
        elif len(a) == 1:
            x, y, w, h = a[0]._q_x, a[0]._q_y, a[0]._q_w, a[0]._q_h
        else:
            x = y = w = h = 0
        t = self._q_t
        self._q_x, self._q_y, self._q_w, self._q_h = t(x), t(y), t(w), t(h)

    def x(self): return self._q_x
    def y(self): return self._q_y
    def width(self): return self._q_w
    def height(self): return self._q_h
    def left(self): return self._q_x
    def top(self): return self._q_y
    def right(self): return self._q_x + self._q_w - self._q_one
    def bottom(self): return self._q_y + self._q_h - self._q_one
    def topLeft(self): return self._q_P(self._q_x, self._q_y)
    def topRight(self): return self._q_P(self.right(), self._q_y)
    def bottomLeft(self): return self._q_P(self._q_x, self.bottom())
    def bottomRight(self): return self._q_P(self.right(), self.bottom())
    def center(self): return self._q_P(self._q_x + (self._q_w - self._q_one) / 2, self._q_y + (self._q_h - self._q_one) / 2)
    def size(self): return self._q_S(self._q_w, self._q_h)
    def isEmpty(self): return self._q_w <= 0 or self._q_h <= 0
    def isNull(self): return self._q_w == 0 and self._q_h == 0
    def isValid(self): return self._q_w > 0 and self._q_h > 0
    def setX(self, v): self._q_w -= v - self._q_x; self._q_x = v
    setLeft = setX
    def setY(self, v): self._q_h -= v - self._q_y; self._q_y = v
    setTop = setY
    def setRight(self, v): self._q_w = v - self._q_x + self._q_one
    def setBottom(self, v): self._q_h = v - self._q_y + self._q_one
    def setWidth(self, v): self._q_w = v
    def setHeight(self, v): self._q_h = v
    def moveTo(self, *a): self._q_x, self._q_y = a if len(a) == 2 else (a[0].x(), a[0].y())
    def moveCenter(self, p): self._q_x, self._q_y = self._q_t(p.x() - self._q_w / 2), self._q_t(p.y() - self._q_h / 2)
    def moveLeft(self, v): self._q_x = v
    def moveTop(self, v): self._q_y = v
    def moveRight(self, v): self._q_x = v - self._q_w + self._q_one
    def moveBottom(self, v): self._q_y = v - self._q_h + self._q_one
    def adjusted(self, a, b, c, d): return type(self)(self._q_x + a, self._q_y + b, self._q_w - a + c, self._q_h - b + d)
    def translated(self, *a):
        dx, dy = a if len(a) == 2 else (a[0].x(), a[0].y())
        return type(self)(self._q_x + dx, self._q_y + dy, self._q_w, self._q_h)
    def contains(self, *a):
        if isinstance(a[0], QRectF):
            return self.contains(a[0].topLeft()) and self.contains(a[0].bottomRight())
        x, y = a if len(a) >= 2 and not isinstance(a[0], _XY) else (a[0].x(), a[0].y())
        return self._q_x <= x <= self._q_x + self._q_w - self._q_one and self._q_y <= y <= self._q_y + self._q_h - self._q_one
    def intersected(self, o):
        x, y = max(self._q_x, o._q_x), max(self._q_y, o._q_y)
        return type(self)(x, y, max(min(self._q_x + self._q_w, o._q_x + o._q_w) - x, 0), max(min(self._q_y + self._q_h, o._q_y + o._q_h) - y, 0))
    def intersects(self, o): return not self.intersected(o).isEmpty()
    def united(self, o):
        if self.isNull():
            return type(self)(o)
        x, y = min(self._q_x, o._q_x), min(self._q_y, o._q_y)
        return type(self)(x, y, max(self._q_x + self._q_w, o._q_x + o._q_w) - x, max(self._q_y + self._q_h, o._q_y + o._q_h) - y)
    def toRect(self): return QRect(round(self._q_x), round(self._q_y), round(self._q_w), round(self._q_h))
    toAlignedRect = toRect
    def toRectF(self): return QRectF(self)
    def getRect(self): return self._q_x, self._q_y, self._q_w, self._q_h
    def __eq__(self, o): return isinstance(o, QRectF) and self.getRect() == o.getRect()
    def __hash__(self): return hash(self.getRect())
    def __repr__(self): return f"{type(self).__name__}{self.getRect()}"


class QRect(QRectF):
    __slots__ = ()
    _q_t, _q_P, _q_S, _q_one = int, QPoint, QSize, 1


class QLineF:
    def __init__(self, *a):
        self.a, self.b = (QPointF(*a[:2]), QPointF(*a[2:])) if len(a) == 4 else a
    def p1(self): return self.a
    def p2(self): return self.b


QLine = QLineF


class QMargins:
    def __init__(self, l=0, t=0, r=0, b=0): self.v = (l, t, r, b)
    def left(self): return self.v[0]
    def top(self): return self.v[1]
    def right(self): return self.v[2]
    def bottom(self): return self.v[3]


class QByteArray(bytes):
    def data(self): return bytes(self)
    def size(self): return len(self)
    def isEmpty(self): return not self
    def toBase64(self): import base64; return QByteArray(base64.b64encode(self))


@enums
class QUrl:
    def __init__(self, text=""):
        text = text._q_s if isinstance(text, QUrl) else str(text)
        self._q_s, _, self._q_f = text.partition("#")

    @staticmethod
    def fromLocalFile(path):
        u = QUrl()
        p = str(path).replace("\\", "/")
        u._q_s = "file://" + ("" if p.startswith("/") else "/") + p
        return u

    def isLocalFile(self): return self._q_s.startswith("file:")
    def toLocalFile(self):
        p = self._q_s[7:] if self.isLocalFile() else ""
        return p[1:] if re.match(r"^/[A-Za-z]:", p) else p
    def path(self, *_q_a): return self.toLocalFile() or re.sub(r"^\w+://[^/]*", "", self._q_s)
    def scheme(self): return self._q_s.partition(":")[0]
    def fragment(self, *_q_a): return self._q_f
    def setFragment(self, f): self._q_f = f
    def hasFragment(self): return bool(self._q_f)
    def isEmpty(self): return not self._q_s
    def isValid(self): return bool(self._q_s)
    def isRelative(self): return not re.match(r"^\w+:", self._q_s)
    def fileName(self): return self._q_s.rpartition("/")[2]
    def toString(self, *_q_a): return self._q_s + ("#" + self._q_f if self._q_f else "")
    url = toString
    def resolved(self, o):
        if not o.isRelative():
            return o
        u = QUrl()
        if o._q_s:
            base = self._q_s.rpartition("/")[0]
            head, sep, tail = base.partition("://")
            u._q_s = head + sep + os.path.normpath(tail + "/" + o._q_s).replace("\\", "/")
        else:
            u._q_s = self._q_s
        u._q_f = o._q_f
        return u
    def __eq__(self, o): return isinstance(o, QUrl) and self.toString() == o.toString()
    def __hash__(self): return hash(self.toString())


class QDir:
    _q_paths: dict = {}
    def __init__(self, p="."): self.p = p
    @staticmethod
    def addSearchPath(prefix, path): QDir._q_paths.setdefault(prefix, []).append(path) if path not in QDir._q_paths.get(prefix, []) else None
    @staticmethod
    def homePath(): return os.path.expanduser("~")
    @staticmethod
    def toNativeSeparators(p): return p


def resource(url):
    """The file behind ``tfres:name`` of a style sheet."""
    prefix, sep, name = url.partition(":")
    if sep and prefix in QDir._q_paths:
        for d in QDir._q_paths[prefix]:
            if os.path.isfile(os.path.join(d, name)):
                return os.path.join(d, name)
    return url


@enums
class QLocale:
    def __init__(self, *_q_a, name="en_US", **_q_k): self._q_n = name if not _q_a or not isinstance(_q_a[0], str) else _q_a[0]
    @staticmethod
    def c(): return QLocale(name="C")
    @staticmethod
    def system(): return QLocale(name=_q_system_locale)
    @staticmethod
    def setDefault(_q_l): pass
    def language(self): return QLocale.Language.German if self._q_n.startswith("de") else QLocale.Language.English
    def name(self): return self._q_n
    def decimalPoint(self): return "."
    def groupSeparator(self): return ","
    def toString(self, v, *a): return format(v, f".{a[1]}{a[0]}") if len(a) == 2 else str(v)
    def toDouble(self, t):
        try: return float(t), True
        except ValueError: return 0.0, False


_q_system_locale = "en_US"


@enums
class QSettings:
    """Kept by the page between the visits (:data:`store`, sent on every change)."""
    store: dict = {}

    def __init__(self, *_q_a): self._q_g = ""
    def value(self, key, default=None, type=None):
        v = QSettings.store.get(self._q_g + key, default)
        if isinstance(v, dict) and "b64" in v:
            import base64
            return QByteArray(base64.b64decode(v["b64"]))
        if type is not None and v is not None:
            v = v not in ("false", "0", "", False, 0) if type is bool else type(v)
        return v
    def setValue(self, key, v):
        if isinstance(v, bytes):
            import base64
            v = {"b64": base64.b64encode(v).decode()}
        try:
            json.dumps(v)
        except TypeError:
            v = str(v)
        if QSettings.store.get(self._q_g + key) != v:
            QSettings.store[self._q_g + key] = v
            self.sync()
    def remove(self, key):
        for k in [k for k in QSettings.store if k == self._q_g + key or k.startswith(self._q_g + key + "/")]:
            del QSettings.store[k]
        self.sync()
    def contains(self, key): return self._q_g + key in QSettings.store
    def allKeys(self): return [k[len(self._q_g):] for k in QSettings.store if k.startswith(self._q_g)]
    childKeys = allKeys
    def beginGroup(self, g): self._q_g += g + "/"
    def endGroup(self): self._q_g = self._q_g.rstrip("/").rpartition("/")[0]; self._q_g += "/" if self._q_g else ""
    def clear(self): QSettings.store.clear(); self.sync()
    def sync(self): bridge.send("settings", dict(QSettings.store))
    def fileName(self): return ""


@enums
class QStandardPaths:
    @staticmethod
    def writableLocation(_q_k): return os.path.expanduser("~")


@enums
class QEasingCurve:
    def __init__(self, kind=0): self.kind = kind
    def valueForProgress(self, t):
        return 1 - (1 - t) ** 3 if self.kind == QEasingCurve.Type.OutCubic else t


@enums
class QAbstractAnimation(QObject):
    finished = Signal()
    stateChanged = Signal(object, object)


class QVariantAnimation(QAbstractAnimation):
    valueChanged = Signal(object)

    def __init__(self, parent=None, **kw):
        self._q_a, self._q_b, self._q_dur, self._q_curve, self._q_run, self._q_loops = 0.0, 1.0, 250, QEasingCurve(), False, 1
        super().__init__(parent, **kw)
        self._q_t = QTimer(self, interval=16)
        self._q_t.timeout.connect(self._q_step)

    def setDuration(self, ms): self._q_dur = ms
    def duration(self): return self._q_dur
    def setEasingCurve(self, c): self._q_curve = c if isinstance(c, QEasingCurve) else QEasingCurve(c)
    def setStartValue(self, v): self._q_a = v
    def setEndValue(self, v): self._q_b = v
    def startValue(self): return self._q_a
    def endValue(self): return self._q_b
    def setLoopCount(self, n): self._q_loops = n
    def state(self): return self.State.Running if self._q_run else self.State.Stopped
    def currentValue(self): return self._q_v
    def start(self, *_q_a):
        self._q_run, self._q_t0 = True, time.perf_counter()
        self._q_t.start()
        self._q_step()
    def stop(self):
        self._q_run = False
        self._q_t.stop()
    def _q_step(self):
        t = min((time.perf_counter() - self._q_t0) * 1000 / max(self._q_dur, 1), 1.0)
        k = self._q_curve.valueForProgress(t)
        a, b = self._q_a, self._q_b
        self._q_v = a + (b - a) * k if isinstance(a, (int, float)) else (b if t >= 1 else a)
        self.valueChanged.emit(self._q_v)
        if t >= 1:
            if self._q_loops == -1:
                self._q_t0 = time.perf_counter()
                return
            self.stop()
            self.finished.emit()


QVariantAnimation.State = QAbstractAnimation.State


class QPropertyAnimation(QVariantAnimation):
    def __init__(self, obj=None, name=b"", parent=None):
        super().__init__(parent)
        n = name.decode() if isinstance(name, bytes) else name
        self.valueChanged.connect(lambda v: getattr(obj, "set" + n[0].upper() + n[1:])(v))


class QProcessEnvironment:
    def __init__(self): self.v = {}
    @staticmethod
    def systemEnvironment(): return QProcessEnvironment()
    def insert(self, k, v=None): self.v[k] = v
    def remove(self, k): self.v.pop(k, None)
    def value(self, k, d=""): return self.v.get(k, d)


@enums
class QProcess(QObject):
    """Other programs (MATLAB) cannot be started from a browser: every start fails, which the window reports."""
    finished = Signal(int, object)
    errorOccurred = Signal(object)
    readyReadStandardOutput = Signal()
    readyRead = Signal()
    started = Signal()
    stateChanged = Signal(object)
    def start(self, *_q_a): post(lambda: self.errorOccurred.emit(QProcess.ProcessError.FailedToStart))
    def state(self): return QProcess.ProcessState.NotRunning
    def error(self): return QProcess.ProcessError.FailedToStart
    def errorString(self): return "Other programs cannot be started from the browser version."
    def setProcessChannelMode(self, _q_m): pass
    def setProcessEnvironment(self, _e): pass
    def setWorkingDirectory(self, _q_d): pass
    def readAll(self): return QByteArray()
    readAllStandardOutput = readAll
    def kill(self): pass
    terminate = kill
    def waitForFinished(self, *_q_a): return True
    @staticmethod
    def startDetached(*_q_a): return False


class QVersionNumber:
    def segments(self): return [6, 12, 0]
    def toString(self): return "6.12.0"


@enums
class QLibraryInfo:
    @staticmethod
    def version(): return QVersionNumber()
    @staticmethod
    def path(_q_p): return ""


@enums
class QItemSelectionModel(QObject):
    pass


class QSocketNotifier(QObject):
    activated = Signal()
    Type = types.SimpleNamespace(Read=0)


class QMimeData:
    def __init__(self): self._q_t = ""
    def setText(self, t): self._q_t = t
    def text(self): return self._q_t
    def hasText(self): return bool(self._q_t)


class QModelIndex:
    def __init__(self, r=-1, c=-1): self.r, self.c = r, c
    def row(self): return self.r
    def column(self): return self.c
    def isValid(self): return self.r >= 0


def qInstallMessageHandler(_q_f):
    return None


def qDebug(*a):
    print(*a)


QT_VERSION_STR = __version__
