"""A stand-in for PySide6, so that the parts of the desktop's result panel that only prepare data (which views, which
values, which graphs) run where there is no Qt. Nothing is shown here: choices are kept, everything else does nothing."""
import sys
import types


class _Meta(type):
    def __getattr__(cls, name):  # enumerations (Qt.Orientation.Horizontal), static methods
        if name.startswith("__"):
            raise AttributeError(name)
        return Nothing()

    def __or__(cls, other):
        import typing
        return typing.Union[cls, other]


class Nothing(metaclass=_Meta):
    """Takes every call and gives itself back."""

    def __init__(self, *_a, **_k):
        pass

    def __getattr__(self, name):
        # only the stand-ins themselves: a subclass of the program must miss what it has not set (getattr defaults)
        if name.startswith("__") or type(self).__module__ != __name__:
            raise AttributeError(name)
        return self

    def __call__(self, *_a, **_k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __int__(self):
        return 0

    __index__ = __int__
    __or__ = __ror__ = __and__ = __add__ = __radd__ = __sub__ = __mul__ = __call__


class Combo:
    """The items and the choice of a QComboBox."""

    def __init__(self):
        self.items, self.k, self.shown = [], -1, True

    def addItem(self, *a):
        a = [x for x in a if not isinstance(x, Nothing)]
        self.items.append((a[0], a[1] if len(a) > 1 else None))
        self.k = max(self.k, 0)

    def addItems(self, texts):
        for t in texts:
            self.addItem(t)

    def clear(self):
        self.items, self.k = [], -1

    def count(self):
        return len(self.items)

    def itemText(self, i):
        return self.items[i][0] if 0 <= i < len(self.items) else ""

    def itemData(self, i, *_):
        return self.items[i][1] if 0 <= i < len(self.items) else None

    def currentIndex(self):
        return self.k

    def currentText(self):
        return self.itemText(self.k)

    def currentData(self, *_):
        return self.itemData(self.k)

    def setCurrentIndex(self, i):
        self.k = i if 0 <= i < len(self.items) else -1

    def findText(self, text):
        return next((i for i, (t, _) in enumerate(self.items) if t == text), -1)

    def setCurrentText(self, text):
        if self.findText(text) >= 0:
            self.k = self.findText(text)

    def setVisible(self, on):
        self.shown = bool(on)

    def isVisible(self):
        return self.shown

    def blockSignals(self, _on):
        return False


class Value:
    """A slider, a tick or a label: what was set."""

    def __init__(self, value=0):
        self.v, self.top, self.shown, self.text_ = value, 0, True, ""

    def value(self):
        return self.v

    def isChecked(self):
        return bool(self.v)

    def text(self):
        return self.text_

    def setValue(self, v):
        self.v = v

    setChecked = setValue

    def setRange(self, _lo, hi):
        self.top = hi

    def setText(self, t):
        self.text_ = t

    def setVisible(self, on):
        self.shown = bool(on)

    def isVisible(self):
        return self.shown

    def blockSignals(self, _on):
        return False

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Nothing()


def install():
    """Put the stand-ins where PySide6 and matplotlib's Qt canvas would be imported from."""
    def module(name):
        m, made = types.ModuleType(name), {}

        def get(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return made.setdefault(attr, _Meta(attr, (Nothing,), {"__module__": __name__}))

        m.__getattr__ = get
        sys.modules[name] = m
        return m

    top = module("PySide6")
    top.__path__ = []
    for sub in ("QtCore", "QtGui", "QtWidgets", "QtSvg", "QtSvgWidgets"):
        setattr(top, sub, module(f"PySide6.{sub}"))
    for name in ("backend_qtagg", "backend_qt"):
        module(f"matplotlib.backends.{name}")
