"""Builds the program's window on the stand-in with the program's Python (no browser): shows what is missing.
    ../.venv/Scripts/python.exe qtweb/try_desktop.py"""
import os
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
from PySide6 import QtCore, QtWidgets, bridge  # noqa: E402

threading.Thread.start = lambda self: self.run()
QtCore.QSettings.store = {}
app = QtWidgets.QApplication([])
t = time.time()
from torqueforge.gui import theme  # noqa: E402
import torqueforge3d.gui as g  # noqa: E402

print("import", round(time.time() - t, 2)); t = time.time()
theme.apply(app, "dark" if "--dark" in sys.argv else "light")
w = g.MainWindow3D() if hasattr(g, "MainWindow3D") else g.main_window()
print("build", round(time.time() - t, 2)); t = time.time()
w.resize(1500, 900)
w.show()


def pump(n=5):
    for _ in range(n):
        app.processEvents()
    QtWidgets.flush()


pump()
print("show", round(time.time() - t, 2), "mounted", len(QtWidgets._mounted), "bytes", sum(len(str(x)) for x in bridge.log))
bad = 0
for tabs in (w.tabs, w.main_tabs):
    for i in range(tabs.count()):
        t = time.time(); n = len(bridge.log)
        try:
            tabs.setCurrentIndex(i); pump()
        except Exception:
            bad += 1; traceback.print_exc()
        print(f"{tabs.tabText(i):22s} {time.time() - t:.2f} s  mounted {len(QtWidgets._mounted)}  bytes {sum(len(str(x)) for x in bridge.log[n:])}")


def shared(widget):
    """Lists and dicts of the widget that its last message holds as such: a change of them would never be sent."""
    own, objs = {}, [widget, QtWidgets.QWidget.layout(widget), getattr(widget, "_q_hh", None), getattr(widget, "_q_vh", None)]
    for o in filter(None, objs):
        own.update({id(v): f"{type(o).__name__}.{k}" for k, v in vars(o).items() if isinstance(v, (list, dict))})
    own.pop(id(widget._q_sent), None)
    todo, found = [widget._q_sent], set()
    while todo:
        v = todo.pop()
        if id(v) in own:
            found.add(own[id(v)])
        todo += [x for x in (v.values() if isinstance(v, dict) else v) if isinstance(x, (list, dict, tuple))]
    return found


found = set().union(*(shared(x[1] if isinstance(x, tuple) else x) for x in (
    QtWidgets._mounted.values() if isinstance(QtWidgets._mounted, dict) else QtWidgets._mounted)))
print("sent without a copy:", sorted(found) or "nothing")
print("failed", bad + len(found))
