"""Positions of all visible widgets of a window, the same way for real Qt and the page (test of the look).
    ../.venv/Scripts/python.exe qtweb/geo.py [dark|light] [1500x900]     -> out/geo/qt_*.json, *.png  (real Qt)
    ...                                     qtweb/geo.py compare [dark|light] [n]    -> differences to out/browser_geo_*.json"""
import json
import os
import sys

OFF = False  # (True: without Windows' own fonts)
STOP = ("QComboBox", "QAbstractSpinBox", "QAbstractItemView", "QTextEdit", "QPlainTextEdit", "QScrollBar", "QLineEdit", "QMenu")
SKIP = ("QScrollBar", "QMenu", "QRubberBand", "QSizeGrip", "QSplitterHandle", "QHeaderView", "QAbstractScrollAreaScrollBarContainer")


def dump(top):
    from PySide6 import QtCore, QtWidgets
    stop = tuple(getattr(QtWidgets, n) for n in STOP)
    out, zero = [], QtCore.QPoint(0, 0)

    def walk(w, path):
        kids = {}
        def collect(p):
            for c in p.children():
                if not isinstance(c, QtWidgets.QWidget) or c.isWindow() or not c.isVisible() or type(c).__name__ in SKIP:
                    continue
                if c.objectName().startswith("qt_"):
                    if type(c).__name__ != "QTabBar" and not c.objectName().startswith("qt_toolbar_ext"):
                        collect(c)
                    continue
                if type(c).__name__ == "QTabBar" and isinstance(p, QtWidgets.QTabWidget):
                    continue
                t = ""
                for a in ("text", "title"):
                    f = getattr(c, a, None)
                    if callable(f):
                        try:
                            t = str(f())[:24]
                        except Exception:  # noqa: BLE001
                            t = ""
                        break
                if isinstance(c, QtWidgets.QAbstractSpinBox):
                    t = ""
                if hasattr(c, "_q_ask_geo"):
                    c._q_geo = None  # (the page itself, not what it last told)
                p0 = c.mapTo(top, zero)
                kids.setdefault((type(c).__name__, c.objectName(), t), []).append((p0.y(), p0.x(), c))
        collect(w)
        for (cls, name, t), l in kids.items():
            l.sort(key=lambda v: v[:2])
            for i, (y, x, c) in enumerate(l):
                k = f"{path}/{cls}{'#' + name if name else ''}{'[' + t + ']' if t else ''}{i or ''}"
                out.append([k, round(x), round(y), round(c.width()), round(c.height())])
                if not isinstance(c, stop):
                    walk(c, k)
    walk(top, "")
    return out


def views(w, pump, each):
    """All steps and views of the radial, axial and transverse flux machine."""
    from PySide6.QtWidgets import QAbstractButton
    _views(w, pump, each)
    for text, pre in (("Axial Flux", "afm_"), ("Transverse Flux", "tfm_"), ("Radial Flux", "")):
        w.tabs.setCurrentIndex(0); pump()
        next(b for b in w.findChildren(QAbstractButton) if b.text() == text).click(); pump()
        if pre:
            _views(w, pump, lambda n, pre=pre: each(pre + n))


def _views(w, pump, each):
    first = w.main_tabs.currentIndex()
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i); pump(); each(f"step{i:02d}")
    w.tabs.setCurrentIndex(0)
    for i in range(w.main_tabs.count()):
        if w.main_tabs.isTabVisible(i):
            w.main_tabs.setCurrentIndex(i); pump(); each(f"view{i:02d}")
    w.main_tabs.setCurrentIndex(first); pump()


def desktop(mode, size):
    if OFF:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path[0] = root
    from PySide6 import QtCore
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication
    QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
    for s in QtCore.QSettings.Scope: 
        for f in (QtCore.QSettings.Format.IniFormat, QtCore.QSettings.Format.NativeFormat):
            QtCore.QSettings.setPath(f, s, os.path.abspath("out/geo/settings"))
    app = QApplication(sys.argv[:1])
    from torqueforge.gui import theme
    import torqueforge3d.gui as g
    from pyqtgraph.opengl import GLViewWidget
    GLViewWidget.paintGL = lambda self: None  # (nothing to draw into while the window is hidden)
    theme.apply(app, mode)
    with theme.deferred_style_sheet(app):
        w = g.main_window()
    w.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen); w.resize(*map(int, size.split("x"))); w.show()
    print("font", app.font().family(), app.font().pointSizeF(), "scale", w.devicePixelRatioF(), app.platformName(), w.size())
    def pump():
        for _ in range(20): app.processEvents()
    pump()
    all_ = {}
    def each(n):
        all_[n] = dump(w); w.grab().save(f"out/geo/qt_{mode}_{n}.png")
    views(w, pump, each)
    json.dump(all_, open(f"out/geo/qt_{mode}.json", "w"))
    print({k: len(v) for k, v in all_.items()}, flush=True)
    os._exit(0)


def compare(mode, n):
    """Only the causes: place within the parent and size, one line per kind of difference."""
    sys.stdout.reconfigure(encoding="utf-8")
    import re
    a, b = json.load(open(f"out/geo/qt_{mode}.json")), json.load(open(f"out/browser_geo_{mode}.json"))
    kinds, seen, tot, good = {}, set(), 0, 0
    for v in a:
        A, B = {r[0]: r[1:] for r in a[v]}, {r[0]: r[1:] for r in b.get(v, [])}
        off = sum(max(abs(p - q) for p, q in zip(A[k], B[k])) > 1 for k in A if k in B)
        print(f"{v}: {len(A)} in Qt, {len(B)} on the page, off by >1 px {off}")
        for k in sorted(A.keys() ^ B.keys()):
            if k not in seen:
                seen.add(k); print("   -" if k in A else "   +", k[-120:], A.get(k) or B.get(k))
        for k in A:
            if k not in B:
                continue
            up = k.rsplit("/", 1)[0]
            while up and (up not in A or up not in B):
                up = up.rsplit("/", 1)[0]
            P, Q = A.get(up, [0] * 4), B.get(up, [0] * 4)
            p, q = [A[k][0] - P[0], A[k][1] - P[1], *A[k][2:]], [B[k][0] - Q[0], B[k][1] - Q[1], *B[k][2:]]
            d = tuple(y - x for x, y in zip(p, q)); tot += 1
            if max(map(abs, d)) <= 1:
                good += 1; continue
            c = re.sub(r"\[.*?\]|\d+$", "", k.split("/")[-1]), re.sub(r"\[.*?\]|\d+$", "", up.split("/")[-1])
            kinds.setdefault((c, d), []).append((v, k, p, q))
    print(f"in place within the parent (1 px): {good} of {tot}")
    for (c, d), l in sorted(kinds.items(), key=lambda x: -len(x[1]))[:n]:
        v, k, p, q = l[0]
        print(f"{len(l):4d} {c[1]} > {c[0]}  d{d}  {v} {k[-70:]} Qt{p} page{q}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["compare"]:
        compare(a[1], int(a[2]) if len(a) > 2 else 12)
    else:
        desktop(a[0] if a else "dark", a[1] if len(a) > 1 else "1500x900")
