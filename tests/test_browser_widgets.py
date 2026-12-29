"""The window classes of the browser version (``webversion/qtweb``), without a browser: in a process of its own, since they
replace PySide6. Each case is one that ended or blocked the program in the browser."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HEAD = """
import sys
sys.path[:0] = [r"%s"]
from PySide6 import QtCore, QtGui, bridge
from PySide6 import QtWidgets as Q
app = Q.QApplication([])
""" % (ROOT / "webversion" / "qtweb")

CASES = {
    "a faulty widget leaves the others alive": """
seen = []
old, sys.excepthook = sys.excepthook, lambda t, e, tb: seen.append(str(e)) if str(e) == "faulty" else old(t, e, tb)
class Bad(Q.QLabel):
    def _q_sync(self): raise ValueError("faulty")
b, g = Bad("x"), Q.QLabel("good")
for i, x in enumerate((b, g), 9001): x.isVisible = lambda: True; x._q_id = i; Q._mounted[i] = x
n = len(bridge.log)
b._q_dirt(); g._q_dirt(); Q.flush()
assert seen == ["faulty"], seen
assert "good" in str(bridge.log[n:])
""",
    "a page that moves between tabs and comes back is placed again": """
tabs, page = Q.QTabWidget(), Q.QLabel("graph")
hosts = [Q.QWidget() for _ in range(3)]
for i, h in enumerate(hosts): Q.QVBoxLayout(h); tabs.addTab(h, str(i))
def show(i, move=True):
    if move and page.parent() is not hosts[i]: hosts[i].layout().addWidget(page); page.show()
    tabs.setCurrentIndex(i); app.processEvents(); Q.flush()
tabs.show(); show(0); show(1)
show(2, False)
hosts[0].layout().addWidget(page); hosts[1].layout().addWidget(page)  # away and back while its tab is hidden
n = len(bridge.log); show(1)
placed = [op for ops in bridge.log[n:] for op in ops if op[0] == "set" and op[1] == hosts[1]._q_id and "lay" in op[2]]
assert placed and str(page._q_id) in str(placed[-1][2]["lay"]), bridge.log[n:]
""",
    "the zoom rectangle of a graph": """
from PySide6.QtCore import Qt
p = QtGui.QPen(QtGui.QColor("black"), 2.0)
p.setDashPattern([3, 3]); p.setDashOffset(3)
assert p.css()[1:3] == [2.0, [3, 3]] and p.css()[5] == 3, p.css()  # (in widths of the pen, as the page draws them)
assert QtGui.QPen(p).dashOffset() == 3 and QtGui.QPen().css()[2] == 0
""",
    "a result in pieces": """
import pickle, numpy as np
from pieces import unpack
x = {"a": np.arange(9003.0), "b": ["text", 1, None], "c": np.ones((3, 5), order="F"), "d": b"q" * 7000}
for protocol in (0, 2, 4, 5):
    raw = pickle.dumps(x, protocol)
    for n in (1, 7, 65536, 10**9) if len(raw) < 10**6 or protocol else (65536,):
        if n < 10 and protocol != 5: continue
        parts = [raw[i:i + n] for i in range(0, len(raw), n)]
        y = unpack(parts)
        assert not parts and y["b"] == x["b"] and y["d"] == x["d"] and all(np.array_equal(x[k], y[k]) for k in "ac")
""",
    "a font takes over what it does not set": """
f, o = QtGui.QFont(), QtGui.QFont("Arial", 20)
f.setBold(True)
r = f.resolve(o)
assert (r.family(), r.pointSizeF(), r.bold()) == ("Arial", 20.0, True)
assert f.family() != "Arial"
""",
    "a modal dialog takes the input of the windows below": """
w = Q.QWidget(); c = Q.QCheckBox("tick", w); l = Q.QVBoxLayout(w); l.addWidget(c); w.show(); app.processEvents(); Q.flush()
assert not Q._q_blocked_by_dialog(c)
d = Q.QDialog(w); inside = Q.QCheckBox("in", d); Q.QVBoxLayout(d).addWidget(inside); d.open(); app.processEvents(); Q.flush()
assert Q._q_blocked_by_dialog(c) and not Q._q_blocked_by_dialog(inside)
d.reject()
assert not Q._q_blocked_by_dialog(c)
""",
}


@pytest.mark.parametrize("name", CASES)
def test_browser_widgets(name):
    p = subprocess.run([sys.executable, "-c", HEAD + CASES[name]], check=False, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-1500:]
