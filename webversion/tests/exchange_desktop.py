"""The real desktop window opens out/web_<type>.tqf; the same machine solved anew on the desktop, saved by the
window -> out/desk_<type>.tqf.  python tests/exchange_desktop.py <type>"""
import json, os, sys, tempfile
sys.path.insert(0, os.environ.get("TORQUEFORGE_REPO", os.path.abspath(".."))); os.environ["QT_QPA_PLATFORM"] = "offscreen"
def main(kind):
    from PySide6 import QtCore, QtWidgets
    from torqueforge.engine import Session
    from torqueforge.gui import window_common
    import torqueforge.gui.app as app_mod
    ini = os.path.join(tempfile.mkdtemp(prefix="tf_ex_"), "tf.ini")  # never the user's settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    said = []
    for n in ("warning", "critical", "information"):
        setattr(QtWidgets.QMessageBox, n, staticmethod(lambda *a, **k: said.append(a[1:3])))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    web = json.load(open(f"out/web_{kind}.json", encoding="utf-8")); path = os.path.abspath(f"out/web_{kind}.tqf")
    w = app_mod.MainWindow(); w.open_project(path); app.processEvents()
    norm = lambda d: json.loads(json.dumps(d, default=str))
    mine, theirs = norm(w.session.to_dict()), web["inputs"]
    def diff(a, b, at=""):
        if isinstance(a, dict) and isinstance(b, dict):
            return [x for k in a.keys() | b.keys() for x in diff(a.get(k, "missing"), b.get(k, "missing"), f"{at}.{k}")]
        return [] if a == b else [(at, a, b)]
    d = diff(mine, theirs)
    shown = w.session.results
    print(kind, "window: messages", said, "| inputs different", len(d), [str(x)[:120] for x in d[:6]], "| open", w.session.plan_status()[0]["counts"], "|", w.status.text()[:120])
    a = Session.load(path); print("summary in the window = file:", shown.summary_text() == a.results.summary_text())
    s = Session.from_dict(a.to_dict()); s.run(processes=4, femm_window=False); s.save(f"out/desk_{kind}.tqf")
    x, y = a.results.summary_text().splitlines(), s.results.summary_text().splitlines()
    print("solved anew:", sum(p == q for p, q in zip(x, y)), "of", len(x), "rows equal")
    for p, q in zip(x, y):
        if p != q: print("   browser", " ".join(p.split()), "\n   desktop", " ".join(q.split()))
    w2 = app_mod.MainWindow; w._mark_clean(); w.open_project(os.path.abspath(f"out/desk_{kind}.tqf")); print("messages", said)
    json.dump(norm(w.session.to_dict()), open(f"out/desk_{kind}.json", "w"))
    sys.stdout.flush(); os._exit(0)
if __name__ == "__main__":
    main(sys.argv[1])
