"""The window of the program in the browser: what a page needs beside the unchanged window code (files, solver, kept work)."""
import base64
import itertools
import os
import pickle
import threading
import time

import js
from pieces import unpack
from PySide6 import QtCore, QtGui, QtWidgets, bridge

_jobs: dict = {}
_q_ids = itertools.count(1)
_parts: dict = {}


def _too_large():
    return RuntimeError("The results are too large for the memory of the browser version (4 GB). Choose fewer rotor "
                        "positions or a coarser mesh, or save the project and run it with the desktop program.")


def _receive(tag, name, text, first, last):
    """Bytes from the page, in pieces."""
    if first:
        _parts[(tag, name)] = []
    if (tag, name) not in _parts:
        return  # (the rest of one that did not fit)
    try:
        _parts[(tag, name)].append(base64.b64decode(text))
    except MemoryError:
        del _parts[(tag, name)]
        if tag == "file":
            raise
        if tag == "result" and name in _jobs:  # (else the run would never end; an event more or less does not matter)
            _jobs[name]["result"] = [pickle.dumps((False, _too_large()))]
        return
    if not last:
        return
    parts = _parts.pop((tag, name))
    if tag == "file":
        os.makedirs("/files/in", exist_ok=True)
        with open("/files/in/" + name, "wb") as f:
            f.writelines(parts)
        _seen["/files/in/" + name] = _state(["/files/in/" + name])
    elif tag == "part":  # (a large event of a run)
        if name in _jobs:
            try:
                e = unpack(parts)
            except MemoryError:
                return
            _jobs[name]["event"](e)
    else:
        j = _jobs.get(name)
        if j is not None:
            j["result"] = parts


def _event(job, text):
    j = _jobs.get(job)
    if j is None:
        return
    if text.startswith("failed:"):
        j["result"] = [pickle.dumps((False, RuntimeError(text[7:])))]
    else:
        j["event"](pickle.loads(bytes.fromhex(text)))


def in_solver(fn, args, event, cancel, done):
    """``fn(*args, event, cancel)`` in the solver worker; ``done(ok, value)`` once it is there. The window stays usable."""
    job = next(_q_ids)
    j = _jobs[job] = {"event": event, "result": None}
    js.appJob(job, pickle.dumps((fn, args)))
    timer = QtCore.QTimer(interval=80)
    told = []

    def look():
        if cancel.cancelled and not told:
            told.append(1)
            js.appCancel()
        if j["result"] is not None:
            timer.stop()
            del _jobs[job]
            try:
                ok, value, *files = unpack(j["result"])
            except MemoryError:
                ok, value, files = False, _too_large(), []
            for p, b in (files[0] if files else {}).items():  # (the .fem file: for "Open .fem Folder")
                if b:
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb") as f:
                        f.write(b)
            done(ok, value)

    timer.timeout.connect(look)
    timer.start()
    j["timer"] = timer


def _plots():
    """What Pyodide's Matplotlib does differently from the one of the desktop program."""
    from matplotlib import backend_bases
    from matplotlib.backends import backend_agg, backend_qt
    from PySide6 import QtSvg

    if not hasattr(backend_qt, "_IconEngine"):  # (older: icons from pictures; the newer one draws the SVG files in the colour of the theme)
        class _IconEngine(QtGui.QIconEngine):
            def __init__(self, path, toolbar=None):
                super().__init__()
                self.image_path, self.toolbar = path, toolbar

            def _is_dark_mode(self):
                return self.toolbar.palette().color(self.toolbar.backgroundRole()).value() < 128

            def _devicePixelRatio(self):
                return self.toolbar.devicePixelRatioF() or 1

            def paint(self, painter, rect, mode, state):
                painter.drawPixmap(rect, self.pixmap(rect.size(), mode, state))

            def pixmap(self, size, _mode, _state):
                svg = self.image_path.with_suffix(".svg").read_bytes()
                if self._is_dark_mode():
                    svg = svg.replace(b"fill:black;", b"fill:white;").replace(b"stroke:black;", b"stroke:white;")
                p = QtGui.QPixmap(size)
                p.fill(QtCore.Qt.GlobalColor.transparent)
                q = QtGui.QPainter(p)
                QtSvg.QSvgRenderer(QtCore.QByteArray(svg)).render(q, QtCore.QRectF(0, 0, size.width(), size.height()))
                q.end()
                return p
        backend_qt._IconEngine = _IconEngine

    # a width of 919.9999999999999 is 920 pixels (else the last column of the picture stays unpainted)
    start = backend_agg.RendererAgg.__init__
    backend_agg.RendererAgg.__init__ = lambda self, w, h, dpi: start(self, round(w, 6), round(h, 6), dpi)

    def size(self, *, physical=False):
        return tuple(int(round(v / (1 if physical else self.device_pixel_ratio), 6)) for v in self.figure.bbox.max)
    backend_bases.FigureCanvasBase.get_width_height = size

    def get_renderer(self):  # as the newer Matplotlib: by whole pixels – 413.99999999999994 beside 414 threw the finished picture away
        key = (*self.get_width_height(physical=True), self.figure.dpi)
        if self._lastKey != key:
            self.renderer, self._lastKey = backend_agg.RendererAgg(*key), key
        return self.renderer
    backend_agg.FigureCanvasAgg.get_renderer = get_renderer


def _studies():
    """The runs of the window go to the solver worker; everything else about them is the program's."""
    from torqueforge.gui import results_panel as rp

    def start(self, *_q_a):
        self._q_state = 1
        self.started.emit()

        def done(ok, value):
            self._q_state = 2
            if ok:
                self.done.emit(*value)
            else:
                self.failed.emit(rp.femm_failure_text(value))
            self.finished.emit()
            _keep_soon()

        in_solver(rp.execute, (self.spec,), self._event, self.cancel, done)

    rp.StudyWorker.start = start

    def wait(self, *_q_a):
        loop = QtCore.QEventLoop()
        if self.isRunning():
            self.finished.connect(loop.quit)
            loop.exec()
        return True

    rp.StudyWorker.wait = wait


class _Job3d:
    """The run of an axial- or transverse-flux machine in the solver worker, as the window's ``Job``."""

    def __init__(self):
        from torqueforge.engine import CancelToken
        self.cancel_token, self.done = CancelToken(), False

    def cancel(self):
        self.cancel_token.cancel()

    def wait(self, timeout=None):
        end = time.time() + (600 if timeout is None else timeout)
        while not self.done and time.time() < end:
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
        return self.done


def _studies_3d():
    from torqueforge3d import workspace3d

    class Executor:
        def __init__(self, *_a): pass

        def submit(self, solve):
            v = dict(zip(solve.__code__.co_freevars, (c.cell_contents for c in solve.__closure__)))
            say, job = v["say"], _Job3d()
            kind = next(c for c in type(v["self"]).__mro__ if c.__module__.endswith(".evaluation"))

            def done(ok, value):
                job.done = True
                if not ok and not job.cancel_token.cancelled:
                    say("end", str(value) if str(value).startswith("3D (NGSolve)") else f"{type(value).__name__}: {value}")
                else:
                    say("end", "")
                _keep_soon()

            in_solver(solve_3d, (kind, v["work"], v["p"]), lambda m: say(*m), job.cancel_token, done)
            return job

    workspace3d.ThreadExecutor = Executor


def solve_3d(kind, work, p, event, cancel):
    """In the solver worker: the jobs of an axial- or transverse-flux machine."""
    try:
        kind.__new__(kind).solve_jobs(work, p, None, lambda e: event(("event", e)), cancel,
                                      lambda study, solver, result: event(("result", study, solver, result)),
                                      lambda k: event(("started", k)))
    except (ModuleNotFoundError, NotImplementedError) as e:  # (the second: 3D positions in processes of their own)
        if isinstance(e, ModuleNotFoundError) and (e.name or "").split(".")[0] not in ("ngsolve", "netgen"):
            raise
        raise RuntimeError("3D (NGSolve): 3D field solutions are not available in the browser version. Save the project "
                           "and run them with the desktop program.") from None


_seen: dict = {}


def _state(files):
    return sorted((f, os.path.getsize(f), os.path.getmtime(f)) for f in files)


def _open_local(path):
    """What the desktop shows in the file manager or a viewer: a folder comes as a zip file, a PDF in a new tab."""
    if os.path.isdir(path):
        import io
        import zipfile
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            for d, _s, fs in os.walk(path):
                for f in fs:
                    if f.lower().endswith((".fem", ".feh", ".slx", ".m", ".csv", ".png", ".mat", ".json")):
                        z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), path))
        if z.namelist():
            js.appSave((os.path.basename(path.rstrip("/")) or "folder") + ".zip", b.getvalue())
            return True
    elif os.path.isfile(path):
        with open(path, "rb") as f:
            js.appShow(os.path.basename(path), f.read())
        return True
    QtWidgets.QMessageBox.information(_window, "Open", "This file is not in the browser: it belongs to a run on another computer or of an "
                                      "earlier visit. Run the analysis again to get it.")
    return False


def _downloads():
    """Files the program has written for the user leave as downloads (a folder as one zip file)."""
    root = QtWidgets.FILES["out"]
    # (a project that was opened and is saved again: written where it was opened)
    todo = [(d, n) for d in (root, "/files/in") if os.path.isdir(d) for n in os.listdir(d)]
    for root, n in todo:
        p = os.path.join(root, n)
        files = [os.path.join(d, f) for d, _q_s, fs in os.walk(p) for f in fs] if os.path.isdir(p) else [p]
        try:
            state = _state(files)
        except OSError:  # (gone or no longer readable: the others still leave)
            continue
        if not state or _seen.get(p) == state:
            continue
        _seen[p] = state
        if os.path.isdir(p):
            import io
            import zipfile
            b = io.BytesIO()
            with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
                for f in files:
                    z.write(f, os.path.relpath(f, root))
            js.appSave(n + ".zip", b.getvalue())
        else:
            with open(p, "rb") as f:
                js.appSave(n, f.read())


_window = None
WATCH = 0  # s: print where the program is (tests)
_keep = None


class _Later:
    """The efficiency maps' thread: here after the window has shown the run ("computing …") – at once, their "done"
    would come before the results are in the panel, which then ignores it."""

    def __init__(self, target, **_kw):
        self.target = target

    def start(self):
        QtCore.QTimer.singleShot(60, self.target)


def _keep_soon():
    if _keep is not None:
        _keep.start()


def _keep_now():
    """The work as it is goes into the browser's own storage: a closed or reloaded page goes on with it."""
    import dataclasses

    from torqueforge.gui.window_project import save_project_file
    w = _window
    if w._femm_worker is not None or any(ws is not None and ws.running for ws in _workspaces(w)):
        return  # (kept after the run)
    if not (w._project_path or w.is_modified()):
        return  # (a blank model: the project of the last visit stays kept)
    path = "/files/kept/now.tqf"  # (work.tqf: the project of the last visit, on offer during this whole visit)
    os.makedirs("/files/kept", exist_ok=True)
    try:
        inputs = w._collect_inputs()
        study = w._results_study() if inputs["done"] else None
        if study is not None:
            inputs["result_inputs"] = w.session.result_inputs
            study = dataclasses.replace(study, derived=None)
        save_project_file(path, inputs, study, w._machine_results())
        with open(path, "rb") as f:
            js.appKeep(f.read())
        QtCore.QSettings("TorqueForge", "Web").setValue("web/name", os.path.basename(w._project_path or ""))
    except Exception:  # noqa: BLE001 – the work goes on, only not kept
        import traceback
        traceback.print_exc()


def _workspaces(w):
    e = getattr(w, "extension", None)
    return [getattr(e, "_afm", None), getattr(e, "_tfm", None)]


def _go_on(w):
    """A blank model at the start; the project of the last visit, if there is any, is offered in the head row."""
    global _window, _keep
    _window = w
    kept = "/files/kept/work.tqf"
    if os.path.isfile(kept):
        name = QtCore.QSettings("TorqueForge", "Web").value("web/name", "") or ""
        b = QtWidgets.QToolButton()
        b.setObjectName("flat")
        b.setText("Continue Last Project")
        b.setToolTip("Open the project of your last visit" + (f" ({name})" if name else "") + " as you left it. It is "
                     "kept in this browser only, until you change something in a new model.")

        def go_on():
            w.open_project(kept)  # (asks about unsaved changes)
            if w._project_path != kept:
                return
            w._project_path = "/files/in/" + name if name else None
            w._update_title()
            w._set_status("Your last project is back" + (f" ({name})." if name else "."), "ok")
            b.hide()
            with open(kept, "rb") as f:  # (the last project again, also after edits in the new model)
                js.appKeep(f.read())
            QtCore.QSettings("TorqueForge", "Web").setValue("web/name", name)

        b.clicked.connect(go_on)
        w.findChild(QtWidgets.QWidget, "leftPanel").layout().itemAt(0).layout().addWidget(b)  # (behind Help)
    _keep = QtCore.QTimer(singleShot=True, interval=2500)
    _keep.timeout.connect(_keep_now)


def _open(path):
    if _window is not None:
        _window.open_project(path)


def main(init):
    global _window, _keep
    import json
    if WATCH:
        import sys
        import traceback
        last = [time.time() + WATCH]
        def prof(f, _e, _q_a):
            if time.time() > last[0]:
                last[0] = time.time() + WATCH
                print("".join(traceback.format_stack(f)[-14:]))
        sys.setprofile(prof)
    bridge.screen, bridge.dpr = init["screen"][:2], init["screen"][2]
    QtCore.QSettings.store = json.loads(init["settings"] or "{}")
    QtGui.QStyleHints.scheme = "dark" if init["dark"] else "light"
    threading.Thread.start = lambda self: self.run()  # (no threads in the browser: at once instead)
    threading.Thread.join = lambda self, timeout=None: None
    threading.Thread.is_alive = lambda self: False
    from types import SimpleNamespace

    from torqueforge.engine import derived
    derived.threading = SimpleNamespace(Lock=threading.Lock, Thread=_Later)
    QtWidgets.EXTRA.update(file=lambda *a: _receive("file", *a), result=lambda *a: _receive("result", *a), event=_event, open=_open,
                           part=lambda *a: _receive("part", *a))
    QtCore.after_turn = _downloads
    import sys
    import types
    ed = sys.modules["matplotlib.backends.qt_editor"] = types.ModuleType("matplotlib.backends.qt_editor")  # (left out of Pyodide's Matplotlib)
    ed.__path__ = []
    ed.figureoptions = sys.modules["matplotlib.backends.qt_editor.figureoptions"] = types.ModuleType("figureoptions")
    _plots()
    _studies()
    import torqueforge3d.gui as g
    _studies_3d()
    if init.get("test") == "full":  # (the start as for everybody, with lines of Python from the page's console)
        def run(code):
            import traceback
            try:
                exec(code, {"w": _window, "g": g, "Q": QtWidgets, "bridge": bridge, "time": time, "js": js, "os": os})
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            print("ok")
        QtWidgets.EXTRA["py"] = run
    elif init.get("test"):  # (tests on this computer: the main window alone, as the program's own screenshot script builds it)
        return _test(g, init["test"])
    from torqueforge.gui import app as tf_app
    tf_app.available = lambda: True  # (the field solver runs in the workers of the page)
    MainWindow = tf_app.MainWindow
    update = MainWindow._update_modified

    def changed(self):
        update(self)
        _keep_soon()

    MainWindow._update_modified = changed
    show = MainWindow.show

    def first(self):
        MainWindow.show = show
        show(self)
        QtCore.QTimer.singleShot(0, lambda: _go_on(self))

    MainWindow.show = first
    g.main()


def _test(g, theme_name):
    import traceback

    from torqueforge.gui import theme
    app = QtWidgets.QApplication([])
    t = time.time()
    theme.apply(app, theme_name)
    with theme.deferred_style_sheet(app):
        w = g.main_window()
    print("built in", round(time.time() - t, 2), "s")
    w.show()
    print("shown after", round(time.time() - t, 2), "s")
    space = {"w": w, "app": app, "g": g, "Q": QtWidgets, "bridge": bridge, "time": time, "js": js}

    def run(code):  # (a line of a test, from the page's console)
        try:
            exec(code, space)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        print("ok")

    def geo():
        import json

        import geo
        all_ = {}

        def pump():
            for _ in range(6):
                app.processEvents()
        geo.views(w, pump, lambda n: all_.__setitem__(n, geo.dump(w)))
        x = js.XMLHttpRequest.new()
        x.open("POST", "/geo_" + theme_name, False)
        x.send(json.dumps(all_))

    space["geo"] = geo
    QtWidgets.EXTRA["py"] = run
    app.exec()
