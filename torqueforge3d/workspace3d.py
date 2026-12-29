"""The window side of :class:`torqueforge3d.evaluation3d.Evaluation3d`, shared by
:class:`torqueforge3d.afm.gui_afm.AfmWorkspace` and :class:`torqueforge3d.tfm.gui_tfm.TfmWorkspace`: the shared inputs
read from and written to the TorqueForge tabs, the runs with their status lines and the content of the Results view
(table, graphs, field). A run is that of the sessions (:mod:`torqueforge3d.runs3d`) in a thread; its messages and results
arrive in the window thread. What the inputs ask for and which results belong to them is decided in :mod:`torqueforge3d.evaluation3d`.

A workspace using :class:`Extras3dMixin` provides ``win`` (the main window), ``results_view`` and ``running``.
"""

from __future__ import annotations

import contextlib
import time
import traceback

from PySide6.QtCore import QObject, QTimer, Signal

from torqueforge.core import stale_notice
from torqueforge.engine.execution import Job, ThreadExecutor

from .analyses3d import plan3d
from .evaluation3d import EXTRAS_TITLE, LIVE_3D_KEYS, Evaluation3d  # noqa: F401 – re-exported
from .report3d import SOLVER_LABEL

# section of the shared inputs -> the forms of the main window that show it (the materials: win.material_forms)
SECTION_FORMS = {"winding": ("winding_form",), "excitation": ("excitation_form", "limits_form"),
                 "operating": ("speed_form",), "femm": ("femm_form",), "analyses": ("analysis_form",),
                 "calibration": ("cal_form",), "temperature": ("temp_form",), "resistance": ("loss_form",)}


def form_sections(win) -> dict:
    """The shared inputs of the TorqueForge tabs of ``win`` as :func:`torqueforge3d.evaluation3d.shared_sections`."""
    out: dict = {"materials": win.material_values(), "instances": int(win._instances())}
    for section, forms in SECTION_FORMS.items():
        if section != "calibration":  # (part of the material values)
            out[section] = {k: v for name in forms for k, v in getattr(win, name).values().items()}
    return out


def apply_sections(win, updates: list[tuple[str, dict]]) -> None:
    """Write ``(section, values)`` into the TorqueForge tabs of ``win`` (no signals; the caller refreshes)."""
    for section, values in updates:
        forms = (win.material_forms.values() if section == "materials"
                 else [getattr(win, name) for name in SECTION_FORMS[section]])
        for form in forms:
            form.set_values(values)


class _RunMessages(QObject):
    """What the thread of a run says: ``(number of the run, message)``, received in the window thread."""

    message = Signal(int, object)


class Extras3dMixin(Evaluation3d):
    """See the module docstring."""

    # ------------------------------------------------------------------ runs
    def _init_runs(self) -> None:
        self._work: list[tuple] = []  # the jobs of the run (Runs3d.start_jobs)
        self._current: tuple[str, str] | None = None  # (study, field model) being solved; None: no run
        self._left = 0  # jobs after it
        self._job: Job | None = None
        self._run_no = 0  # (messages of an earlier run that arrive late are ignored)
        self._stopping = False
        self.run_failed = False
        self._progress = ""
        self._t0 = 0.0
        self._fem3d = self.new_client()  # the 3D process stays between the runs
        self._messages = _RunMessages(self)
        self._messages.message.connect(self._on_message)
        self._tick = QTimer(self, interval=500)  # elapsed time
        self._tick.timeout.connect(self._show_progress)

    @property
    def running(self) -> bool:
        return self._current is not None

    def study_title(self, study: str) -> str:
        """The name of a study in the status line."""
        raise NotImplementedError

    def study_line(self, study: str, solver: str, summary: dict) -> str:
        """The main result of a study for the status line."""
        raise NotImplementedError

    def run_warning(self) -> str:
        """A warning about the results of the run just done ("" none)."""
        return ""

    def run(self) -> None:
        """Run the ticked analyses with the chosen model(s); results of the current inputs are kept, not solved
        again."""
        if self.running:
            return
        self.refresh()
        if self.errors:
            self._set_status("Invalid inputs: " + " ".join(self.errors), "error")
            return
        p = self.params()
        if not self.anything_ticked(p):
            self._set_status("Select at least one analysis in the Analyses step.", "error")
            return
        jobs = self.start_run(p)
        self._show_on_results_tab()
        if not jobs:
            self._show_results()
            self._set_status("All selected analyses are already done for the current inputs – results shown. "
                             "Change an input or a setting to run them again.", "ok")
            return
        self._work = work = self.start_jobs(p, jobs)
        self._run_no += 1
        self._stopping, self._t0 = False, time.time()
        self._on_started(0)
        no, client = self._run_no, self._fem3d

        def say(*message) -> None:
            with contextlib.suppress(RuntimeError):  # (the window was closed meanwhile)
                self._messages.message.emit(no, message)

        def solve(token) -> None:
            try:
                self.solve_jobs(work, p, client, lambda e: say("event", e), token,
                                lambda study, solver, result: say("result", study, solver, result),
                                lambda k: say("started", k))
            except BaseException as e:  # noqa: BLE001 – reported in the window
                if not token.cancelled:
                    traceback.print_exc()
                say("end", "" if token.cancelled else str(e) if str(e).startswith(SOLVER_LABEL["fem3d"])
                    else f"{type(e).__name__}: {e}")
            else:
                say("end", "")

        self.results_view.stop_button.setEnabled(True)
        self.results_view.run_button.setEnabled(False)
        self._tick.start()
        self._job = ThreadExecutor("torqueforge3d run").submit(solve)
        self.running_changed.emit(True)

    def _on_message(self, no: int, message: tuple) -> None:
        if no != self._run_no or not self.running:
            return
        kind, *args = message
        if kind == "started":
            self._on_started(*args)
        elif kind == "event":
            text = getattr(args[0], "text", "")
            if text and not self._stopping:
                self._progress = text
                self._show_progress()
        elif kind == "result":
            self._on_result(*args)
        elif args[0]:
            title = SOLVER_LABEL.get(self._current[1], "")
            self._finish(args[0] if args[0].startswith(title) else f"{title}: {args[0]}", "error")
        elif self._stopping:
            self._finish("Stopped.", "warn")
        else:
            self._finish(f"Done in {time.time() - self._t0:.0f} s: {self._result_line()}", "ok")

    def _on_started(self, k: int) -> None:
        self._current, self._left = self._work[k][:2], len(self._work) - k - 1
        self._progress = "starting …"
        self._show_progress()

    def _on_result(self, study: str, solver: str, result) -> None:
        if self._stopping:
            return
        self.store_result(study, solver, result, self._run_params)
        try:
            self._show_results(None if study == "extras" else study)
        except Exception as e:  # noqa: BLE001 – a display error must not stop the run
            traceback.print_exc()
            self.results_view.set_status(f"Results display: {e}", "error")

    def _job_title(self, study: str, solver: str) -> str:
        return ""  # (named by the status line)

    def _show_progress(self) -> None:
        if not self.running:
            return
        study, solver = self._current
        left = f" (then {self._left} more)" if self._left else ""
        title = EXTRAS_TITLE if study == "extras" else self.study_title(study)
        self.results_view.set_status(f"{title}, {SOLVER_LABEL[solver]}: {self._progress}{left} – "
                                     f"{time.time() - self._t0:.0f} s", "busy")

    def _result_line(self) -> str:
        parts = [self.study_line(study, solver, r.summary()) for (study, solver), r in self.results.items()]
        extra = self.extras_line()  # (a run of the further analyses only: named too)
        return ", ".join(parts + ([extra] if extra else []))

    def _show_on_results_tab(self) -> None:
        tabs = getattr(self.win, "main_tabs", None)
        if tabs is not None and self.active:
            tabs.setCurrentWidget(self.results_view)

    def _set_status(self, text: str, kind: str) -> None:
        self.results_view.set_status(text, kind)
        self._show_on_results_tab()

    def _show_results(self, study: str | None = None) -> None:
        self.show_results_view(study)

    def stop(self) -> None:
        """Stop the run: 2.5D after the running FEMM problems, 3D at once (the 3D process ends)."""
        if not self.running:
            return
        self._stopping = True
        self._job.cancel()
        self._progress = "stopping …"
        self._show_progress()

    def end_run(self, text: str) -> None:
        """Stop the run and wait for its end, with the status ``text`` (other inputs are about to be shown)."""
        if self.running:
            self.stop()
            self._job.wait(10)
            self._finish(text, "warn")

    def _finish(self, text: str, kind: str) -> None:
        self.run_failed = kind == "error"
        self._current, self._work = None, []
        self._tick.stop()
        self.results_view.stop_button.setEnabled(False)
        self.results_view.run_button.setEnabled(True)
        self._show_results()
        warn = self.run_warning() if kind == "ok" else ""
        if warn:
            text, kind = f"{text}<br>{warn}", "warn"
        self.results_view.set_status(text, kind)
        self.running_changed.emit(False)
        self._show_stale(text)

    def wait(self, timeout: float = 600.0) -> bool:
        """Process events until the run ends (scripts, tests); False on timeout."""
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        t0 = time.time()
        while self.running and time.time() - t0 < timeout:
            app.processEvents()
            time.sleep(0.02)
        return not self.running

    def close(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self._job.wait(30)
        self._fem3d.close()

    @property
    def results(self) -> dict:
        """The study results: (study, field model) -> result."""
        return self.results_by_study

    @results.setter
    def results(self, value: dict) -> None:
        self.results_by_study = value

    # ------------------------------------------------------------------ inputs
    def analysis_values(self) -> dict:
        """The Analyses tab plus the maximum speed of the Operating Point tab; the mechanics are not offered for the
        axial- and transverse-flux machines (for now)."""
        return self.win.analysis_form.values() | {"n_max": self.win.speed_form.values().get("n_max", 10000.0),
                                                  "run_mech": False}

    # ------------------------------------------------------------------ project file
    def restore_results(self, stored: dict | None) -> list[str]:
        """Take over the results of a project (:meth:`stored_results`; None: forget those so far) and show them;
        returns the names of the parts that could not be read (run again)."""
        failed = self.apply_stored_results(stored)
        self.show_results_view()
        self._stale_shown = ""
        text = f" Not restored (run again): {', '.join(failed)}." if failed else ""
        if self.results_by_study or self.extras:
            self.results_view.set_status("Results restored from the project." + text, "warn" if failed else "info")
            self._show_stale()
        else:
            self.results_view.set_status("No results yet – tick the analyses in the Analyses step and run them." + text,
                                         "warn" if failed else "idle")
        return failed

    # ------------------------------------------------------------------ stale results
    def _show_stale(self, prefix: str = "") -> None:
        """The stale notice in the status line (``prefix``: the status it follows, e.g. the end of a run); back to a
        plain status when nothing is stale any more."""
        if self.running:
            return
        try:
            names = self.stale_names()
        except Exception:  # noqa: BLE001 – invalid inputs: the views report them, no notice
            names = []
        notice = stale_notice(names)
        shown = getattr(self, "_stale_shown", "")
        if notice:
            text = f"{prefix} · {notice}" if prefix else notice
            self.results_view.set_status(text, "warn")
            self._stale_shown = text
        elif shown:
            self._stale_shown = ""
            if not prefix and self.results_view.status.text() == shown:  # (not a newer status)
                self.results_view.set_status("The results shown belong to the current inputs.", "ok")

    # ------------------------------------------------------------------ the analyses text
    def extra_card_lines(self, p: dict) -> dict[str, tuple[str, int]]:
        """The summary line of the cards of the further analyses – each as if ticked, in the words of the
        radial-flux cards ("… = N solutions") – and its number of field solutions."""
        from torqueforge.gui.cards import card_line

        a = self.analysis_values()
        solver = self.backend_solver(p)
        model = {"slices": "2.5D", "fem3d": "3D", "hybrid": "hybrid"}.get(solver, solver)
        out = {}
        for card, run, parts in (("fluxmap", "run_fluxmap", ("fluxmap",)),
                                 ("torque_speed", "run_torque_speed", ("angle_sweep",)),
                                 ("demag", "run_demag", ("demag", "demag_map"))):
            try:
                plan = plan3d(a | {run: True})
                own = tuple(x for x in parts if plan.get(x))
                if card == "torque_speed" and not own:  # (evaluated live from the flux maps)
                    out[card] = (card_line(card, plan, ("fluxmap",)) + ", evaluated live", 0)
                    continue
                n = sum(self.part_solutions(x, plan, p) for x in own)
                out[card] = (f"{card_line(card, plan, own)} · {model} = {n} solution{'s' if n != 1 else ''}", n)
            except Exception:  # noqa: BLE001 – inputs being filled in
                out[card] = ("", 0)
        return out

    # ------------------------------------------------------------------ live evaluations
    def results_shown(self) -> bool:
        tabs = getattr(self.win, "main_tabs", None)
        return tabs is not None and tabs.currentWidget() is self.results_view

    def update_results_if_shown(self) -> None:
        """Inputs changed: the live evaluations of the Results view follow when it is shown (else when it is shown
        next, :meth:`redraw` of the workspace)."""
        self._results_dirty = True
        if self.results_shown() and not self.running:  # (no results yet: the model and the machine constants)
            self._results_dirty = False
            self.show_results_view()

    def show_results_view(self, study: str | None = None) -> None:
        from .report3d import all_rows
        from .results3d import extra_graphs, study_graphs

        rv = self.results_view
        ctx = self.results_context()
        order = self.study_order(ctx["summaries"])
        rows = all_rows(ctx)
        graphs = study_graphs(ctx["results"], order, tfm=self.is_tfm) + extra_graphs(
            ctx["extras"], ctx["torque_speed"], ctx["demag_eval"], ctx["mech"], ctx["mech_eval"])
        fields: dict = {}
        for (s, solver), r in ctx["results"].items():
            fields.setdefault(s, {})[solver] = r
        rv.show_content(rows, graphs, fields, order)
        ex = ctx["extras"]
        rv.show_demag(getattr(ex, "demag", None), ctx["demag_eval"], *self.demag_copies(ctx["params"]),
                      params=ctx["params"])
        if study is not None:
            i = rv.study_combo.findData(study)
            if i >= 0 and i != rv.study_combo.currentIndex():
                rv.study_combo.setCurrentIndex(i)
