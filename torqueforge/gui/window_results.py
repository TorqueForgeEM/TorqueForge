"""Runs of the window's engine session and the results on show: current, stale (greyed) or none."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from .. import core
from ..core import PART_NAMES, PARTS
from ..femm import build_model
from ..femm.runner import StudyResult, femm_instances
from . import window_common as common
from .extension import extensible
from .femm_procs import end_processes, own_femm_processes
from .results_panel import StudyWorker, stale_tabs
from .window_common import (
    MAPS_BUSY,
    RUN_SHELVED,
    RUN_STALE,
    SEC_PER_SOLUTION_KEY,
    SHELVED_NOTICE,
    STOP_GRACE_MS,
    log_exception,
    solver_words,
    study_unit,
)


class ResultsAndRuns:
    """Runs of the window's engine session and the results on show: current, stale (greyed) or none. A part of ``MainWindow``."""

    def _results_study(self):
        """The study of the results that belong to the current inputs (None: none) – what the panel shows, unless it
        keeps showing results of earlier inputs (greyed)."""
        return self._current_view if self._frozen else self.results_panel.study

    def _sync_stale_overlay(self) -> None:
        """Grey the result tabs that show results of earlier inputs (Reset Settings / Run Simulation over them)."""
        rp = getattr(self, "results_panel", None)
        if rp is None:
            return
        if rp.study is None:
            rp.set_stale_overlay(set())
        elif self.session.outdated:
            rp.set_stale_overlay({"all"})
        else:
            rp.set_stale_overlay(stale_tabs(self._grey_parts + self._grey_derived))

    def _show_outdated(self, notice: str = SHELVED_NOTICE) -> None:
        """The model inputs changed (geometry, winding, excitation, materials or FEMM model): the results stay on
        show, greyed, as results of the earlier inputs – back when the inputs are (or Reset Settings), replaced by the
        next run."""
        rp = self.results_panel
        self._done, self._view_key = {}, None
        self._current_view, self._frozen, self._seen_key, self._outdated_shown = None, True, None, True
        rp.set_stale([], SHELVED_NOTICE, always=True)
        rp.set_status(notice, "warn")
        self._sync_stale_overlay()
        self._update_done_marks()

    def reset_settings(self) -> None:
        """Reset Settings (stale overlay): every input back to the values the results shown were computed with – the
        display choices (view, colours, the graphs chosen) stay; the results are current again."""
        study, done, _sig = self.session.stored
        if self._femm_worker is not None or study is None:
            return
        rp = self.results_panel
        self.sync_session()
        inputs, now = self.session.result_inputs, self.session.inputs
        ok = self.session.reset_inputs()
        base = self.session.inputs
        tabs = (self.main_tabs.currentIndex(), rp.tabs.currentIndex(), rp.view_state())
        try:
            self._apply_inputs(base)
        except Exception as e:  # noqa: BLE001 – the inputs of the session as they were
            self._apply_inputs(now)
            self._set_stored(study, done, result_inputs=inputs)
            rp.set_status(f"The settings could not be reset: {e}", "error")
            return
        if ok:
            self._set_stored(study, done, ("↺ Settings reset to those of the results shown", "ok"),
                             result_inputs=inputs)
        else:  # (not expected: inputs this version reads differently) – nothing stale shown as current
            rp.set_status("The settings were reset, but they do not reproduce the inputs of the results – run "
                          "the analyses again.", "warn")
        rp.set_view_state(tabs[2])
        self.main_tabs.setCurrentIndex(tabs[0])
        rp.tabs.setCurrentIndex(tabs[1])
        self._update_done_marks()
        self._changed()

    def _result_signature(self) -> str:
        """Fingerprint of every input that changes the FEMM results – as the engine computes it for the inputs a run
        solves (the forms round derived dimensions, the engine recomputes them)."""
        inputs = self._form_inputs()
        # asked for many times per edit: computed once per set of inputs (what no radial-flux result depends on – the
        # view, the load data, the sections of other machine classes – is left out of the comparison)
        key = repr([(k, v) for k, v in inputs.items() if k not in ("display", "load_data", *self._extra_sections)])
        if self._sig_memo[0] != key:
            self._sig_memo = (key, core.signature_of(core.complete(inputs)))
        return self._sig_memo[1]

    @extensible
    def _update_done_marks(self) -> None:
        """Green "(done)" on every analysis whose results exist for the current inputs and settings."""
        if not hasattr(self, "analysis_form"):
            return
        try:
            marks = self.session.done_marks()
        except Exception:  # noqa: BLE001 – inputs that cannot be planned: said where they are shown
            marks = {}
        for key, done in marks.items():
            self.analysis_form.set_done(key, done, "Results for the current inputs exist – not solved again. "
                                                   "Change an input (or a setting of this analysis) to re-run it."
                                        if done else "")
        # the drive-cycle losses: no FEMM run of their own – done with the efficiency map once the losses along the
        # load profile are evaluated (in the background after a run: marked when the maps are there)
        rp = getattr(self, "results_panel", None)
        cycle = marks.get("run_effmap", False) and rp is not None and rp.profile_result is not None
        self.analysis_form.set_done("run_cycle_losses", cycle,
                                    "The losses along the load profile are evaluated from the efficiency map of the "
                                    "current inputs." if cycle else "")

    def _check_results_current(self) -> None:
        """The session takes the inputs of the forms; results of another model are greyed (and it is said at once
        that a running analysis no longer matches the inputs)."""
        self._changed()  # (an input changed: the "*" of unsaved changes)
        rp = getattr(self, "results_panel", None)
        if rp is None:
            return
        self.sync_session()
        if rp.study is None and hasattr(self, "_constants_timer"):
            self._constants_timer.start()  # no results: the machine constants of the inputs in the table
        if (getattr(self, "_femm_worker", None) is not None and not self._run_stale
                and self._run_spec is not None and self.session.signature != self._run_spec.signature):
            self._run_stale = True
            rp.set_status(f"{RUN_STALE}", "warn")
        if self.session.stored[0] is None:
            return
        if self.session.outdated:
            if not self._outdated_shown:
                self._show_outdated()
        elif self._outdated_shown:  # back at the model of the results kept on show: current again
            self._outdated_shown, self._frozen, self._view_key, self._seen_key = False, False, None, None
            self._update_view(("The results shown belong to the current inputs again.", "ok"))
        else:
            self._update_view()

    def _refresh_constants(self) -> None:
        """No results shown: the machine constants known from the inputs (resistances, masses, inertia) in the
        results table."""
        rp = self.results_panel
        if rp.study is not None or self.extension.flux3d:
            return
        if self.main_tabs.currentWidget() is not rp:  # (~0.1 s per edit) built when the Results tab is shown
            self._constants_dirty = True
            return
        self._constants_dirty = False
        try:
            model = build_model(self.type_id, self.params(), self.winding_panel.layout, self.excitation_values(),
                                self.femm_values())
            machine = self.session.derived.machine(self._form_inputs())
        except Exception:  # noqa: BLE001 – incomplete or invalid inputs: the table stays as it is
            return
        rp.show_constants(model, machine)

    def _set_stored(self, study: StudyResult | None, done: dict, status: tuple[str, str] | None = None,
                    maps: str = "compute", result_inputs: dict | None = None) -> None:
        """Results of the current model inputs (every stored part with its fingerprints): the current parts are
        shown (:meth:`_update_view`); ``status``: (text, kind) of the status line (the stale notice follows it)."""
        self._outdated_shown, self._frozen = False, False
        if study is None:
            self.session.clear_results()
            self._done, self._view_key = {}, None
            self._current_view, self._seen_key = None, None
            self._grey_parts, self._grey_derived, self._shown_parts = [], [], ()
            self.results_panel.clear()
            self._update_done_marks()
            self._changed()
            return
        self.sync_session()
        self.session.set_stored(study, done, result_inputs)
        self._view_key, self._seen_key = None, None
        self._update_view(status, maps)
        self._changed()

    def _update_view(self, status: tuple[str, str] | None = None, maps: str = "compute") -> None:
        """Show the stored parts that belong to the current inputs (:func:`core.current_results`: currents and
        settings fingerprints); the others are left out with the stale notice over the results and in the status
        line – they come back when their inputs do. ``status``: the status line (else it changes only with the stale
        parts). ``maps``: how efficiency maps are evaluated (``engine.derived``)."""
        rp = self.results_panel
        study, done = self._stored
        inp = self.sync_session().inputs
        try:
            view, vdone, stale = self.session.status()
        except Exception as e:  # noqa: BLE001 – inputs that cannot be planned (e.g. while a form is incomplete)
            view, vdone, stale = None, {}, []
            status = (f"The results cannot be checked against the inputs: {e}", "error")
        before = (list(rp.stale_parts), rp.stale_text())
        key = (id(study), tuple(p for p in core.PARTS if view is not None
                                and getattr(view, core.RESULT_FIELD[p], None) is not None))
        changed = key != self._seen_key or vdone != self._done
        self._seen_key = key
        self._done = vdone
        self._current_view = view
        # stale parts the panel shows: they stay on show, greyed (Reset Settings / Run Simulation) – nothing is redrawn
        grey = [p for p in stale if p in self._shown_parts] if rp.study is not None else []
        if grey:
            self._frozen, self._view_key, self._grey_parts = True, None, grey
        else:
            self._frozen, self._grey_parts = False, []
            if view is None:
                if rp.study is not None or self._view_key is None:
                    rp.clear()
                self._shown_parts, self._grey_derived = (), []
            elif key != self._view_key:
                av = self.analysis_values()
                rp.sim_mirror = bool(av.get("sim_mirror", True))
                rp.sim_refine = (int(av.get("sim_refine", 4)), int(av.get("sim_refine_th", 4)))  # (simulation model)
                rp.show_study(view, self.type_id, self._keep_shown_derived(self._derived(view, maps)))
                self._shown_parts = key[1]
                self._refresh_lp_info()  # (the torque at Î_max of the results, the warnings)
            self._view_key = key
        self._sync_stale_overlay()
        rp.set_stale([PART_NAMES[p] for p in stale], core.field_range_notice(self.type_id, study, stale,
                                                                              core.field_range_of(inp)))
        notice = rp.stale_text()
        if status is not None:
            text, kind = status
            rp.set_status(f"{text} · {notice}" if notice else text, "warn" if notice and kind == "ok" else kind)
        elif (list(rp.stale_parts), notice) != before:
            if notice:
                rp.set_status(notice, "warn")
            elif view is not None:
                rp.set_status("The results shown belong to the current inputs again.", "ok")
        if changed or status is not None or list(rp.stale_parts) != before[0]:
            self._update_done_marks()

    def _geometry_problem(self) -> str:
        """Why the current geometry cannot be solved ("" if it can): an input error or overlapping regions."""
        if self._timer.isActive():  # an edit of the last moment: draw it first
            self.update_geometry()
        if self._geometry_error:
            return f"The geometry cannot be built: {self._geometry_error}"
        if self.machine is not None and not self.machine.valid:
            return (f"The {self.machine.name} geometry has overlapping regions (status above the cross-section) – FEMM "
                    "cannot mesh it. Change the overlapping dimensions in the Geometry step first.")
        return ""

    @extensible
    def run_femm(self) -> None:
        if self._femm_worker is not None:
            return
        self.session.derived.cycle_requested = True  # Run evaluates the drive-cycle losses (with the maps of this run, also later ones)
        problem = self._geometry_problem()
        if problem:
            self.results_panel.set_status(f"{problem}", "error")
            tabs = self.main_tabs  # the cross-section with the status of the geometry (the first tab shown)
            tabs.setCurrentIndex(next((i for i in range(tabs.count()) if tabs.isTabVisible(i)), 0))
            QMessageBox.warning(self, "Invalid Geometry", problem)
            return
        try:
            session = self.sync_session()
            spec = session.prepare_run(processes=self._instances())
        except Exception as e:  # noqa: BLE001 – inputs that cannot be solved, no analysis ticked
            self.results_panel.set_status(f"{e}", "error")
            self.main_tabs.setCurrentWidget(self.results_panel)
            return
        if spec is None:  # everything selected is solved for the current inputs
            self._refresh_derived(maps="background")  # efficiency maps of changed settings: evaluated in a thread
            busy = self.session.derived.job is not None
            self.results_panel.set_status(
                "All selected analyses are already done for the current inputs – derived results updated"
                + (f"; {MAPS_BUSY}" if busy else "."), "ok")
            self._maps_status = self.results_panel.status.text() if busy else None
            self.main_tabs.setCurrentWidget(self.results_panel)
            if self.analysis_values().get("run_simmodel"):  # the models ticked may have changed: written again
                self.export_simulation_model()  # from the stored maps
            return
        session.close()  # the FEMM window of the previous run
        self._run_spec, plan = spec, spec.plan
        other = self._other_solver_parts()
        n_femm = sum(plan["counts"][p] for p in PARTS if plan.get(p) and p not in other)
        plain = not any(plan.get(p) for p in ("mechanics", "thermal", "demag", "demag_crit", "demag_map", "demag_scmap",
                                              *other))
        self._run_instances = femm_instances(spec.instances, max(1, n_femm))  # (the rings' estimate)
        self._run_timing = (n_femm, self._run_instances) if plain else None
        self._run_counts = dict(plan.get("counts") or {})
        self._femm_worker = StudyWorker(spec)
        self._femm_worker.derived = self.session.derived
        self._run_stale = False
        self._femm_worker.progress.connect(self._on_progress)
        self._femm_worker.part_progress.connect(self._on_part_progress)
        self._femm_worker.done.connect(self._on_femm_done)
        self._femm_worker.failed.connect(self._on_femm_failed)
        self._femm_worker.finished.connect(self._on_femm_finished)
        self.results_panel.set_running(True)
        self.femm_run_btn.setEnabled(False)
        self.run_big_btn.setEnabled(False)
        self._begin_card_run([p for p in PARTS if plan.get(p)])  # the cards of this run: queued, then their share
        self.main_tabs.setCurrentWidget(self.results_panel)
        self._femm_worker.start()

    def _on_femm_done(self, study: StudyResult, session) -> None:
        """The run has ended: show its results. An error while showing them is said in the status line (with the
        traceback in the error log) – not swallowed by Qt, which left the progress of the run standing."""
        try:
            self._show_run_results(study, session)
        except Exception as e:  # noqa: BLE001
            log = log_exception(e)
            self.results_panel.set_status(f"The results of the run could not be shown: {type(e).__name__}: {e}"
                                          + (f" – details in {log}" if log else ""), "error")

    def _show_run_results(self, study: StudyResult, session) -> None:
        """Show the results of a finished run. Inputs changed while it ran: its results are kept on show, greyed, as
        results of the inputs they were computed with (Reset Settings goes back to those) – an edit by mistake does
        not throw a long run away."""
        self._show_current_run_results(study, session)
        if self.session.outdated:
            self._show_outdated(RUN_SHELVED)

    def _show_current_run_results(self, study: StudyResult, session) -> None:
        spec = self._run_spec
        if self._run_timing is not None and self._run_timing[0] >= self._run_timing[1] and study.elapsed:
            n_sol, n_inst = self._run_timing  # the time estimate of the Analyses info follows this computer
            own = spec.plan.get("field_solver") == "own"
            sec = min(30.0, max(0.05, (study.elapsed - 1.0) * n_inst / n_sol))
            self._solution_times[own] = sec
            common._settings().setValue(SEC_PER_SOLUTION_KEY + ("_own" if own else ""), sec)  # (for the next start)
        # the parts current when the run was started stay; stale stored parts are replaced or dropped now
        elapsed, instances = study.elapsed, study.instances
        self.session.apply_run(spec, study, session)
        on, _what = solver_words(spec.plan.get("field_solver") == "own", instances)
        kept_txt = " (earlier results kept)" if spec.kept is not None else ""
        self._view_key = None
        self._outdated_shown, self._frozen = False, False  # (results of earlier inputs kept on show: replaced now)
        self._changed()  # (new results: not saved yet)
        # (currents or settings changed while FEMM was running: those parts are stale – left out with the notice)
        # the efficiency maps of the new loss map (seconds to minutes) in a thread: the run is only done when they are
        # – until then the status says so and Run stays disabled (:meth:`_on_background_maps` finishes the run)
        self._update_view((f"Solved in {elapsed:.1f} s{on} – computing the efficiency maps …", "busy"),
                          maps="background")
        if self.session.derived.job is not None:
            self._run_maps_pending = (elapsed, on, kept_txt)
            self.results_panel.set_running(True)
            self.results_panel.stop_btn.setEnabled(False)  # (FEMM has ended: nothing to stop)
            return
        self._finish_run_status(elapsed, on, kept_txt)

    def _finish_run_status(self, elapsed: float, on: str, kept_txt: str) -> None:
        """The status line of a finished run (its efficiency maps computed): a summary of what is shown."""
        self._run_maps_pending = None
        study = self._results_study()  # what is shown: the status summarises only that
        if study is None:  # (nothing of it belongs to the inputs now)
            self.results_panel.set_status(f"Run finished in {elapsed:.1f} s · {self.results_panel.stale_text()}",
                                          "warn")
            return
        parts = []
        if study.static is not None:
            parts.append(f"T = {study.static.torque_nm:.2f} Nm")
        if study.rotation is not None:
            parts.append(f"mean T = {study.rotation.torque.mean():.2f} Nm")
        if getattr(study, "open_circuit", None) is not None:
            oc_t = study.open_circuit.torque
            parts.append(f"cogging {float(oc_t.max() - oc_t.min()):.2f} Nm pk-pk")
        if study.fluxmap is not None:
            fm = study.fluxmap
            parts.append(f"T_MTPA(Î) = {fm.mtpa_at(fm.i_rated)['torque']:.2f} Nm")
        elif study.angle_sweep is not None:
            parts.append(f"T_MTPA(Î) = {study.angle_sweep.mtpa_at()['torque']:.2f} Nm")
        if study.mechanics is not None and self.results_panel.mech is not None:
            ev = self.results_panel.mech
            # a failed mechanical check (safety factor < 1, an opened joint) is a result, not a failed run: a short
            # hint here, the details in the Mechanics section of the table – the line stays that of a finished run
            hint = " – a check not passed, see Mechanics in the table" if ev.get("alerts") else ""
            parts.append(f"σ_max = {ev['iron_max'] / 1e6:.0f} MPa at {ev['speed_rpm']:.0f} rpm "
                         f"(safety {ev['safety']:.2f}{hint})")
        dm = getattr(self.results_panel, "demag", None)
        if dm is not None and dm.cases:
            parts.append("demagnetisation: " + ", ".join(
                f"{c.label} {'safe' if c.safe else f'{100 * c.demag_share:.1f} % demagnetised'}" for c in dm.cases))
            if dm.critical:
                oc = next((c for c in dm.cases if c.name == "overcurrent"), None)
                if oc is not None:
                    parts.append(f"critical current (−i_d) {oc.crit_current:.4g} {study_unit(study)}")
        eta = self._eta_summary()
        if eta:
            parts.append(eta)
        elif self.session.derived.job is not None:
            parts.append(MAPS_BUSY)
        notice = self.results_panel.stale_text()
        text = f"Done in {elapsed:.1f} s{on}{kept_txt}: " + ", ".join(parts)
        self.results_panel.set_status(f"{text} · {notice}" if notice else text, "warn" if notice else "ok")
        self._maps_status = self.results_panel.status.text() if self.session.derived.job is not None else None
        self._update_done_marks()
        self.results_panel.show_field_tab()  # straight to the field plot of the run
        if "simmodel" in self._run_spec.run_parts and getattr(study, "simmodel", None) is not None:
            self.export_simulation_model()  # tables and build script into the output folder (MATLAB: in the background)

    def _eta_summary(self) -> str:
        """η_max of the efficiency map shown ("" without maps) – the summary of a finished run."""
        maps = self.results_panel.effmaps
        if not maps:
            return ""
        key = "me" if "me" in maps else next(iter(maps))
        v, n, tq = maps[key].peak("eta")
        return f"η_max = {v:.2f} % at {n:.0f} rpm / {tq:.1f} Nm ({maps[key].label})"

    def _on_progress(self, message: str) -> None:
        if getattr(self._femm_worker, "stopped", False):  # stopping: that stays said until the run has ended
            return
        if self._run_stale:  # the hint stays in front of the progress until the run ends
            self.results_panel.set_status(f"{RUN_STALE} – {message}", "warn")
        else:
            self.results_panel.set_status(f"{message}", "busy")

    def stop_run(self) -> None:
        """Stop: said at once; the run ends after the FEMM solution in progress. If FEMM does not answer for a while
        (hangs), ending its processes is offered."""
        worker = self._femm_worker
        if worker is None:
            return
        worker.stop()
        self._run_stale = False  # (the stopping notice replaces the stale hint)
        self.results_panel.set_status("Stopping – the analysis ends after the FEMM solution in progress …", "busy")
        self.results_panel.stop_btn.setEnabled(False)
        QTimer.singleShot(STOP_GRACE_MS, lambda w=worker: self._stop_overdue(w))

    def _stop_overdue(self, worker) -> None:
        """Stop was pressed ``STOP_GRACE_MS`` ago and the run still has not ended: FEMM hangs (or one solution takes
        very long) – offer to end the FEMM processes of this program."""
        if worker is not self._femm_worker or not worker.isRunning():
            return
        pids = own_femm_processes()
        if not pids:
            QTimer.singleShot(STOP_GRACE_MS, lambda w=worker: self._stop_overdue(w))
            return
        if QMessageBox.question(
                self, "FEMM Does Not Answer",
                f"The analysis has not stopped after {STOP_GRACE_MS // 1000} s: FEMM does not answer (it hangs, or "
                f"one solution takes very long).\n\nEnd the {len(pids)} FEMM process(es) of TorqueForge now? The "
                "results of this run are lost; other FEMM windows are not touched.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes) == QMessageBox.StandardButton.Yes:
            end_processes(own_femm_processes())
        elif worker.isRunning():
            QTimer.singleShot(STOP_GRACE_MS, lambda w=worker: self._stop_overdue(w))

    def _on_femm_failed(self, message: str) -> None:
        worker = self._femm_worker
        if worker is not None and getattr(worker, "stopped", False):  # Stop pressed: no failure
            kept = " – the earlier results stay shown" if self.results_panel.study is not None else ""
            self.results_panel.set_status(f"Analysis stopped: no results of this run{kept}.", "warn")
            return
        self._run_failed = True  # (its cards say so)
        self.results_panel.set_status(f"FEMM failed: {message}", "error")

    def _on_femm_finished(self) -> None:
        self._femm_worker = None
        if getattr(self, "_run_maps_pending", None) is not None:  # the efficiency maps of the run are still computed
            return
        self.results_panel.set_running(False)
        self._end_card_run()
        self.update_femm_info()
