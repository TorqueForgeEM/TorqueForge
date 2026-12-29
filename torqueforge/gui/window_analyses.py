"""The Analyses page: cards, plan and progress, and the export of the simulation model."""

from __future__ import annotations

import math
import os
import re
import time
from html import escape as html_escape

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import core
from ..core import PART_NAMES, PARTS
from ..femm import default_values
from ..femm.model import FIELD_WOUND_TYPES, half_wave, sixth_period
from ..femm.runner import femm_instances
from ..femm.settings import (
    ANALYSIS_GROUPS,
    ANALYSIS_PARAMS,
    EFFMAP_RESOLUTION,
    FIELD_RESOLUTION,
    PM_TYPES,
    ac_settings_of,
    analysis_plan,
    effmap_field_fractions,
    field_fractions,
    field_range,
    torque_speed_source,
)
from ..geometry import MACHINE_TYPES, generate_machine
from ..geometry.catalog import skew_offsets
from ..text import title_case
from . import look, theme
from . import window_common as common
from .analysis_cards import (
    DONE,
    FAILED,
    IDLE,
    QUEUED,
    RUNNING,
    AnalysesHeader,
    AnalysisCard,
    CardAccordion,
    RunEstimate,
    RunLog,
    progress_text,
    solutions_text,
)
from .analysis_style import STYLE as ANALYSIS_STYLE
from .cards import AC_SHORT, card_line
from .extension import extensible
from .results_panel import TaskWorker
from .widgets import MultiForm, ParamForm
from .window_common import _SIM_STAGES, CARD_PARTS, DRAW_SECONDS_KEY, _stored_draw_seconds, solver_words


class AnalysesPage:
    """The Analyses page: cards, plan and progress, and the export of the simulation model. A part of ``MainWindow``."""

    @extensible
    def _build_analyses_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(20, 14, 20, 12)
        v.setSpacing(0)
        run = QPushButton("Run Analyses")
        look.set_icon(run, "play", "accent_text")
        run.setObjectName("runBig")
        run.setToolTip("Run the ticked analyses with FEMM (results that exist for the current inputs are kept)")
        run.clicked.connect(self.run_femm)
        self.run_big_btn = run  # placed at the bottom of the left panel (_build_left)
        # the head: what the ticked analyses solve, how many are complete
        self.analyses_header = AnalysesHeader()
        v.addWidget(self.analyses_header)
        self._analysis_cards_first = v.count()  # (the 3D classes put their own cards in front of the others)
        # one card per analysis: its badge in the progress ring, the tick, a summary line, its status and Run button,
        # its settings below (folded away in the compact view) – same colour/symbol as its results
        params = {p.key: p for p in ANALYSIS_PARAMS}
        forms, self._analysis_cards, self._cards = [], [], {}
        self._card_summary: dict[str, tuple[str, str]] = {}  # card -> (summary line, its tooltip)
        # one card open at a time (a click), cards opened with their arrow stay open; every card starts folded
        self.card_accordion = CardAccordion(self)
        for key, run_key, children in ANALYSIS_GROUPS:
            _symbol, _color, title = ANALYSIS_STYLE[key]
            if run_key is not None:  # (what the analysis does: in the open card instead of behind a "?")
                head = ParamForm([params[run_key]], show_help=lambda _p: False)
                head.layout().setContentsMargins(0, 0, 0, 0)
                forms.append(head)
            else:
                head = QLabel(f"<b>{title}</b>")
            card = AnalysisCard(key, head, runnable=run_key is not None)
            if run_key is not None:
                card.set_about(params[run_key].help or "")
            self.card_accordion.add(card)
            card.run_requested.connect(self.run_card)
            card.results_requested.connect(self.show_results_of)
            card.log_requested.connect(self.show_run_log)
            sub = box = None
            if children:
                sub = ParamForm([params[k] for k in children])
                box = QWidget()
                bl = QVBoxLayout(box)
                bl.setContentsMargins(0, 0, 0, 0)
                bl.addWidget(sub)
                card.add_body(box)
                forms.append(sub)
            if key == "rotation":  # the losses come with a full-period rotation (no study of their own)
                note = QLabel("ⓘ Losses (copper, iron, magnets, sleeve, wedges) are only calculated for a full "
                              "rotation – choose the full electrical period (360°). The thermal operating point "
                              "(Thermal card) needs them: with it ticked the rotation runs over the full period.")
                note.setWordWrap(True)
                note.setObjectName("hint")
                card.add_body(note)
                self.rotation_loss_note = note
            if key == "load_profile":  # the profile itself: Operating Point tab
                note = QLabel()
                note.setWordWrap(True)
                note.setObjectName("hint")
                card.add_body(note)
                self.cycle_losses_note = note
            if key == "simmodel" and box is not None:  # the output folder (written after the run)
                row = QHBoxLayout()
                row.addWidget(QLabel("Output folder"))
                self.sim_folder_edit = QLineEdit()  # (empty: the folder of the project file)
                self.sim_folder_edit.setToolTip("Folder of the tables, the mask image and the build script (and the "
                                                ".slx built by MATLAB). Empty: the folder the project is saved in.")
                self._update_sim_folder_hint()
                row.addWidget(self.sim_folder_edit, 1)
                browse = QPushButton("Browse…")
                browse.clicked.connect(self._choose_sim_folder)
                row.addWidget(browse)
                bl.addLayout(row)
            self._analysis_cards.append((card, run_key, sub, box))
            self._cards[key] = card
            v.addWidget(card)
        self.analysis_form = MultiForm(forms, self)
        self.analysis_form.set_values(default_values(ANALYSIS_PARAMS))
        self.analysis_form.changed.connect(self.on_analysis_changed)
        for card, run_key, _sub, _box in self._analysis_cards:  # the done mark: the status of the card
            if run_key is not None:
                self.analysis_form.done_hooks[run_key] = lambda done, tip, c=card: self._set_card_done(c, done, tip)
        self._effmap_forced = None  # the drive-cycle losses tick the efficiency map: the user's tick meanwhile
        self._card_done: dict[str, bool] = {}  # card -> results exist for the current inputs
        self._card_failed: set[str] = set()  # cards of the last run, where it failed (until the next run)
        self._run_failed = False
        self._card_run: dict[str, tuple] = {}  # cards of the run going on -> their parts
        self._part_progress: dict[str, tuple[int, int]] = {}  # part -> (solutions done, known) of that run
        self._card_timer = QTimer(self)  # the progress of a run: the cards updated at most ten times a second
        self._card_timer.setSingleShot(True)
        self._card_timer.setInterval(100)
        self._card_timer.timeout.connect(self._refresh_card_states)
        # between the solver's reports the rings go on by the estimated time (drawing, solutions): 20 times a second
        self._estimate: RunEstimate | None = None
        self._run_instances, self._run_counts = 1, {}
        self._creep_timer = QTimer(self)
        self._creep_timer.setInterval(50)
        self._creep_timer.timeout.connect(self._refresh_running_cards)
        # the plan of the ticked analyses in words: shown by the 3D classes; the radial-flux machines show it per card
        # and in the head (this text: the tooltip of the head)
        self.analysis_info = QLabel()
        self.analysis_info.setWordWrap(True)
        self.analysis_info.setObjectName("infoBox")
        self.analysis_info.setVisible(False)
        v.addWidget(self.analysis_info)
        # the log of the runs: every message of the status line of the results, coloured by its kind
        self.run_log = RunLog()
        v.addWidget(self.run_log)
        v.addStretch(1)
        return w

    # ------------------------------------------------------------------ the cards of the Analyses tab
    def _log_status(self, text: str, kind: str) -> None:
        """A message of the status line of the results: into the log under the analyses (the radial-flux results; the
        3D classes log their own)."""
        if hasattr(self, "run_log") and not self.extension.flux3d:
            self.run_log.add(text, kind)

    @property
    def own_solver(self) -> bool:
        """TorqueForge's own field solver is chosen (else FEMM)."""
        return self.femm_form.values().get("field_solver") == "own"

    @property
    def _sec_per_solution(self) -> float:
        """Time of one solution with the chosen solver, learnt from the runs."""
        return self._solution_times[self.own_solver]

    def show_run_log(self) -> None:
        """The log under the analyses, open and in view."""
        self.run_log.set_collapsed(False)
        area = self.tabs.currentWidget()
        if hasattr(area, "ensureWidgetVisible"):
            QTimer.singleShot(0, lambda: area.ensureWidgetVisible(self.run_log))

    def _set_all_collapsed(self, collapsed: bool) -> None:
        """Every card folded to its summary line (or every card open and kept open)."""
        self.card_accordion.set_all(collapsed)

    def _set_card_done(self, card, done: bool, tooltip: str) -> None:
        """The done mark of a card's tick: its status "Complete" (results for the current inputs exist)."""
        self._card_done[card.key] = done
        card.pill.setToolTip(tooltip)
        card.ring.setToolTip(tooltip)
        if card.key not in self._card_run:  # (while a run goes on, its cards show its progress)
            card.set_state(self._rest_state(card.key))
        self._show_analyses_head()

    def _rest_state(self, key: str) -> str:
        """The state of a card that is not part of a run."""
        return DONE if self._card_done.get(key) else FAILED if key in self._card_failed else IDLE

    def _card_parts(self, key: str, vals: dict | None = None) -> tuple[str, ...]:
        """The solver parts (``core.PARTS``) behind an analysis card."""
        if key == "torque_speed":
            vals = vals if vals is not None else self.analysis_values() | {"type_id": self.type_id}
            return (torque_speed_source(vals),)
        return CARD_PARTS.get(key, (key,))

    def run_card(self, key: str) -> None:
        """The Run of one card: only this analysis is planned and solved (the ticks of the others stay as they are);
        when its results exist already, its results are shown."""
        if self._run_going():
            return
        run_key = next((rk for card, rk, _s, _b in self._analysis_cards if card.key == key), None)
        if run_key is None:
            return
        if self._card_done.get(key):
            self.show_results_of(key)
            return
        # run with its own button: ticked first, so its results are shown afterwards (the derived ones – e.g. the
        # torque–speed curve of its current angle sweep – follow the ticks); the other ticks stay as they are
        if not self.analysis_form.values().get(run_key):
            self.analysis_form.set_values({run_key: True})
            self.on_analysis_changed(run_key)
        ticks = {rk: rk == run_key for _c, rk, _s, _b in self._analysis_cards if rk is not None}
        if run_key == "run_cycle_losses":  # the drive-cycle losses come from the efficiency map
            ticks["run_effmap"] = True
        self._start_single(ticks)

    @extensible
    def _start_single(self, ticks: dict) -> None:
        """Plan and start the run with ``ticks`` in place of the ticked boxes. Radial flux: the run is planned when it
        starts, so the boxes count as they are again right after the start."""
        form = self.analysis_form
        form.override = ticks
        try:
            self.run_femm()
        finally:
            form.override = None

    @extensible
    def _run_going(self) -> bool:
        return getattr(self, "_femm_worker", None) is not None

    @extensible
    def show_results_of(self, key: str) -> None:
        """The results of the analysis ``key`` (Results view, its tab)."""
        self.main_tabs.setCurrentWidget(self.results_panel)
        self.results_panel.show_analysis(key)

    def _begin_card_run(self, parts, known: bool = True) -> None:
        """A run of the solver ``parts`` starts: its cards queued, then running with the share of their solutions
        (``known`` False: the solver reports no shares – a turning ring)."""
        vals = self.analysis_values() | {"type_id": self.type_id}
        parts = set(parts)
        self._card_failed, self._run_failed = set(), False
        self._part_progress = {}
        self._card_run = {}
        self._card_known = known
        self._estimate = (RunEstimate(self._run_instances, self._sec_per_solution, _stored_draw_seconds(),
                                      time.perf_counter()) if known else None)
        for card, run_key, _s, _b in self._analysis_cards:
            own = self._card_parts(card.key, vals)
            if run_key is not None and vals.get(run_key) and parts.intersection(own):  # (ticked: shared parts – the
                self._card_run[card.key] = own  # drive-cycle losses of the efficiency map – only when ticked)
        for key, card in self._cards.items():
            card.set_busy(True, key in self._card_run)
        self._refresh_card_states()
        if self._estimate is not None and self._card_run:
            self._creep_timer.start()

    def _on_part_progress(self, part: str, done: int, total: int) -> None:
        self._part_progress[part] = (done, total)
        if self._estimate is not None:
            self._estimate.report(part, done, total, time.perf_counter())
        if not self._card_timer.isActive():
            self._card_timer.start()

    def _end_card_run(self) -> None:
        drawn = self._estimate.drawn_seconds() if self._estimate is not None else None
        if drawn is not None:  # the drawing time of this computer and model size: the next run's estimate
            common._settings().setValue(DRAW_SECONDS_KEY, min(60.0, max(0.1, drawn)))
        if self._run_failed:
            self._card_failed = {k for k in self._card_run if not self._card_done.get(k)}
        self._run_failed = False
        self._card_run, self._part_progress, self._estimate = {}, {}, None
        self._card_timer.stop()
        self._creep_timer.stop()
        for card in self._cards.values():
            card.set_busy(False)
        self._refresh_card_states()

    def _refresh_card_states(self) -> None:
        """Status, ring and summary of every card: the progress of the run going on, else complete or not."""
        for key, card in self._cards.items():
            own = self._card_run.get(key)
            if own is None:
                card.set_state(self._rest_state(key))
                card.set_summary(*self._card_summary.get(key, ("", "")))
                continue
            if not getattr(self, "_card_known", True):
                card.set_state(RUNNING, None)
                card.set_summary("Solving …")
                continue
            self._show_running_card(key, card, own)
        self._show_analyses_head()

    def _show_running_card(self, key: str, card, own) -> None:
        """Ring and summary of a card in the run going on: the share solved, between the reports the estimate."""
        done = sum(self._part_progress.get(p, (0, 0))[0] for p in own)
        total = sum(self._part_progress.get(p, (0, 0))[1] for p in own)
        est = self._estimate
        if total and done >= total and key != "demag":  # (the demagnetisation adds its steps as it goes)
            card.set_state(DONE)
            card.set_summary(f"Solved · {total} points (results when the run has ended)")
            return
        share = None
        if est is not None:
            expected = sum(int(self._run_counts.get(p, 0) or 0) for p in own)
            share = est.share(key, own, time.perf_counter(), expected)
        if total == 0:
            if share is None or est.t_count is not None and share <= 0.0:
                card.set_state(QUEUED)  # (waiting behind the analyses before it)
                card.set_summary("Waiting for the solver …")
            else:
                card.set_state(RUNNING, share)
                card.set_summary("Drawing the model …" if est.t_count is None else "Waiting for the solver …")
            return
        card.set_state(RUNNING, max(share or 0.0, done / total))
        card.set_summary(progress_text(done, total))

    def _refresh_running_cards(self) -> None:
        """Only the cards of the run (the estimated share between the reports)."""
        if self._estimate is None:
            self._creep_timer.stop()
            return
        for key, own in self._card_run.items():
            card = self._cards.get(key)
            if card is not None:  # (a hidden ring only stores its share: no painting)
                self._show_running_card(key, card, own)

    def _project_dir(self) -> str:
        return os.path.dirname(os.path.abspath(self._project_path)) if self._project_path else ""

    def _sim_folder(self) -> str:
        """Output folder of the simulation model: the one entered, else the folder of the project file ("" while the
        project is not saved)."""
        return self.sim_folder_edit.text().strip() or self._project_dir()

    def _update_sim_folder_hint(self) -> None:
        if getattr(self, "sim_folder_edit", None) is None:
            return
        where = self._project_dir()
        self.sim_folder_edit.setPlaceholderText(f"the project's folder: {where}" if where else
                                                "the project's folder (chosen when written while unsaved)")

    def _choose_sim_folder(self) -> str:
        """Folder of the simulation model (Analyses › Simulation model): chosen in a dialog."""
        folder = QFileDialog.getExistingDirectory(self, "Simulation Model – Output Folder",
                                                  self._sim_folder() or str(common._settings().value("sim_model_dir", "")))
        if folder:
            self.sim_folder_edit.setText(folder)
            common._settings().setValue("sim_model_dir", folder)
        return folder

    def _sim_status(self, text: str, kind: str) -> None:
        self.results_panel.set_status(text, kind)

    def export_simulation_model(self) -> None:
        """The simulation model's tables, mask image and build script into the output folder (after a run with the
        analysis ticked), then – if ticked and MATLAB is found – the .slx built in the background."""
        from .. import simmodel
        from ..femm.settings import sim_models

        study = self._results_study()
        maps = getattr(study, "simmodel", None) if study is not None else None
        if maps is None:
            return
        vals = self.analysis_values()
        models = sim_models(vals)
        if not models:
            self._sim_status("Simulation model: no model ticked – nothing written.", "warn")
            return
        folder = self._sim_folder() or self._choose_sim_folder()
        if not folder:
            self._sim_status("Simulation model: no output folder chosen – the tables were not written (Analyses › "
                             "Simulation model › Output folder, then Run Analyses again).", "warn")
            return
        if self.sim_export_running():
            QMessageBox.information(self, "Simulation Model", "The simulation model is still being written – wait "
                                    "until it is done (the progress under the status line).")
            return
        base = os.path.splitext(os.path.basename(self._project_path))[0] if self._project_path else self.type_id
        cu = self._copper()
        try:  # the mask image: the full cross-section, whatever the drawing shows
            full = generate_machine(self.type_id, self.params(), full_machine=True, winding=self.winding_panel.layout)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Simulation Model", f"The simulation model could not be written:\n{e}")
            return
        kwargs = {"mirror": bool(vals.get("sim_mirror", True)),
                  "r_phase": math.nan if cu["error"] else float(cu["R_s"]), "r_field": float(cu.get("R_f", math.nan)),
                  "n_psi": int(vals.get("sim_npsi", 40)), "rotated": bool(vals.get("sim_inv_pca", False)),
                  "refine": int(vals.get("sim_refine", 4)), "refine_th": int(vals.get("sim_refine_th", 4))}
        # refining, inverting the flux maps (EESM: up to minutes) and writing in the background: the window stays usable
        worker = TaskWorker(lambda progress: simmodel.write_simulation_model(folder, f"TF_{base}", full, maps, models,
                                                                            progress=progress, **kwargs))
        worker.progress.connect(self._on_sim_export_progress)
        worker.done.connect(lambda out: self._on_sim_export_done(out, folder, vals, maps, models))
        worker.failed.connect(self._on_sim_export_failed)
        self._sim_worker = worker
        self._on_sim_export_progress("start", None)
        worker.start()

    def sim_export_running(self) -> bool:
        worker = getattr(self, "_sim_worker", None)
        return worker is not None and worker.isRunning()

    def wait_sim_export(self, timeout_ms: int = 600_000) -> bool:
        """Wait for the simulation model's export (tests): True when it has ended and its result is shown."""
        worker = getattr(self, "_sim_worker", None)
        if worker is None:
            return True
        if not worker.wait(timeout_ms):
            return False
        QApplication.processEvents()  # (the done / failed signal of the thread)
        return True

    def _on_sim_export_progress(self, stage: str, share) -> None:
        self.results_panel.set_busy(_SIM_STAGES.get(stage, "Simulation model …"), share)

    def _on_sim_export_failed(self, message: str) -> None:
        self.results_panel.set_busy(None)
        if not message:  # (stopped: the window closes)
            return
        self._sim_status(f"Simulation model not written: {message}", "error")
        QMessageBox.warning(self, "Simulation Model", f"The simulation model could not be written:\n{message}")

    def _on_sim_export_done(self, out: dict, folder: str, vals: dict, maps, models) -> None:
        from .. import simmodel

        self.results_panel.set_busy(None)
        common._settings().setValue("sim_model_dir", folder)
        self.results_panel.sim_mirror = bool(vals.get("sim_mirror", True))
        self.results_panel.sim_refine = (int(vals.get("sim_refine", 4)), int(vals.get("sim_refine_th", 4)))
        self.results_panel.set_sim_tables(out["tables"], maps)  # Results › Simulation Model: with the inverse maps
        what = f"{len(models)} model{'s' if len(models) > 1 else ''}"
        notes = " ".join(out["notes"])
        script = os.path.basename(out["paths"]["script"])
        exe = simmodel.find_matlab(str(common._settings().value("matlab_exe", ""))) if vals.get("sim_matlab", True) else ""
        if not exe:
            why = "MATLAB was not found" if vals.get("sim_matlab", True) else "building with MATLAB is off"
            self._sim_status(f"Simulation model ({what}) written to {folder} – {why}: run {script} in MATLAB to "
                             f"create {out['name']}.slx. {notes}".strip(), "warn" if notes else "ok")
            return
        self._build_simulink_model(exe, out["paths"]["script"], out["name"], folder, what)

    def _build_simulink_model(self, exe: str, script: str, name: str, folder: str, lut: str) -> None:
        """Run the build script with ``matlab -batch`` in the background (no window); status when it is done."""
        from PySide6.QtCore import QProcess, QProcessEnvironment

        from .. import simmodel

        old = getattr(self, "_matlab_proc", None)
        if old is not None and old.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self, "Simulation Model", "MATLAB is still building the last simulation "
                                    f"model. The files are written; run {os.path.basename(script)} in MATLAB "
                                    "or try again when it is done.")
            return
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.setWorkingDirectory(folder)
        env = QProcessEnvironment()
        for key, value in simmodel.matlab_env().items():
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        self._matlab_proc = proc
        release = re.search(r"R20\d\d[ab]", exe)
        tag = f"MATLAB {release.group(0)}" if release else "MATLAB"

        def done(code: int, status) -> None:
            log = bytes(proc.readAll()).decode(errors="replace").strip()
            slx = os.path.join(folder, f"{name}.slx")
            if status == QProcess.ExitStatus.NormalExit and code == 0 and os.path.isfile(slx):
                self._sim_status(f"Simulink model {name}.slx ({lut}) created by {tag} in {folder}", "ok")
            else:
                self._sim_status(f"{tag} could not build {name}.slx – the files are in {folder}", "error")
                tail = "\n".join(log.splitlines()[-15:]) or f"exit code {code}"
                QMessageBox.warning(self, "Simulation Model",
                                    f"{tag} could not build the Simulink model:\n\n{tail}")
            proc.deleteLater()
            self._matlab_proc = None

        def failed(err) -> None:
            if err == QProcess.ProcessError.FailedToStart:
                self._sim_status(f"{tag} could not be started ({exe}) – run {os.path.basename(script)} in MATLAB",
                                 "error")
                self._matlab_proc = None

        proc.finished.connect(done)
        proc.errorOccurred.connect(failed)
        proc.start(exe, simmodel.matlab_run_args(script))
        self._sim_status(f"Simulation model files written to {folder} – {tag} is building {name}.slx in the "
                         "background …", "info")

    def analysis_values(self) -> dict:
        """Analyses tab plus the speed of the operating point (Operating Point tab) and whether the field is
        half-wave symmetric (full-period sweeps then solve half the positions)."""
        skew = max(1, len(skew_offsets(self.stator_form.values()))) if hasattr(self, "stator_forms") else 1
        return (self.analysis_form.values() | self.ac_form.values() | self.speed_form.values() | self._symmetries()
                | {"type_id": self.type_id, "skew_slices": skew} | self._field_limits())

    def _field_limits(self) -> dict:
        """I_f,min and I_f,max (Drive Limits): the field current range of the maps."""
        return self._limits("field") if hasattr(self, "limits_form") else {}

    def _field_lo(self) -> float:
        """I_f,min / I_f,max of the field current range of the maps (0: the default 0 … I_f,max)."""
        return field_range({"type_id": self.type_id} | self._field_limits())[0]

    def _half_wave(self) -> bool:
        layout = self.winding_panel.layout if hasattr(self, "winding_panel") else None
        return layout is not None and half_wave(layout, MACHINE_TYPES[self.type_id].antiperiodic)

    def _symmetries(self) -> dict:
        """Half-wave and 1/6-period symmetry of the field (``model.half_wave`` / ``model.sixth_period``)."""
        layout = self.winding_panel.layout if hasattr(self, "winding_panel") else None
        sixth = layout is not None and sixth_period(layout, MACHINE_TYPES[self.type_id].antiperiodic)
        out = {"half_wave": self._half_wave(), "sixth_period": sixth}
        if hasattr(self, "excitation_form"):  # the current waveform of the operating point (its rotation)
            w = self.current_waveform()
            ok = w.kind == "sine" or not w.problems()
            out |= {"op_wave_half": not ok or w.half_wave_symmetric, "op_wave_sixth": not ok or w.sixth_symmetric}
        if hasattr(self, "stator_forms"):  # the rotor positions follow the slot harmonics (as core.analysis_values)
            st = self.stator_form.values()
            out |= {"slots": int(st["N_slot"]), "pole_pairs": int(st["Zp"])}
        return out

    def _sync_preset_labels(self) -> None:
        """The presets of the loss maps and the flux maps name the field current levels of a field-wound machine –
        they multiply the solutions."""
        field = self.type_id in FIELD_WOUND_TYPES
        lo = self._field_lo()  # the field levels keep their step over I_f,min … I_f,max
        count = lambda n: len(field_fractions(n, lo) if n > 1 else [1])
        params = {p.key: p for p in ANALYSIS_PARAMS}
        em_count = lambda n, k: len(effmap_field_fractions(n, lo, k) if n > 1 else [1])  # with the light-load levels
        levels = {"em_resolution": {k: em_count(v[2], k) for k, v in EFFMAP_RESOLUTION.items()},
                  "map_resolution": {k: count(v) for k, v in FIELD_RESOLUTION.items()}}
        for f in getattr(self.analysis_form, "forms", [self.analysis_form]):
            for key, n_f in levels.items():
                combo = f._widgets.get(key)
                if not isinstance(combo, QComboBox):
                    continue
                for i, (value, label) in enumerate(params[key].choices):
                    if field and value in n_f:
                        label = (re.sub(r"(\d+ points)", rf"\1 × {n_f[value]} field levels", label, count=1)
                                 if " points" in label else f"{label} × {n_f[value]} field levels")
                    if i < combo.count() and combo.itemText(i) != title_case(label):
                        combo.setItemText(i, title_case(label))

    def _describe_plan(self, plan: dict) -> dict[str, str]:
        """What every part of ``plan`` solves, in words (part -> phrase; only the parts the plan holds)."""
        sym = ", first half solved – the second follows by half-wave symmetry" if plan["half_period"] else ""
        # positions named per electrical period as well (the inputs count them per 60° el.)
        period = lambda span_el, per_60: (f"full period, {6 * per_60} positions = {per_60} per 60° el.{sym}"
                                          if span_el > 359 else f"1/6 period, {per_60} positions")
        grid = (f"polar {len(plan['current_fractions'])} × {len(plan['map_gammas'])}" if plan["map_grid"] == "polar"
                else f"i_d × i_q {len(plan['id_fractions'])} × {len(plan['iq_fractions'])}")
        if plan["field_fractions"] is not None:
            grid += f" × {len(plan['field_fractions'])} field levels"
        from ..femm.adaptive import probe_count

        if plan.get("fluxmap_adaptive"):  # the levels placed by probes first
            grid += f", adaptive levels after {probe_count(plan, 'fluxmap')} probe solutions"
        ds = plan["demag_settings"]
        cases = ["no load"] + [c for c, on in (("overcurrent", ds["overcurrent"]), ("short circuit", ds["short_circuit"]),
                                               ("custom operating point", ds.get("own"))) if on]
        out = {}
        if plan["static"]:
            out["static"] = "single position"
        if plan["rotation"]:
            out["rotation"] = f"rotation ({period(plan['span_el'], plan['steps_per_60'])})"
            if plan.get("span_thermal"):
                out["rotation"] += " – the full period for the losses of the thermal operating point"
        if plan["open_circuit"]:
            out["open_circuit"] = (f"open circuit ({period(plan['oc_span_el'], plan['oc_steps_per_60'])}, "
                                   "no stator current)")
        if plan["fluxmap"]:
            out["fluxmap"] = (f"flux maps ({grid} grid" + (f", each point averaged over {plan['map_positions']} "
                                                           "rotor positions" if plan["map_span_el"] else "") + ")")
        if plan["angle_sweep"]:
            out["angle_sweep"] = (
                f"current angle sweep at Î_max ({len(plan['gammas'])} angles γ = {plan['gammas'][0]:g} … "
                f"{plan['gammas'][-1]:g}° + no load"
                + (f"; × {len(plan['ts_field_fractions'])} field levels i_f = "
                   f"{'−I_f,max' if min(plan['ts_field_fractions']) < 0 else '0'} … "
                   "I_f,max" if plan.get("ts_field_fractions") is not None else "")
                + ")")
        if plan["effmap"]:
            n_f = len(plan["em_field_fractions"]) if plan["em_field_fractions"] is not None else 1
            points = (f"{plan['em_points'] // n_f} current points × {n_f} field levels" if n_f > 1
                      else f"{plan['em_points']} current points")
            adaptive = (f"; adaptive levels after {probe_count(plan, 'effmap')} probe solutions"
                        if plan.get("effmap_adaptive") else "")
            out["effmap"] = (f"flux maps for the MTPA map ({points} × {plan['em_positions']} rotor positions over "
                             f"{plan.get('em_flux_span', 360.0):g}° el., no losses{adaptive})"
                             if plan.get("em_flux_only") else
                             f"loss maps for the efficiency map ({points} × {plan['em_positions']} positions per "
                             f"period{sym if plan['em_positions'] % 2 == 0 else ''}{adaptive})")
        q_p = self._symmetries()
        per_period = (f" ≙ {ds['positions'] * q_p['slots'] / q_p['pole_pairs']:g} per period"
                      if q_p.get("slots") and q_p.get("pole_pairs") else "")
        hesm_ends = (f"; at the more demagnetising end of i_f = "
                     f"{'−I_f,max' if min(ds['field_ends']) < 0 else '0'} … I_f,max, both ends solved first"
                     if ds.get("field_ends") else "")
        if plan["demag"]:
            out["demag"] = (f"demagnetisation check ({', '.join(cases)} at {ds['positions']} rotor positions over one "
                            f"slot pitch{per_period}{hesm_ends})")
        if plan.get("demag_crit"):
            out["demag_crit"] = ("critical current (estimated ≈ 9 re-solved solutions × the positions per case; on the "
                                 "solutions of the check)")
        if plan["demag_map"]:
            out["demag_map"] = (f"demagnetisation map ({len(plan['demag_map_fractions'])} × "
                                f"{len(plan['demag_map_gammas'])} currents × {ds['positions']} positions)")
        if plan["demag_scmap"]:
            out["demag_scmap"] = (f"short-circuit map (≤ {plan['demag_scmap_ns']} × {plan['demag_scmap_nt']} operating "
                                  f"points × {ds['positions']} positions)")
        if plan["mechanics"]:
            out["mechanics"] = "rotor mesh for the centrifugal stresses"
        if plan.get("thermal"):
            out["thermal"] = "thermal cross-section (FEMM heat-flow mesh, reduced)"
        if plan.get("effmap_temps"):
            temps = sorted(plan.get("effmap_temps_hc") or {})
            at = (" at " + " and ".join(f"{t:g} °C" for t in temps) if temps
                  else f" at T_mag ± {plan['effmap_temps_dt']:g} K")
            out["effmap_temps"] = f"loss maps twice more{at} (thermal coupling both ways)"
        for part, desc in self._other_solver_parts().items():
            if plan.get(part) and part.startswith("ac_"):
                out[part] = desc
        if plan.get("simmodel"):
            n_lev = len(plan["sim_field_fractions"]) if plan.get("sim_field_fractions") is not None else 1
            rot = (f" × {plan['sim_positions']} positions of {plan['sim_span_el']:g}° el."
                   + (" (half-wave: half solved)" if plan["sim_span_el"] > 359 and plan.get("half_period") else "")
                   if plan["sim_span_el"] else " at θ_el = 0")
            out["simmodel"] = (f"simulation model maps ({len(plan['sim_id_fractions'])} × "
                               f"{len(plan['sim_iq_fractions'])} i_d × i_q" + (f" × {n_lev} field levels" if n_lev > 1
                                                                                else "")
                               + rot + (", i_q < 0 mirrored" if plan.get("sim_mirror") else "") + ")")
        return out

    @extensible
    def on_analysis_changed(self, key: str = "") -> None:
        vals = self.analysis_form.values() | self.ac_form.values()  # (the AC winding losses: Windings tab)
        vals["type_id"] = self.type_id  # EESM: field current as third flux-map coordinate
        vals |= self._field_limits()  # the field current range of the maps
        self._sync_preset_labels()
        self.analysis_form.update_visibility(vals)
        self._check_results_current()  # a changed setting: the stored part it belongs to is stale (left out)
        self._update_friction_view()  # (the maximum speed)
        params = {p.key: p for p in ANALYSIS_PARAMS}
        for card, run_key, sub, box in self._analysis_cards:
            if run_key is not None and params[run_key].visible is not None:  # e.g. the magnets: PM machines only
                card.setVisible(bool(params[run_key].visible(vals)))
            if sub is None:
                continue
            own = vals | ({run_key: True} if run_key is not None else {})  # (its settings also while unticked)
            sub.update_visibility(own)
            shown = self.analysis_form.any_visible(sub, own)
            box.setVisible(shown)
            if run_key is None:  # settings-only card (operating limits): shown when one of them applies
                card.setVisible(shown)
            card.sync_body()
        base = vals | self.speed_form.values() | self._symmetries()
        if hasattr(self, "results_panel"):
            plan, pending = self.session.plan_status()
        else:  # (the window is being built)
            plan = analysis_plan(base)
            pending = [p for p in PARTS if plan[p]]
        done = [PART_NAMES[p] for p in PARTS if plan[p] and p not in pending]
        for p in PARTS:  # describe only what is still to be solved
            plan[p] = p in pending
        other = {p: d for p, d in self._other_solver_parts().items() if plan.get(p)}  # parts of another solver (extensions)
        plan["solutions"] = sum(plan["counts"][p] for p in pending if p not in other)
        desc = self._describe_plan(plan)
        parts = [desc[p] for p in ("static", "rotation", "open_circuit", "fluxmap", "angle_sweep", "effmap",
                                   "effmap_temps", "demag",
                                   "demag_crit", "demag_map", "demag_scmap", "mechanics", "simmodel")
                 if p in desc and p not in other]
        losses = "losses (copper, iron" + (", magnets)" if self.type_id in PM_TYPES else ")")
        extra = [name for flag, name in ((plan["losses"], losses), (plan["torque_speed"], "torque–speed"),
                                         (plan["effmap"], "efficiency map"), (plan["mechanics"], "centrifugal stresses"))
                 if flag]
        n_inst = femm_instances(self._instances(), max(1, plan["solutions"] - int(plan["mechanics"])))
        eta = 1.0 + self._sec_per_solution * plan["solutions"] / n_inst  # time per solution: learnt from the last run
        on, solutions = solver_words(self.own_solver, n_inst)
        done_txt = f"<br>Already done, not solved again: {', '.join(done)}" if done else ""
        femm_txt = (f"<b>{plan['solutions']} {solutions}</b>{on} (≈ {eta:.0f} s for the sector model): "
                    + ", ".join(parts)) if parts else ""
        other_txt = "; ".join(other.values())
        notes = list(plan.get("resolution_notes") or ())
        if femm_txt or other_txt:
            res_txt = "".join(f"<br>{html_escape(n)}" for n in notes)
            text = ("; ".join(filter(None, (femm_txt, other_txt)))
                    + (f"; derived: {', '.join(extra)}" if extra else "") + res_txt + done_txt)
        elif done:
            text = "<b>Everything selected is already done</b> for the current inputs." + done_txt
        else:
            text = f"<span style='color:{theme.current().status["error"][1]}'>Select at least one analysis.</span>"
        self.analysis_info.setText(text)
        self._update_card_summaries(base, notes)
        self._update_analyses_head(plan, n_inst, eta, other_txt, bool(done), text)
        self._update_done_marks()
        self._sync_effmap_forced()
        self._sync_cycle_losses_note()
        self._schedule_lp_view()  # the Load Profile view: with the drive-cycle losses
        if key in ("n_max", "u_dc") and hasattr(self, "lp_info"):  # the warnings of the load profile
            self._update_load_profile_info()
        if key in ("speed_rpm", "u_dc", "n_max", "run_rotation", "rotation_span", "run_torque_speed", "torque_speed_method", "run_fluxmap",
                   "run_effmap", "em_mtpa", "em_weighted", "em_k_rotor", "em_me", "em_cf", "ts_strategy",
                   "mech_overspeed", "run_cycle_losses", "cl_strategy"):
            self._refresh_derived()

    def _update_card_summaries(self, base: dict, notes: list[str]) -> None:
        """The summary line of every ticked card: what it solves with its settings and how many solutions – the short
        form of the plan (the full text: the tooltip). An unticked card shows its title only (a tidy list at the
        start); its progress while a run of it goes on is shown all the same."""
        runs = {rk for _c, rk, _s, _b in self._analysis_cards if rk is not None}
        off = {rk: False for rk in runs}
        summaries = {}
        for card, run_key, _s, _b in self._analysis_cards:
            if run_key is None or card.isHidden():
                continue
            key = card.key
            if not base.get(run_key):
                summaries[key] = ("", "")
                continue
            tick = off | {run_key: True}
            if key == "load_profile":
                tick["run_effmap"] = True
            elif key == "torque_speed":  # its basis follows the flux-map tick
                tick["run_fluxmap"] = bool(base.get("run_fluxmap"))
            try:
                pk = analysis_plan(base | tick)
            except Exception:  # noqa: BLE001 – inputs that cannot be planned (a form being filled in)
                summaries[key] = ("", "")
                continue
            own = self._card_parts(key, base | tick)
            desc = self._describe_plan(pk)
            long = "; ".join(desc[p] for p in own if p in desc)
            n = sum(int(pk["counts"].get(p, 0)) for p in own if p in desc)
            if key == "load_profile" or (key == "torque_speed" and own == ("fluxmap",)):
                n = 0  # (evaluated from another analysis: no solutions of its own)
            text = card_line(key, pk, own)
            card_notes = [nt for nt in notes if nt.removeprefix("Warning: ").lower().startswith(
                {"rotation": "rotation", "effmap": "efficiency map"}.get(key, "\0"))]
            line = (f"{text} = {solutions_text(n)}" if text else solutions_text(n)) if n else text
            tip = "\n".join(filter(None, (long[:1].upper() + long[1:], *card_notes)))
            summaries[key] = (line + (" · warning" if any(nt.startswith("Warning: ") for nt in card_notes) else ""), tip)
        self._card_summary = summaries
        if not self._card_run:
            for key, card in self._cards.items():
                if key in summaries:
                    card.set_summary(*summaries[key])

    def _update_analyses_head(self, plan: dict, n_inst: int, eta: float, other: str, any_done: bool,
                              full: str) -> None:
        """The line under the title: the ticked analyses' solutions and time, and how many analyses are complete."""
        n = plan["solutions"]
        if n:
            on, solutions = solver_words(self.own_solver, n_inst)
            todo = f"{n} {solutions} for the ticked (≈ {eta:.0f} s{on})"
        elif other:
            todo = "Ticked: solved by the 3D field model"
        elif any_done:
            todo = "Everything ticked is complete"
        else:
            todo = "Tick analyses to run several at once, or run one with its own Run"
        tip = re.sub(r"<br\s*/?>", "\n", full)
        self._head_todo = (todo, re.sub(r"<[^>]+>", "", tip))
        self._show_analyses_head()

    def _show_analyses_head(self) -> None:
        todo, tip = getattr(self, "_head_todo", ("", ""))
        cards = self.card_accordion.cards if hasattr(self, "card_accordion") else self._cards.values()
        shown = [c for c in cards if not c.isHidden() and c.runnable]  # (with the single position of AFM / TFM)
        if self._card_run:  # of the run going on
            shown = [c for c in shown if c.key in self._card_run]
            complete, what = sum(1 for c in shown if c.state == DONE), "complete"
        else:
            complete, what = sum(1 for c in shown if self._card_done.get(c.key)), "complete"
            if not complete:
                complete, what = sum(1 for c in shown if c.ticked()), "selected"
        self.analyses_header.set_text(f"{complete} of {len(shown)} {what}", "\n\n".join(filter(None, (todo, tip))))

    def _effmap_check(self):
        """The tick of the efficiency map in the Analyses tab."""
        return next(f._widgets["run_effmap"] for f in self.analysis_form.forms if "run_effmap" in f._widgets)

    def _sync_effmap_forced(self) -> None:
        """The drive-cycle losses need the efficiency map: ticked with them and greyed (the tick the user had set comes
        back when they are switched off)."""
        on = bool(self.analysis_form.values().get("run_cycle_losses")) and not self.extension.flux3d
        check = self._effmap_check()
        forced = self._effmap_forced  # None, or the tick the user had set
        if on and forced is None:
            self._effmap_forced = bool(self.analysis_form.values().get("run_effmap"))
            check.setToolTip("Ticked by the drive-cycle losses: they come from the efficiency map.")
            check.setEnabled(False)
            if not self._effmap_forced:
                self.analysis_form.set_values({"run_effmap": True})
                self.on_analysis_changed("run_effmap")
        elif not on and forced is not None:
            self._effmap_forced = None
            check.setToolTip("")
            check.setEnabled(True)
            if not forced:
                self.analysis_form.set_values({"run_effmap": False})
                self.on_analysis_changed("run_effmap")

    def _sync_cycle_losses_note(self) -> None:
        """Where the load profile of the drive-cycle losses comes from – a warning while there is none."""
        if not hasattr(self, "cycle_losses_note") or not hasattr(self, "lp_form"):
            return
        on = bool(self.analysis_form.values().get("run_cycle_losses"))
        self.cycle_losses_note.setVisible(on)
        if not on:
            return
        if self.lp_form.values().get("lp_on"):
            from ..loadprofile import CYCLES

            vals = self.lp_form.values()
            src = vals.get("lp_source", "cycle")
            what = {"cycle": CYCLES.get(vals.get("lp_cycle", ""), "imported drive cycle"),
                    "duty": f"duty type {vals.get('lp_duty', '')}", "import": "imported profile"}.get(src, src)
            self.cycle_losses_note.setText(f"ⓘ Load profile of the Operating Point tab: {what}.")
            theme.set_kind(self.cycle_losses_note, "")
        else:
            self.cycle_losses_note.setText("No load profile: tick Load Profile in the Operating Point tab and define "
                                           "the drive cycle, duty type or profile there.")
            theme.set_kind(self.cycle_losses_note, "warn")

    def _other_solver_parts(self) -> dict[str, str]:
        """Parts solved by another solver than FEMM (part -> description for the Analyses info): the AC winding
        losses (the slots filled with the conductors drawn – on FEMM's slot outlines or an own 2D FE); an extension
        package may replace this method of its window."""
        vals = self.analysis_values() | {"type_id": self.type_id}
        plan = analysis_plan(vals | self.speed_form.values() | self._symmetries())
        st = ac_settings_of(vals)
        own = f"own 2D FE with the conductors drawn, {st['samples']} positions per period"
        out = {}
        for part, what, basis in (("ac_rotation", "at the operating point", "rotation"),
                                  ("ac_open_circuit", "at no load", "open circuit"),
                                  ("ac_map", "of the efficiency map", "loss map")):
            method = core.ac_method_of(part, plan)
            how = (f"the slots on the outlines of the {basis}'s FEMM solutions – no further FEMM steps"
                   if core.ac_from_femm(part, plan) else own + (", one field solution per loss-map point"
                                                                if part == "ac_map" else ""))
            cal = st["calibration"] if part == "ac_map" else "off"
            out[part] = (f"AC winding losses {what} ({AC_SHORT.get(method, method)}; {how}"
                         + (f"; calibrated with {AC_SHORT.get(cal, '?')}" if cal != "off" else "") + ")")
        return out
