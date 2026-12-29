"""Machine Geometry Drawer – interactive cross-section editor (port of ``MachineGeometryApp.m``).

Run with ``uv run torqueforge``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys

from PySide6.QtCore import QEvent, QLocale, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QFontDatabase, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, core, edition, licensing
from ..engine import RunSpec, Session
from ..femm.locate import find_femm_dir
from ..femm.own import available
from ..femm.runner import default_workdir
from ..geometry import MACHINE_TYPES, Machine
from ..project import SUFFIX as PROJECT_SUFFIX
from ..scripting import PYTHON_SUFFIX
from . import look, theme
from . import window_common as common
from .extension import WindowExtension, extensible
from .femm_procs import clean_work_files, end_processes, own_femm_processes
from .results_panel import StudyWorker
from .step_bar import StepBar, StepNavigation
from .topology_selector import TopologySelector
from .widgets import FlowLayout, ParamForm, align_form_labels
from .winding_panel import WindingPanel
from .window_analyses import AnalysesPage
from .window_common import (
    DISCLAIMER,
    DISCLAIMER_DE,
    DISCLAIMER_KEY,
    LICENSE_CONTACT,
    LICENSE_SALES,
    NO_FILE,
    RESOURCES,
    WINDOW_GEOMETRY_KEY,
    WINDOW_SPLIT_KEY,
    _json_clean,
    _run_icon,
    _stored_sec_per_solution,
    _with_header,
    app_icon,
    log_exception,
    scroll_area,
)
from .window_derived import DerivedResults
from .window_drawing import DrawingArea
from .window_machine import MachineInputs
from .window_materials import ComponentPages
from .window_operating import OperatingPages
from .window_project import ProjectFiles
from .window_results import ResultsAndRuns


class _BrandRow(FlowLayout):
    """The name of the program and the file buttons in one row: too narrow for all of it, the buttons go without their
    icons before they wrap below the name."""

    def __init__(self, spacing: int = 1):
        super().__init__(spacing=spacing)
        self.file_buttons: list = []
        self._full = 0  # the width of the row with the icons

    def setGeometry(self, rect) -> None:
        m = self.contentsMargins()
        room = rect.width() - m.left() - m.right()
        beside = Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        icons = [b for b in self.file_buttons if not b.icon().isNull()]
        if icons and icons[0].toolButtonStyle() == beside:
            widths = [self.itemAt(i).sizeHint().width() for i in range(self.count())]
            self._full = sum(widths) + self.spacing() * (len(widths) - 1)
        style = beside if room >= self._full else Qt.ToolButtonStyle.ToolButtonTextOnly
        for b in icons:
            if b.toolButtonStyle() != style:
                b.setToolButtonStyle(style)
        super().setGeometry(rect)


class MainWindow(ComponentPages, OperatingPages, AnalysesPage, DerivedResults, ResultsAndRuns, MachineInputs, DrawingArea, ProjectFiles, QMainWindow):
    _maps_ready = Signal(object)  # loss map whose efficiency maps were evaluated in the background
    _app_name = "TorqueForge"  # first part of the window title (an extension sets its own start title)
    # ask before unsaved changes are lost (Close, Open, New); "0" in TORQUEFORGE_CONFIRM_UNSAVED: never (test runs)
    confirm_unsaved = os.environ.get("TORQUEFORGE_CONFIRM_UNSAVED", "1") != "0"

    def setWindowTitle(self, title: str) -> None:  # Qt override: the demo shows its expiry date in every title
        title = title.replace("[*]", "")
        if title.endswith(f" – {NO_FILE}"):  # the start title names the application ("TorqueForge 3D" …)
            self._app_name = title[:-len(NO_FILE) - 3]
        super().setWindowTitle(title + "[*]" + edition.title_suffix())  # "*": unsaved changes

    def _maps_done(self, lossmap) -> None:
        """Called in the worker thread of the evaluator: queued into the window thread."""
        with contextlib.suppress(RuntimeError):  # the window was closed meanwhile
            self._maps_ready.emit(lossmap)

    def __init__(self, extension: type[WindowExtension] = WindowExtension):
        super().__init__()
        self.extension = extension(self)  # further machine classes and views (gui.extension)
        self.setWindowTitle(f"TorqueForge – {NO_FILE}")
        self._fit_to_screen(1440, 900)
        self.machine: Machine | None = None
        self._waveform_data: dict = {}  # tables of the current waveform (plain data)
        self._dxf_data: dict = {}  # imported rotor / stator as plain data (core.imported, torqueforge.dxf_import)
        # sections of the opened project this window does not read (e.g. "view3d", "afm" of TorqueForge 3D, or of a
        # later version): saved again unchanged (V3D-10)
        self._extra_sections: dict = {}
        self._sig_memo: tuple[str, str] = ("", "")  # (inputs, their fingerprint): _result_signature
        self._femm_worker: StudyWorker | None = None
        # the engine session of this window: the stored results with their fingerprints and the runs. The forms hold
        # the inputs while they are edited; :meth:`sync_session` hands them over
        self.session = Session()
        self._project_path: str | None = None  # .tqf file of the session
        self._run_spec: RunSpec | None = None  # the running (last) analysis
        self._done: dict[str, str] = {}  # part -> settings fingerprint of the result it holds (the shown parts)
        # (every stored part is in the session: the shown study is its current part – stale parts stay stored, going
        # back to their inputs shows them again, until the next run replaces them)
        # Stale results stay on show, greyed (the stale overlay with Reset Settings / Run Simulation): ``_frozen`` –
        # the panel keeps showing them instead of the current parts (``_current_view``, the study the inputs have);
        # ``_outdated_shown`` – they are results of an earlier model (``session.outdated``)
        self._frozen = False
        self._outdated_shown = False
        self._current_view = None
        self._grey_parts: list[str] = []  # stale parts still shown (core.PARTS)
        self._grey_derived: list[str] = []  # stale derived results still shown (STALE_EFFMAPS, STALE_CYCLE)
        self._shown_parts: tuple = ()  # the parts of the study the panel shows
        self._seen_key = None  # (the current parts last checked: done marks only when they change)
        self._view_key = None  # (stored study, shown parts) of the shown study
        # dimension overlay: parameter under the mouse / being edited, and its drawn artists
        self._dim_hover, self._dim_focus, self._dim_artists = "", "", []
        # the overlay drawn: (parameter, machine, overlay ticked, drawing) – the drawing counts every new plot
        self._dim_shown, self._dim_epoch = None, 0
        self._fit_note = ""  # rotor dimensions adapted to a new pole count: shown once with the geometry status
        self._parallel_note = ""  # parallel branches lowered to what the winding allows (Windings tab)
        self._geometry_error = ""  # why the current inputs give no cross-section ("" = it was drawn)
        # time of one FEMM solution per instance, learnt from each run and kept for the next start
        self._solution_times = {own: _stored_sec_per_solution(own) for own in (False, True)}  # (own solver?) -> [s]
        self._run_timing = None  # (FEMM solutions, instances) of the running analysis, for the time estimate
        self._run_stale = False  # inputs changed while the analysis runs: its results will be shown greyed (shelved)
        # unsaved changes: the session as last saved / opened / started (``_session_state``); None until the window
        # is complete
        self._clean = None
        self._project_type: str | None = None  # topology held by the project file (Save asks before another one
        # overwrites it)
        self._project_stamp = None  # (mtime, size) of the project file when it was opened / saved by this window
        self._script_name = ""  # model script the session was loaded from (window title)
        self._maps_status = None  # the status line of a run that waits for them (η_max added when they are done)
        self._run_maps_pending = None  # (elapsed, instances, kept) of a run whose efficiency maps are being computed
        self._maps_ready.connect(self._on_background_maps)
        self.session.derived.on_maps = self._maps_done
        self._dirty_timer = QTimer(self, singleShot=True, interval=250)  # (coalesces the check of rapid edits)
        self._dirty_timer.timeout.connect(self._update_modified)

        self._timer = QTimer(self, singleShot=True, interval=60)  # coalesce rapid edits
        self._timer.timeout.connect(self.update_geometry)

        self.winding_panel = WindingPanel()
        self.winding_panel.changed.connect(self.schedule_update)
        self.winding_panel.config_selected.connect(self.on_winding_config_selected)

        splitter = QSplitter()
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        # both sides grow with the window, in proportion (G2D-14: a fixed input column cut the choices of the forms
        # even on a large screen)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setHandleWidth(1)
        splitter.setSizes([580, 860])  # wide enough for the input tabs up to "Analyses"
        self.setCentralWidget(splitter)
        self._splitter = splitter

        self.geo_tabs.setTabText(1, MACHINE_TYPES[self.type_id].rotor_tab)
        self._default_type = self.type_id  # topology of a new, blank model
        self._show_forms_of_type()  # the forms of the start type (the stacks begin on their first page)
        self.load_defaults()
        self.on_analysis_changed()
        self._sync_import_ui()
        self.update_geometry()
        self.sync_session()  # (what the edits compare with)
        views = {self.friction_form: "Mechanical Losses", self.lp_form: "Load Profile"}
        for form in self.tabs.findChildren(ParamForm):  # an edit with the results on show: to the view of its step
            view = views.get(form)
            form.changed.connect(lambda _key, view=view: self.show_view_of_edit(view))
        self.installEventFilter(self)  # Close: unsaved changes are asked for first (before anything is stopped)
        self.extension.started()
        QTimer.singleShot(0, self._start_clean)  # the start state
        QTimer.singleShot(0, self._align_forms)  # (with the style sheet set: the label widths it gives)

    # ---------------------------------------------------------------- engine session
    @property
    def _stored(self) -> tuple | None:
        """``(study, done)`` of every stored part, current or not (None: no results, or those of an earlier model)."""
        study, done, _sig = self.session.stored
        return None if study is None or self._outdated_shown else (study, done)

    @property
    def _results_sig(self) -> str | None:
        """Fingerprint of the model inputs the stored results belong to."""
        return self.session.stored[2]

    def sync_session(self) -> Session:
        """The session with the inputs of the forms as they are now."""
        self.session.replace_inputs(self._collect_inputs())
        return self.session

    def _align_forms(self) -> None:
        """One label column per input page."""
        for i in range(self.tabs.count()):
            width = {"Windings": 230, "Materials": 230, "Loss Models": 230, "Solver": 230, "Operating Point": 210,
                     "Cooling": 210}.get(self.tabs.tabText(i), 200)
            align_form_labels(self.tabs.widget(i), width)

    # ---------------------------------------------------------------- unsaved changes
    def _fit_to_screen(self, width: int, height: int) -> None:
        """Start size ``width`` × ``height``, at most the free area of the screen (a small screen or a large scaling:
        the window frame stays on it)."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            width, height = min(width, avail.width()), min(height, max(avail.height() - 40, 200))  # (the title bar)
        self.resize(width, height)

    @extensible
    def _session_state(self) -> tuple:
        """What a project file of the session holds: the inputs (as JSON) and the stored results (by identity). The
        derived side of each coupled pair (air gap / rotor radius, current / current density) is left out: it follows
        from the driving inputs – or has no effect, as the field-current density of a machine without field winding,
        which keeps the value of an EESM visited before."""
        try:
            inputs = self._collect_inputs()
            # (the graph shown is saved with the project, but browsing the results is no unsaved change)
            (inputs.get("display") or {}).pop("results_view", None)
            derived = core.derived_keys(inputs)
            for sec in ("stator", "rotor", "excitation", "field"):
                for key in derived & set(inputs.get(sec) or {}):
                    del inputs[sec][key]
            inputs = json.dumps(_json_clean(inputs), sort_keys=True, default=str)
        except Exception as e:  # noqa: BLE001 – inputs that cannot be collected (window being built): unknown
            inputs = f"? {e}"
        return inputs, (self._stored[0] if self._stored is not None else None)

    def is_modified(self) -> bool:
        """Inputs or results changed since the session was last saved, opened or started."""
        if self._clean is None:
            return False
        inputs, results = self._session_state()
        return inputs != self._clean[0] or results is not self._clean[1]

    def _mark_clean(self) -> None:
        """The session as it is now is saved (or new / just opened): no unsaved changes."""
        self._clean = self._session_state()
        self.setWindowModified(False)
        self._update_title()

    def _start_clean(self) -> None:
        """The start state; from now on every edit updates the "*" of unsaved changes in the title."""
        if self._clean is None:
            self._mark_clean()
        for form in self.findChildren(ParamForm):
            form.changed.connect(self._changed)
        for w in self.findChildren(QCheckBox):
            w.toggled.connect(self._changed)
        for w in self.findChildren(QComboBox):
            w.currentIndexChanged.connect(self._changed)
        for w in self.findChildren(QAbstractSpinBox):
            w.editingFinished.connect(self._changed)
        self.colors.changed.connect(self._changed)
        self.type_combo.changed.connect(self._changed)
        self.winding_panel.changed.connect(self._changed)

    def _changed(self, *_) -> None:
        """An input may have changed: check for unsaved changes (coalesced)."""
        timer = getattr(self, "_dirty_timer", None)
        if timer is not None and self._clean is not None:
            timer.start()

    def _update_modified(self) -> None:
        self.setWindowModified(self.is_modified())
        self._update_title()

    def _update_title(self) -> None:
        """Title: the project file (the "*" of unsaved changes; a new topology of the opened project named)."""
        if self._project_path:
            name = os.path.basename(self._project_path)
            if self._project_type not in (None, self.type_id):
                name += f" → {MACHINE_TYPES[self.type_id].name}, not saved yet"
        elif self._script_name:
            name = f"{self._script_name} (script)"
        else:
            name = NO_FILE
        self.setWindowTitle(f"{self._app_name} – {name}")

    def _ask_save_changes(self, action: str) -> bool:
        """Before ``action`` (e.g. "opening a project") replaces the session: unsaved changes are saved, discarded
        or the action is cancelled. True: go ahead."""
        if not self.confirm_unsaved or not self.is_modified():
            return True
        where = f" to {os.path.basename(self._project_path)}" if self._project_path else ""
        box = QMessageBox(QMessageBox.Icon.Warning, "Unsaved Changes",
                          f"The model has changes that are not saved (inputs or results).\n\nSave them{where} before "
                          f"{action}?", parent=self)
        box.setStandardButtons(QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                               | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        box.setEscapeButton(QMessageBox.StandardButton.Cancel)
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    @extensible
    def _confirm_close(self) -> bool:
        """Close: a running analysis is stopped only after a confirmation, unsaved changes are asked for."""
        if not self.confirm_unsaved:
            return True
        if self._femm_worker is not None:
            return QMessageBox.question(
                self, "Close TorqueForge", "A FEMM analysis is running. Close anyway?\n\nThe analysis is stopped: its "
                "results and the changes that are not saved are lost.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
        return self._ask_save_changes("closing")

    def eventFilter(self, obj, event) -> bool:
        if obj is self and event.type() == QEvent.Type.Close and not self._confirm_close():
            event.ignore()  # stays open (closeEvent – which stops the work – is not reached)
            return True
        return super().eventFilter(obj, event)

    # ---------------------------------------------------------------- layout
    def _build_left(self) -> QWidget:
        left = QWidget()
        left.setObjectName("leftPanel")
        left.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        left.setMinimumWidth(420)
        v = QVBoxLayout(left)
        v.setContentsMargins(0, 0, 1, 0)
        v.setSpacing(0)

        brand = _BrandRow(spacing=1)  # (a narrow panel: without the icons, then the buttons wrap)
        brand.setContentsMargins(15, 12, 12, 0)
        title = QWidget()
        th = QHBoxLayout(title)
        th.setContentsMargins(0, 0, 10, 0)
        th.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(QIcon(os.path.join(RESOURCES, "torqueforge.svg")).pixmap(32, 32))
        th.addWidget(logo)
        name = QLabel("TorqueForge")
        name.setObjectName("brand")
        th.addWidget(name)
        about = QToolButton()  # version, edition, license texts, contact
        about.setText(f"v{__version__}")
        about.setObjectName("version")
        about.setToolTip("About TorqueForge: version, edition, license texts and contact")
        about.clicked.connect(self.show_about)
        th.setSpacing(4)
        th.insertSpacing(1, 6)
        th.addWidget(about)
        brand.addWidget(title)
        QShortcut(QKeySequence("F1"), self, activated=self.context_help)
        # project file: open / save / save as (.tqf)
        demo = edition.is_demo()  # (no model scripts in the demo)
        for text, icon, tip, slot, keys in (
                ("New", "new", "Start a new, blank model with the default settings – Ctrl+N",
                 self.new_project, "Ctrl+N"),
                ("Open", "open",
                 "Open a project (.tqf)" + ("" if demo else " or a Python model script (.py)") + " – Ctrl+O",
                 self.open_project, "Ctrl+O"),
                ("Save", "save",
                 "Save the project with all inputs and results (.tqf) – Ctrl+S", self.save_project, "Ctrl+S"),
                ("Save as…", None, ("Save the project under a new name (.tqf)" + ("" if demo else
                                    ", or the model as a Python (.py) or MATLAB (.m) script of the scripting API")
                                    + " – Ctrl+Shift+S"), self.save_project_as, "Ctrl+Shift+S"),
                # the documentation; F1 opens it at the input under the mouse or in focus
                ("Help", "help", ("Documentation: handbook (methods and models), scripting API – F1; on an input F1 "
                                  "opens its entry"), lambda: self.show_documentation(), None)):
            b = QToolButton()
            b.setObjectName("flat")
            b.setText(text)
            if icon is not None:
                look.set_icon(b, icon)
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            brand.addWidget(b)
            brand.file_buttons.append(b)
            if keys:
                QShortcut(QKeySequence(keys), self, activated=slot)
        v.addLayout(brand)

        # machine topology: stator/rotor arrangement (schematic buttons), then the rotor design
        self.type_combo = TopologySelector()
        self._shown_type = self.type_combo.currentData()
        self.type_combo.changed.connect(lambda _tid: self.on_type_changed())
        self.type_combo.stator_type_changed.connect(self._on_stator_type_selected)  # shown in the Geometry tab

        self.tabs = QTabWidget()
        head = _with_header  # every page opens with its title and one muted line, as the Analyses tab
        self.tabs.addTab(scroll_area(head(self._build_topology_tab(), "Topology")), "Topology")
        self.tabs.addTab(scroll_area(head(self._build_geometry_tab(), "Geometry",  # (a low window: scrolls, not cut off)
                                      "Active length and the dimensions of stator and rotor")), "Geometry")
        self.tabs.addTab(scroll_area(head(self._build_windings_tab(), "Windings")), "Windings")
        self.tabs.addTab(scroll_area(head(self._build_materials_tab(), "Materials")), "Materials")
        self.tabs.addTab(scroll_area(head(self._build_excitation_tab(), "Operating Point",
                                      "Drive limits, the single operating point, temperatures and the load profile")),
                         "Operating Point")
        self.tabs.addTab(scroll_area(head(self._build_cooling_tab(), "Cooling",
                                      "Cooling, housing, insulation and the limits of the thermal model")), "Cooling")
        analyses = self.tabs.addTab(scroll_area(self._build_analyses_tab()), "Analyses")
        self.tabs.setTabIcon(analyses, _run_icon())  # highlighted: where the runs are configured
        self.tabs.setTabToolTip(analyses, "Choose the analyses and start the run")
        cal_page = scroll_area(head(self._build_calibration_tab(), "Calibration"))
        self.tabs.addTab(scroll_area(head(self._build_loss_models_tab(), "Loss Models",
                                      "How the losses are computed: iron, copper, AC winding, magnet, sleeve and "
                                      "wedge losses")), "Loss Models")
        self.tabs.addTab(cal_page, "Calibration")
        self.tabs.addTab(scroll_area(head(self._build_femm_tab(), "Solver", "Model extent, mesh and field solver")),
                         "Solver")
        self.tabs.addTab(scroll_area(head(self._build_display_tab(), "Display", "Theme, view and colours of the plots")),
                         "Display")
        self.tabs.currentChanged.connect(lambda _i: theme.flush_pending())  # (connected first: before the page shows)
        self.tabs.currentChanged.connect(self._on_left_tab_changed)
        # the workflow as a step bar (left to right) instead of plain tabs; Solver and Display are settings
        self.tabs.tabBar().hide()
        self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)  # (hidden: Tab must not get stuck on it)
        for keys, step in (("Ctrl+PgDown", 1), ("Ctrl+PgUp", -1)):  # next / previous step or setting, anywhere
            QShortcut(QKeySequence(keys), self, activated=lambda s=step: self.tabs.setCurrentIndex(
                min(max(self.tabs.currentIndex() + s, 0), self.tabs.count() - 1)))
        n_steps = 7
        names = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        self.step_bar = StepBar(names[:n_steps], names[n_steps:])
        self.step_bar.clicked.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.step_bar.set_current)
        v.addSpacing(12)
        v.addWidget(self.step_bar)
        v.addWidget(look.hairline())
        v.addWidget(self.tabs, 1)
        v.addWidget(look.hairline())
        v.addWidget(StepNavigation(self.tabs, n_steps))
        # the run button: fixed at the bottom of the panel (outside the scrolled page), shown in the Analyses step
        run_row = QHBoxLayout()
        run_row.setContentsMargins(20, 0, 20, 16)
        run_row.addWidget(self.run_big_btn)
        self._run_row = run_row
        v.addLayout(run_row)
        analyses_index = names.index("Analyses")
        self.tabs.currentChanged.connect(lambda i: self.run_big_btn.setVisible(i == analyses_index))
        self.run_big_btn.setVisible(self.tabs.currentIndex() == analyses_index)
        self.tabs.currentChanged.connect(lambda i: run_row.setContentsMargins(20, 0, 20, 16 if i == analyses_index else 0))
        run_row.setContentsMargins(20, 0, 20, 16 if self.tabs.currentIndex() == analyses_index else 0)
        self.femm_run_btn = self.run_big_btn
        return left

    def restore_window_state(self) -> None:
        """Size, position, maximised state and the split of the window as it was closed last; nothing kept
        (first start): the start size stays."""
        s = common._settings()
        geometry, split = s.value(WINDOW_GEOMETRY_KEY), s.value(WINDOW_SPLIT_KEY)
        try:
            if geometry is not None:
                self.restoreGeometry(geometry)  # (Qt puts a window of a screen no longer there back on one)
            if split is not None:
                self._splitter.restoreState(split)
        except (TypeError, ValueError):  # (settings of another version)
            pass

    def save_window_state(self) -> None:
        if QApplication.platformName() in ("offscreen", "minimal"):  # (tests: not the window of the user's start)
            return
        s = common._settings()
        s.setValue(WINDOW_GEOMETRY_KEY, self.saveGeometry())
        s.setValue(WINDOW_SPLIT_KEY, self._splitter.saveState())

    @extensible
    def closeEvent(self, event) -> None:
        try:
            self.save_window_state()
        except Exception:  # noqa: BLE001,S110 – settings that cannot be written: closed all the same
            pass
        sim = getattr(self, "_sim_worker", None)
        if sim is not None and sim.isRunning():  # the simulation model being written: ends at its next progress step
            sim.stop()
            sim.wait(60000)
        worker = self._femm_worker
        if worker is not None:  # a running analysis: stop it (FEMM processes end with it), no results any more
            import warnings

            for sig in (worker.done, worker.failed, worker.progress):
                with warnings.catch_warnings():  # (nothing connected: a warning of PySide)
                    warnings.simplefilter("ignore", RuntimeWarning)
                    try:
                        sig.disconnect()
                    except (RuntimeError, TypeError):
                        pass
            worker.stop()
            if not worker.wait(5000):  # FEMM does not answer (hangs or solves a long step): end its processes
                end_processes(own_femm_processes())  # (only the FEMM this program started) – no orphan left
                worker.wait(10000)
        self.session.close()  # (the FEMM window of the last run)
        others = [w for w in QApplication.topLevelWidgets()
                  if isinstance(w, MainWindow) and w is not self and w.isVisible()]
        try:  # the FEMM model and solution files of this program (temp folder) – unless another window uses them
            if not others:
                clean_work_files(default_workdir(), only_pid=os.getpid())
        except Exception:  # noqa: BLE001,S110 – a temp folder that cannot be read: nothing to clean
            pass
        super().closeEvent(event)


def accept_disclaimer() -> bool:
    """Disclaimer shown at the start; False if the user declines (the program then quits). "Yes, don't show again"
    stores the fingerprint of the text: the same text is not shown again, a changed one is. The text can be switched
    between English and German."""
    with open(DISCLAIMER, encoding="utf-8") as f:
        text = f.read()
    with open(DISCLAIMER_DE, encoding="utf-8") as f:
        german = f.read()
    settings, digest = common._settings(), hashlib.sha256((text + german).encode("utf-8")).hexdigest()
    if settings.value(DISCLAIMER_KEY, "") == digest:
        return True
    box = QDialog()
    box.setWindowTitle("TorqueForge – Disclaimer")
    box.setWindowIcon(app_icon())
    in_german = QLocale.system().language() == QLocale.Language.German
    view = QPlainTextEdit(german if in_german else text)  # scrollable, fixed-width font keeps the indented sections aligned
    view.setReadOnly(True)
    view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    view.setMinimumSize(280, 120)  # (a small screen / large scaling: the text scrolls, the buttons stay visible)
    buttons = QDialogButtonBox()
    accept = buttons.addButton("Accept", QDialogButtonBox.ButtonRole.AcceptRole)
    remember = buttons.addButton("Yes, don't show again", QDialogButtonBox.ButtonRole.AcceptRole)
    remember.setToolTip("Accept and skip this notice at the next starts, until its text changes "
                        "(it stays available under About TorqueForge)")
    remember.clicked.connect(lambda: settings.setValue(DISCLAIMER_KEY, digest))
    language = buttons.addButton("English" if in_german else "Deutsch", QDialogButtonBox.ButtonRole.ActionRole)

    def switch() -> None:
        to_german = language.text() == "Deutsch"
        view.setPlainText(german if to_german else text)
        language.setText("English" if to_german else "Deutsch")

    language.clicked.connect(switch)
    buttons.addButton("Quit", QDialogButtonBox.ButtonRole.RejectRole)
    buttons.accepted.connect(box.accept)
    buttons.rejected.connect(box.reject)
    accept.setDefault(True)
    layout = QVBoxLayout(box)
    layout.addWidget(view, 1)
    layout.addWidget(buttons)
    # wide enough for the longest line, at most the free area of the screen (minus the window frame)
    fm = view.fontMetrics()
    columns = max((len(line) for line in (text + german).splitlines()), default=80)
    want = QSize(fm.horizontalAdvance("M") * columns + 70, fm.lineSpacing() * 32 + 100)
    screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        size = QSize(min(want.width(), avail.width() - 16), min(want.height(), avail.height() - 48))
        box.resize(size)
        box.move(avail.x() + (avail.width() - size.width()) // 2,  # centred in the free area, caption included
                 avail.y() + max((avail.height() - size.height() - 40) // 2, 0))  # (move: the frame)
    else:
        box.resize(want)
    return box.exec() == QDialog.DialogCode.Accepted


def _ask_license(settings) -> licensing.License | None:
    """Prompt for the license key of the demo, verify it against the shipped public key and store it; None if cancelled."""
    title = "TorqueForge Demo – License"
    for attempt in range(5):
        prompt = ("Please enter your TorqueForge demo license key." if not attempt
                  else "That key is not valid for this version (or has expired). Please try again.")
        key, ok = QInputDialog.getMultiLineText(None, title, prompt + f"\n\nContact: {LICENSE_CONTACT}", "")
        if not ok:
            return None
        lic = licensing.verify(key)
        if lic is not None and lic.edition == "demo" and not lic.is_expired():
            settings.setValue("license/key", key.strip())
            return lic
    QMessageBox.critical(None, title, "No valid license key entered. TorqueForge will close.\n\n"
                         f"Licenses are not available yet. If you are interested, write to {LICENSE_SALES}.")
    return None


def license_gate() -> bool:
    """Before anything else, in the demo only: the build's time backstop, then a matching, unexpired license key. True to
    go on. The full edition asks for no key: noncommercial use is free."""
    if not edition.is_demo():
        return True
    title = "TorqueForge Demo"
    if edition.past_backstop():
        QMessageBox.critical(None, title, f"This version of TorqueForge expired on {edition.backstop_text()}.\n\n"
                             f"For a current version please contact {LICENSE_CONTACT}.")
        return False
    settings = common._settings()
    lic = licensing.verify(settings.value("license/key", "") or "")
    if lic is None or lic.edition != "demo" or lic.is_expired():
        lic = _ask_license(settings)
        if lic is None:
            return False
    if lic.expires and not edition.check_clock(settings):
        QMessageBox.critical(None, title, "The system date of this computer is earlier than at a previous start.\n\n"
                             "Please correct the date and time and start again.")
        return False
    return True


def _excepthook(kind, exc, tb) -> None:
    """Uncaught errors (e.g. in a Qt slot): into the error log as well, not only to a console that may be hidden."""
    if issubclass(kind, KeyboardInterrupt):
        sys.__excepthook__(kind, exc, tb)
        return
    path = log_exception(exc.with_traceback(tb))
    _show_error(exc, path)


_error_box = None  # the error message on show (one at a time: a failing slot repeated is not a flood of boxes)


def _show_error(exc: BaseException, path: str) -> None:
    """An uncaught error is said in the window, not only in the log: a button that seems to do nothing. A
    non-modal box with the message, the traceback under "Show Details…" and where the log is."""
    global _error_box
    import traceback

    app = QApplication.instance()
    if app is None or _error_box is not None:
        return
    parent = app.activeWindow()
    box = QMessageBox(QMessageBox.Icon.Warning, "Unexpected Error",
                      f"An action failed: {type(exc).__name__}: {exc}"[:600], QMessageBox.StandardButton.Ok, parent)
    box.setInformativeText("The window keeps working; the last step may not have been completed."
                           + (f"\nDetails are logged in {path}" if path else ""))
    box.setDetailedText("".join(traceback.format_exception(exc)))
    box.setWindowModality(Qt.WindowModality.NonModal)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

    def closed(_r=None) -> None:
        global _error_box
        _error_box = None

    box.finished.connect(closed)
    _error_box = box
    box.show()


def main(extension: type[WindowExtension] = WindowExtension) -> None:
    """Start the program; ``extension``: further machine classes of its window."""
    sys.excepthook = _excepthook
    if edition.is_demo() and len(sys.argv) > 1 and sys.argv[1].lower().endswith(PYTHON_SUFFIX):
        sys.exit("Scripting is not available in the TorqueForge demo.")
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(PYTHON_SUFFIX):  # torqueforge script.py [args]: no window
        from ..scripting import run_script

        run_script(sys.argv[1], sys.argv[2:])
        return
    if sys.platform == "win32":  # own taskbar entry and icon instead of the Python interpreter's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TorqueForge.TorqueForge")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("TorqueForge")
    app.setOrganizationName("TorqueForge")
    app.setWindowIcon(app_icon())
    theme.apply(app, common._settings().value("theme", "system"))
    try:  # FEMM files left in the temp folder by TorqueForge programs that have ended (a crash, a stopped run)
        clean_work_files(default_workdir())
    except Exception:  # noqa: BLE001,S110
        pass
    if not license_gate():
        sys.exit(0)
    if not accept_disclaimer():
        sys.exit(0)
    if find_femm_dir() is None and not available():  # neither FEMM nor the built-in solver: nothing could be solved
        QMessageBox.warning(None, "TorqueForge – no field solver",
                            "The built-in field solver does not run on this computer (its library tfcore.dll is missing, or "
                            "the processor has no AVX2), and FEMM 5 is not installed.\n\n"
                            "To solve with FEMM 5 (Solver tab › Field solver): install it with its original installer (https://www.femm.info), "
                            "or set FEMM_DIR to its bin folder, then restart TorqueForge.")
    with theme.deferred_style_sheet(app):  # built without the style sheet, which is set once afterwards (V3D-07)
        win = MainWindow(extension)
    win.restore_window_state()
    win.show()
    args = [a for a in sys.argv[1:] if a.lower().endswith(PROJECT_SUFFIX) and os.path.isfile(a)]
    if args:  # double-click on a project file (file association of the installer)
        QTimer.singleShot(0, lambda: win.open_project(args[0]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
