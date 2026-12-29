"""Results tab: run control plus the sub-tabs Table, Graphs and Field."""

from __future__ import annotations

import os
import re
import warnings

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QSize, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core import STALE_PREFIX, merge_results, stale_notice
from ..engine.derived import STALE_CYCLE, STALE_EFFMAPS
from ..engine.execution import CancelToken, Event, PartProgress, Progress, RunSpec, execute
from ..femm import plots
from ..femm.fluxmap import TorqueSpeedResult
from ..femm.losses import IronLossResult
from ..femm.model import FemmModel
from ..femm.report import (
    HEADING,
    MACHINE_SECTION,
    NOTE_NAMES,
    export_files,
    export_groups,
    export_tables,
    loss_torque,
    machine_rows,
    previous_export_files,
    select_tables,
    summary_rows,
    write_csv_tables,
    write_xlsx_tables,
)
from ..femm.runner import StudyResult
from ..text import title_case, title_case_figure
from . import look, theme
from .analysis_style import analysis_of, badge_icon
from .field_view import FieldData, FieldView, RangeBar
from .plot_toolbar import PlotToolbar
from .results_look import (GraphList, PlotArea, ResultTable, ResultTabs, StatusLine, export_menu, notes_label, tab_card,
                           table_page, top_row)
from .widgets import (
    Combo,
    FlowLayout,
    LabelSpinner,
    LazyCanvas,
    NumberSpin,
    Spinner,
    path_length_hint,
)

# the graphs in tabs by analysis: flux maps, torque–speed (with its current angle sweep), load profile, mechanics – the
# rest (single position, rotation, open circuit, losses …) in "Single OP"; the demagnetisation (check and
# critical current) in the Graphs sub-tab of its own tab "Demagnetisation" (DEMAG_TAB, with its cases and fields)
GRAPH_TABS = {"single": "Single OP", "fluxmap": "Flux Maps", "torque_speed": "Torque–Speed",
              "load_profile": "Load Profile", "mechanics": "Mechanics", "thermal": "Thermal",
              "simmodel": "Simulation Model"}
DEMAG_TAB = "Demagnetisation"
TAB_BADGE = {"single": "single_op"}  # the badge of a graph tab (else the analysis of its key)
DEMAG_KEYS = ("demag", "demag_crit")  # the analyses of the Demagnetisation tab (analysis_style keys)


# the graph a tab shows first (title case, as listed); else its first graph
DEFAULT_GRAPH = {"load_profile": "Load Profile: Loss Energy over Speed and Torque"}


def graph_tab_of(name: str) -> str:
    """The tab (key of :data:`GRAPH_TABS`, or "demag": the Demagnetisation tab) of a graph, from its name."""
    a = analysis_of(name)
    if a in DEMAG_KEYS:
        return "demag"
    return a if a in GRAPH_TABS else "single"


def is_demag_view(name: str) -> bool:
    """A field view of the demagnetisation (in Field, with the other field views)."""
    return analysis_of(name) in DEMAG_KEYS


def _snapshot_owner(study, attr: str):
    """The result whose kept fields a snapshot view shows (the demagnetisation: the check, else the critical current –
    the same load cases)."""
    if attr == "demag":
        from ..femm.demag import demag_results

        return demag_results(study)[0]
    return getattr(study, attr, None)


# the result tabs (ResultsPanel.tab_key) that show a stored part (core.PARTS) or a derived result (STALE_EFFMAPS,
# STALE_CYCLE): greyed by the stale overlay while that part is stale and still shown – the Data Table with any of them
STALE_TABS = {"static": ("single", "fields"), "rotation": ("single", "fields"), "open_circuit": ("single", "fields"),
              "ac_rotation": ("single",), "ac_open_circuit": ("single",), "fluxmap": ("fluxmap", "torque_speed"),
              "angle_sweep": ("torque_speed",), "effmap": ("efficiency", "load_profile"),
              "ac_map": ("efficiency", "load_profile"), "demag": ("demag", "fields"),
              "demag_crit": ("demag", "fields"), "demag_map": ("demag", "fields"), "demag_scmap": ("demag",),
              "mechanics": ("mechanics", "fields"), "simmodel": ("simmodel",),
              STALE_EFFMAPS: ("efficiency", "load_profile"), STALE_CYCLE: ("load_profile",)}
STALE_OVERLAY_TITLE = "Inputs Changed Since These Results"
STALE_OVERLAY_TEXT = ("Reset Settings restores the inputs these results were computed with; Run Simulation computes "
                      "them for the current inputs.")


def stale_tabs(parts) -> set[str]:
    """The result tabs to grey for the stale ``parts`` (keys of :data:`STALE_TABS`; "all": every tab)."""
    if "all" in parts:
        return {"all"}
    tabs = {t for p in parts for t in STALE_TABS.get(p, ())}
    return tabs | {"table"} if tabs else set()


class _StaleVeil(QWidget):
    """The light veil over greyed results: painted only – the mouse goes through to the plots underneath (zoom, pan,
    read values of the earlier results)."""

    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.hide()

    def paintEvent(self, event) -> None:
        from PySide6.QtGui import QPainter, QPen

        t = theme.current()
        veil = QColor(t.window)
        veil.setAlpha(95)
        p = QPainter(self)
        p.fillRect(self.rect(), veil)
        pen = QPen(QColor(t.status["warn"][1]))
        pen.setWidth(3)
        p.setPen(pen)
        p.drawRect(self.rect().adjusted(1, 1, -2, -2))
        p.end()


class StaleOverlay(QWidget):
    """Over a result tab whose results belong to earlier inputs: a light veil (the results stay readable and can be
    zoomed) and a compact banner at the top with Reset Settings and Run Simulation."""

    reset_requested = Signal()
    run_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("staleBox")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._veil = _StaleVeil()
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 8, 12, 8)
        h.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title = QLabel(STALE_OVERLAY_TITLE)
        self.title.setObjectName("staleTitle")
        self.text = QLabel(STALE_OVERLAY_TEXT)
        self.text.setWordWrap(True)
        col.addWidget(self.title)
        col.addWidget(self.text)
        h.addLayout(col, 1)
        self.reset_btn = QPushButton("Reset Settings")
        self.reset_btn.setObjectName("secondary")
        self.reset_btn.setToolTip("Set every input back to the values these results were computed with")
        self.reset_btn.clicked.connect(self.reset_requested)
        self.run_btn = QPushButton("Run Simulation")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("Run the analyses again with the current inputs (as Run Analyses)")
        self.run_btn.clicked.connect(self.run_requested)
        h.addWidget(self.reset_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        h.addWidget(self.run_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.hide()

    def attach(self, page: QWidget) -> None:
        """Lay over ``page`` (a result tab), following its size."""
        if self.parent() is not page:
            old = self.parent()
            if old is not None:
                old.removeEventFilter(self)
            self._veil.setParent(page)
            self.setParent(page)
            page.installEventFilter(self)
        self._place(page)
        self.show()

    def _place(self, page: QWidget) -> None:
        self._veil.setGeometry(page.rect())
        w = max(min(page.width() - 24, 860), 200)
        hgt = self.heightForWidth(w) if self.hasHeightForWidth() else self.sizeHint().height()
        self.setGeometry((page.width() - w) // 2, 10, w, max(hgt, self.minimumSizeHint().height()))
        self._veil.raise_()
        self.raise_()

    def setVisible(self, on: bool) -> None:  # (the veil with the banner)
        super().setVisible(on)
        self._veil.setVisible(bool(on) and self._veil.parent() is not None)
        if on and self._veil.parent() is not None:
            self._veil.raise_()
            self.raise_()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self._place(obj)
        elif obj is self.parent() and event.type() == QEvent.Type.ChildAdded and self.isVisible():
            self._veil.raise_()  # (a page moved in later – the graph page – stays under the veil)
            self.raise_()
        return super().eventFilter(obj, event)


# the field views, each named after the results tab of its analysis first (which simulation a picture belongs to)
VIEW_STATIC, VIEW_ROTATION = "Single OP – Single Position", "Single OP – Rotation"
VIEW_LOSS = "Single OP – Iron Loss Density"
VIEW_OC = "Single OP – Open Circuit"
# fields the map analyses kept of characteristic points (snapshots.FieldSnapshots: no extra solution): view ->
# (attribute of the study result, what the points are)
VIEW_FM, VIEW_AS = "Flux Maps – Field", "Torque–Speed – Current Angle Sweep"
VIEW_LM = "Efficiency – Loss Map"
SNAPSHOT_VIEWS = {VIEW_FM: ("fluxmap", "flux map"), VIEW_AS: ("angle_sweep", "current angle sweep"),
                  VIEW_LM: ("lossmap", "loss map, first rotor position")}
# the demagnetisation check: a view per load case ("Demagnetisation – Overcurrent (−i_d)") – in its quantity menu the utilisation and the field of the magnets (DEMAG_QUANTITIES,
# the utilisation first) and the fields of the solution of the case (QUANTITIES)
VIEW_DM = "Demagnetisation – "
VIEW_PM = "Single OP – Magnet Loss Density"
VIEW_SL = "Single OP – Sleeve Loss Density"
VIEW_WD = "Single OP – Wedge Loss Density"
VIEW_TH = "Thermal – Cross-Section Temperature"  # the FE field of the thermal cross-section (its own heat-flow mesh)
DEMAG_QUANTITIES = {"demag_ratio": "H_d/H_k – Magnet Utilisation", "demag_field": "H_d – Field in the Magnets"}
ALL_SECTIONS = "All Sections"  # table: every section in one list
NO_VALUE_COLOR = "#d4d4d8"  # parts without a value in a field view (e.g. everything but the magnets)
LOSS_NO_VALUE_COLOR = "#71717a"  # the same in the loss densities (inferno: black … pale yellow; white outlines)
# field quantities of the magnetic solutions: key -> (combo text, label, unit, colour map, signed)
QUANTITIES = {
    "B": ("|B| – Flux Density", "|B|", "T", "turbo", False),
    "H": ("|H| – Field Strength", "|H|", "kA/m", "turbo", False),
    "A": ("A_z – Vector Potential", "A_z", "mWb/m", "RdBu_r", True),
    "J": ("J_z – Current Density", "J_z", "A/mm²", "RdBu_r", True),
}
# quantities of a rotation over one electrical period (no animation): per element |B| averaged over the period – the
# iron utilisation – and its largest value – how far the iron is driven into saturation; stator and rotor elements
# each in their own frame (the rotor elements turn with the rotor)
PERIOD_QUANTITIES = {
    "B_mean": ("Mean |B| – over One Electrical Period", "|B|_mean", "T", "turbo", False),
    "B_max": ("Max |B| – over One Electrical Period", "|B|_max", "T", "turbo", False),
}
VIEW_MECH, VIEW_MECH_FULL, VIEW_MECH_DEF = ("Mechanics – Von Mises Stress (Pole)", "Mechanics – Von Mises Stress (Rotor)",
                                           "Mechanics – Deformation")


def demag_limit_warnings(rows: list, demag) -> list:
    """The drive current limit Î_max lies above the critical current of the (current) demagnetisation check –
    a warning row on top of the torque–speed and efficiency-map sections, which run up to Î_max."""
    case = getattr(demag, "imax_above_critical", None) if demag is not None else None
    if case is None:
        return rows
    text = (f"Î_max = {demag.i_max:.4g} A lies above the critical current {case.crit_current:.4g} A of the magnets "
            f"({case.label}, demagnetisation check): field weakening at the current limit demagnetises them – "
            "operating points near Î_max are not safe.")
    out, seen = [], set()
    for row in rows:
        sec = row[0]
        if sec not in seen and sec.startswith(("Torque–speed", "Efficiency map –")):
            out.append((sec, "Warning", text, ""))
        seen.add(sec)
        out.append(row)
    return out


def femm_failure_text(e: Exception) -> str:
    """The message of a failed run: a lost connection (the FEMM process crashed, ran out of memory or was closed)
    said as such – the system's own text (e.g. a localised WinError 10054) only as the detail."""
    lost = isinstance(e, ConnectionError | BrokenPipeError) or getattr(e, "winerror", None) in (10053, 10054) \
        or "Connection to FEMM lost" in str(e)
    if lost:
        return (f"a FEMM process ended unexpectedly during the run (crashed, out of memory or closed) – the results of "
                f"this run are lost. Run the analyses again; fewer FEMM instances (Solver tab) need less memory. "
                f"(Detail: {e})")
    return str(e)


class StudyWorker(QThread):
    """Runs the selected analyses in the background so the UI stays responsive."""

    progress = Signal(str)
    part_progress = Signal(str, int, int)  # analysis part, solutions done, solutions known (the Analyses tab)
    done = Signal(object, object)  # StudyResult, session (None if closed)
    failed = Signal(str)

    derived = None  # the evaluator of the session (set by the window): the results are evaluated in this thread

    def __init__(self, spec: RunSpec):
        super().__init__()
        self.spec = spec
        self.cancel = CancelToken()

    @property
    def stopped(self) -> bool:
        return self.cancel.cancelled

    def stop(self) -> None:
        self.cancel.cancel()

    def _event(self, e: Event) -> None:
        """The events of the engine as Qt signals (queued into the window thread)."""
        if isinstance(e, PartProgress):
            self.part_progress.emit(e.part, e.done, e.total)
        elif isinstance(e, Progress):
            self.progress.emit(e.text)

    def run(self) -> None:
        try:
            result, session = execute(self.spec, self._event, self.cancel)
        except Exception as e:  # noqa: BLE001 – report any FEMM/IPC failure to the UI
            self.failed.emit(femm_failure_text(e))
            return
        if self.derived is not None and not self.stopped:
            self.progress.emit("Evaluating the results …")
            self.derived.warm(self.spec.inputs, merge_results(self.spec.kept, result))
        self.done.emit(result, session)


class TaskWorker(QThread):
    """Runs ``job(progress)`` in the background (the simulation model's export: refining, inverting the flux maps,
    writing): ``progress(stage, share)`` → the ``progress`` signal, the result → ``done``, an error → ``failed``.
    :meth:`stop`: the job ends at its next progress report."""

    progress = Signal(str, object)  # stage, share 0 … 1 or None
    done = Signal(object)
    failed = Signal(str)

    class Stopped(Exception):
        pass

    def __init__(self, job):
        super().__init__()
        self.job = job
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _report(self, stage: str, share=None) -> None:
        if self._stop:
            raise TaskWorker.Stopped
        self.progress.emit(stage, share)

    def run(self) -> None:
        try:
            result = self.job(self._report)
        except TaskWorker.Stopped:
            self.failed.emit("")
            return
        except Exception as e:  # noqa: BLE001 – said in the window
            self.failed.emit(f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)
            return
        self.done.emit(result)


def field_view_of(name: str, views: list[str]) -> str | None:
    """The field view of the analysis a graph comes from – the losses: the iron loss density, the magnet losses: the
    magnet loss density … –, None where that analysis has no field results among ``views``."""
    n = name.lower()
    if n.startswith("demagnetisation"):
        order = [v for v in views if v.startswith(VIEW_DM)]
    elif n.startswith("magnet loss"):
        order = [VIEW_PM, VIEW_LOSS]
    elif n.startswith("sleeve"):
        order = [VIEW_SL, VIEW_LOSS]
    elif n.startswith("wedge"):
        order = [VIEW_WD, VIEW_LOSS]
    elif n.startswith(("losses", "iron loss")):
        order = [VIEW_LOSS, VIEW_ROTATION]
    elif n.startswith("rotation"):
        order = [VIEW_ROTATION]
    elif n.startswith(("thermal: temperatures at the operating point", "thermal: network")):
        order = [VIEW_TH]
    elif n.startswith("open circuit"):
        order = [VIEW_OC]
    elif n.startswith(("single position", "static")):
        order = [VIEW_STATIC]
    elif n.startswith(("flux map", "mtpa")) or "from the flux maps" in n:
        order = [VIEW_FM]
    elif n.startswith(("current angle sweep", "torque–speed", "torque-speed")):
        order = [VIEW_AS, VIEW_FM]
    elif n.startswith(("efficiency", "loss map")):
        order = [VIEW_LM]
    elif n.startswith(("mechanics", "von mises", "deformation", "centrifugal")):
        order = [VIEW_MECH, VIEW_MECH_FULL, VIEW_MECH_DEF]
    else:
        order = []
    return next((v for v in order if v in views), None)


def short_status(text: str) -> str:
    """The progress of a run for the status line: what is solved and its step ("Solving Rotation · 12/36 solutions
    (≈ 20 s left)") – the details of the step (currents, speeds …) are in the log under the analyses."""
    import re

    t = text.strip()
    if ": " not in t:
        return t
    label, rest = t.split(": ", 1)
    no = r"(?!(?:on|at|of|in|for|with)\b)"  # (a preposition starts the details)
    m = re.search(rf"(?:\b([A-Za-z]+) )?\b(\d+)\s*/\s*(\d+)(?:\s+{no}([A-Za-z]+(?: {no}[A-Za-z]+)*))?", rest)
    if m:  # "12/36 solutions", "5/5 slices solved" – or "transient 3/12" (the word before the counter)
        what = m.group(4)
        step = f"{m.group(2)}/{m.group(3)} {what}" if what else f"{m.group(1) or ''} {m.group(2)}/{m.group(3)}".strip()
    else:  # (a stage without a counter: its first words, without what it is at)
        step = re.split(r"\s+(?:at|for|with|of the|–)\s+|\s*\(", rest, maxsplit=1)[0].rstrip("…. ")
    left = re.search(r"≈\s*\d+\s*s left", rest)
    return ("Solving" if label == "Solving" else f"Solving {label}") + (f" · {step}" if step else "") + (f" ({left.group(0)})" if left else "")


def _clear_tabs(tabs: QTabWidget) -> None:
    """Remove every page and delete its widget (QTabWidget.clear() keeps them: maps with their figures)."""
    pages = [tabs.widget(i) for i in range(tabs.count())]
    tabs.clear()
    for w in pages:
        w.deleteLater()


def _canvas(parent: QWidget) -> tuple[Figure, FigureCanvasQTAgg, PlotArea]:
    fig = Figure(layout="constrained")
    canvas = LazyCanvas(fig)
    return fig, canvas, PlotArea(canvas, parent)


class _MapSlice:
    """Stands for the 2D flux map the graphs show: the map itself, or for EESM field maps the level
    chosen in the field-current combo box (resolved when a graph is drawn)."""

    def __init__(self, panel: ResultsPanel):
        self._panel = panel

    def __getattr__(self, name):
        fm = self._panel.study.fluxmap
        maps = getattr(fm, "maps", None)
        if maps is not None:
            fm = maps[max(0, min(self._panel.field_combo.currentIndex(), len(maps) - 1))]
        return getattr(fm, name)


def _compact(combo: QComboBox, chars: int) -> None:
    """A combo box whose width does not follow its longest entry (the popup still shows it in full): about ``chars``
    characters wide, growing with the room it gets."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(chars)
    fit_popup(combo)


def _labelled(text: str, box: QWidget) -> QWidget:
    """A label and its box as one item of a wrapping row."""
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(QLabel(text))
    h.addWidget(box)
    return w


def fit_popup(combo: QComboBox) -> None:
    """The popup list of a compact combo box wide enough for its longest entry (call after adding items)."""
    if combo.count():  # (the text, the icon and the scroll bar)
        icon = combo.iconSize().width() + 8 if any(not combo.itemIcon(k).isNull() for k in range(combo.count())) else 0
        combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + icon + 32)


class _LazyFigure:
    """A view whose figure is built when it is shown: a map out of sight (another sub-tab, another results tab) is not
    plotted again on every new result or setting – it is built, the same picture, the next time it is shown (the
    efficiency maps of a run: about 0.2 s less in the window thread)."""

    _stale = False

    def redraw(self) -> None:
        if not self.isVisible():
            self._stale = True
            return
        self._stale = False
        self._build()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._stale:
            self.redraw()


class _MapView(_LazyFigure, QWidget):
    """Contour plot of an efficiency map with a quantity selector (choice remembered per tab)."""

    def __init__(self, name: str, memory: dict, draw):
        super().__init__()
        self._name, self._memory, self._draw = name, memory, draw
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.fig, self.canvas, w = _canvas(self)
        # the choices wrap onto a further row in a narrow window (in one row they set the width of the results – and
        # squeezed the inputs beside them); each label stays with its box
        self.combo = Combo()
        self.combo.setToolTip("Quantity shown over the speed")
        self.combo.setFixedWidth(160)
        self.combo.setMaxVisibleItems(40)
        self.y_axis = Combo()
        for key, label in plots.MAP_Y_AXES:
            self.y_axis.addItem(label.split(" [")[0], key)
        self.y_axis.setToolTip("Ordinate of the map: torque, or the mechanical power P = T·ω")
        self.y_axis.setFixedWidth(110)
        self.y_axis.setCurrentIndex(max(0, self.y_axis.findData(self._memory.get("__y_axis", "torque"))))
        self.y_axis.currentIndexChanged.connect(self._y_changed)
        # the colour range of the efficiency: automatic per map, or one range for every map – comparable
        self.eta_box = QWidget()
        er = QHBoxLayout(self.eta_box)
        er.setContentsMargins(6, 0, 0, 0)
        er.setSpacing(8)
        self.eta_fixed = QCheckBox("η range")
        self.eta_fixed.setToolTip("Fixed colour range of the efficiency [%] for every efficiency map (comparable "
                                  "between machines and strategies); off: automatic per map. Steps of 0.5 % either "
                                  "way.")
        self.eta_lo, self.eta_hi = NumberSpin(), NumberSpin()
        for sp, val in ((self.eta_lo, 80.0), (self.eta_hi, 97.0)):
            sp.setDecimals(1)
            sp.setRange(0.0, 100.0)
            sp.setSingleStep(0.5)
            sp.setKeyboardTracking(False)
            sp.setFixedWidth(64)
            sp.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            sp.setValue(val)
        self.eta_hi.setSuffix(" %")
        self.eta_hi.setFixedWidth(74)
        rng = self._memory.get("__eta_range")
        if rng is not None:
            self.eta_lo.setValue(rng[0])
            self.eta_hi.setValue(rng[1])
        self.eta_fixed.setChecked(rng is not None)
        self.eta_fixed.toggled.connect(self._eta_changed)
        self.eta_lo.valueChanged.connect(self._eta_changed)
        self.eta_hi.valueChanged.connect(self._eta_changed)
        for wdg in (self.eta_fixed, self.eta_lo, self.eta_hi):
            er.addWidget(wdg)
        self.area = w
        w.add_right(self.combo, _labelled("over speed", self.y_axis), self.eta_box)
        v.addWidget(w, 1)
        self.combo.currentIndexChanged.connect(self._changed)

    def set_quantities(self, quantities: dict) -> None:
        self.combo.blockSignals(True)
        for key, (label, unit) in quantities.items():
            self.combo.addItem(f"{label} [{unit}]" if unit and unit != "-" else label, key)
        fit_popup(self.combo)
        self.combo.setCurrentIndex(max(0, self.combo.findData(self._memory.get(self._name, "eta"))))
        self.combo.blockSignals(False)
        self.redraw()

    def _changed(self) -> None:
        self._memory[self._name] = self.combo.currentData()
        self.redraw()

    def _y_changed(self) -> None:
        self._memory["__y_axis"] = self.y_axis.currentData()  # the same ordinate for every map tab
        self.redraw()

    def _eta_changed(self, *_) -> None:
        on = self.eta_fixed.isChecked()
        self.eta_lo.setEnabled(on)
        self.eta_hi.setEnabled(on)
        if on:  # the same range for every map tab
            self._memory["__eta_range"] = (self.eta_lo.value(), self.eta_hi.value())
        else:
            self._memory.pop("__eta_range", None)
        self.redraw()

    def draw_into(self, fig, key: str, y_axis: str) -> None:
        """Draw quantity ``key`` over speed and ``y_axis`` into ``fig`` (the efficiency in the chosen colour range)."""
        rng = self._memory.get("__eta_range") if key == "eta" else None
        self._draw(fig, key, y_axis, **({"eta_range": rng} if rng is not None else {}))

    def _build(self) -> None:
        key = self.combo.currentData() or "eta"
        self.eta_box.setVisible(key == "eta")
        rng = self._memory.get("__eta_range")  # (another tab may have changed it)
        with QSignalBlocker(self.eta_fixed), QSignalBlocker(self.eta_lo), QSignalBlocker(self.eta_hi):
            self.eta_fixed.setChecked(rng is not None)
            if rng is not None:
                self.eta_lo.setValue(rng[0])
                self.eta_hi.setValue(rng[1])
        self.eta_lo.setEnabled(rng is not None)
        self.eta_hi.setEnabled(rng is not None)
        self.fig.clear()
        self.draw_into(self.fig, key, self.y_axis.currentData() or "torque")
        title_case_figure(self.fig)
        self.canvas.draw_idle()


class _StayOpenMenu(QMenu):
    """A menu that does not close when a checkable entry is clicked (several entries in a row); with ``anchor`` it
    opens to the right of that widget (top aligned), else where Qt puts it."""

    anchor: QWidget | None = None

    def showEvent(self, event):
        super().showEvent(event)
        if self.anchor is not None:
            pos = self.anchor.mapToGlobal(self.anchor.rect().topRight())
            screen = self.anchor.screen().availableGeometry() if self.anchor.screen() is not None else None
            if screen is not None:  # keep it on the screen (else left of the button)
                if pos.x() + self.width() > screen.right():
                    pos.setX(self.anchor.mapToGlobal(self.anchor.rect().topLeft()).x() - self.width())
                pos.setY(min(pos.y(), screen.bottom() - self.height()))
            self.move(pos)

    def mouseReleaseEvent(self, event):
        action = self.activeAction()
        if action is not None and action.isEnabled() and action.isCheckable():
            action.trigger()
            return
        super().mouseReleaseEvent(event)


class _StackEditor(QObject):
    """The stacked plots of the load profile over time, edited on the figure itself: in the band above every plot, at
    its right end, a button "Signals ▾" with a menu of the quantities of the plot (any number ticked; the menu opens
    below it) and ✕; "+ Plot" in the toolbar of the figure adds an empty plot. The plots are laid out with room
    for these bands (:func:`torqueforge.loadprofile.plots.plot_profile_stack`, ``controls=True``); after every draw of
    the canvas the buttons move to their plot (:meth:`place`, ``axes``: the plots drawn). ``changed`` after every
    change."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.canvas: QWidget | None = None
        self.rows: list[list[str]] = []
        self.quantities: dict[str, tuple[str, str]] = {}
        self.axes: list = []  # the main axes of the plots drawn (one per row)
        self._bands: list[QWidget] = []  # the controls of every plot (on the canvas)
        self._buttons: list[QToolButton] = []
        self._removers: list[QToolButton] = []  # the ✕ of every plot
        self._shape = None
        self._visible = False
        self._add_action = None  # (+ Plot in the toolbar of the figure)
        self.add_btn = QPushButton("+ Plot")
        self.add_btn.setToolTip("Add an empty plot below the others (choose its signals with \"Signals ▾\")")
        self.add_btn.clicked.connect(self._add)

    def attach(self, canvas) -> None:
        """Put the controls on ``canvas`` (a matplotlib canvas: they follow its plots after every draw), + Plot in its
        toolbar (after its icons)."""
        self.canvas = canvas
        tb = canvas.parentWidget().findChild(PlotToolbar) if canvas.parentWidget() is not None else None
        if tb is not None:
            before = getattr(tb, "_message_action", None)
            self._add_action = tb.insertWidget(before, self.add_btn) if before is not None else tb.addWidget(self.add_btn)
        else:
            self.add_btn.setParent(canvas)
        self.add_btn.hide()
        canvas.mpl_connect("draw_event", lambda _e: self.place())
        for w in self._bands:
            w.setParent(canvas)

    def setVisible(self, on: bool) -> None:
        self._visible = bool(on)
        self.axes = []  # (the plots drawn next set them)
        self.place()

    def isVisible(self) -> bool:
        return self._visible

    def set_state(self, quantities: dict, rows: list[list[str]]) -> None:
        """The quantities that can be plotted and the plots (lists of keys); the buttons only rebuilt when they
        change."""
        self.quantities = quantities
        self.rows = [[k for k in row if k in quantities] for row in rows]
        shape = (tuple(quantities), len(self.rows))
        if shape != self._shape:
            self._shape = shape
            self._rebuild()
        self._sync()

    def _rebuild(self) -> None:
        from ..loadprofile import PROFILE_SERIES

        for w in self._bands:
            w.hide()  # (gone at once, deleted later)
            w.deleteLater()
        self._bands, self._buttons, self._removers = [], [], []
        own = [k for k in self.quantities if k in PROFILE_SERIES]
        mapq = [k for k in self.quantities if k not in PROFILE_SERIES]
        for i in range(len(self.rows)):
            band = QWidget(self.canvas)
            band.setAutoFillBackground(False)
            bl = QHBoxLayout(band)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(1)
            b = QToolButton()
            b.setText("Signals ▾")
            b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")  # (the ▾ in the text)
            menu = _StayOpenMenu(b)
            for title, keys in (("Load profile", own), ("Efficiency map along the profile", mapq)):
                if not keys:
                    continue
                menu.addSection(title)
                for k in keys:
                    label, unit = self.quantities[k]
                    a = menu.addAction(f"{label} [{unit}]" if unit not in ("", "-") else label)
                    a.setCheckable(True)
                    a.setData(k)
                    a.triggered.connect(lambda on, row=i, key=k: self._toggle(row, key, on))
            menu.addSeparator()
            rm = menu.addAction("Remove this plot")
            rm.triggered.connect(lambda _on=False, row=i: self._remove(row))
            b.setMenu(menu)
            bl.addWidget(b)
            self._buttons.append(b)
            x = QToolButton()
            x.setText("✕")
            x.setToolTip(f"Remove plot {i + 1}")
            x.setAutoRaise(True)
            x.clicked.connect(lambda _on=False, row=i: self._remove(row))
            bl.addWidget(x)
            self._removers.append(x)
            band.hide()  # (shown on its plot by place())
            self._bands.append(band)

    def _sync(self) -> None:
        for i, (b, row) in enumerate(zip(self._buttons, self.rows, strict=True)):
            names = [self.quantities[k][0] for k in row]
            b.setToolTip(f"Plot {i + 1}: {', '.join(names) if names else 'no signal yet'}\nChoose the signals of this "
                         "plot (tick several to compare them; a second unit uses the right axis)")
            for a in b.menu().actions():
                if a.isCheckable():
                    a.setChecked(a.data() in row)
            b.menu().actions()[-1].setEnabled(len(self.rows) > 1)
        for x in self._removers:
            x.setVisible(len(self.rows) > 1)  # one plot stays
        for band in self._bands:
            band.adjustSize()
        self.place()

    def place(self) -> None:
        """Move the controls of every plot to the right end of the band above it (they and + Plot hidden while the
        plots of the profile are not shown)."""
        canvas = self.canvas
        shown = self._visible and canvas is not None and len(self.axes) == len(self._bands) > 0
        self._show_add(shown)
        if not shown:
            for w in self._bands:
                w.hide()
            return
        fh = float(canvas.figure.bbox.height) or 1.0
        sx, sy = canvas.width() / (float(canvas.figure.bbox.width) or 1.0), canvas.height() / fh
        for band, ax in zip(self._bands, self.axes, strict=True):
            bb = ax.get_window_extent()  # (display pixels, from the bottom)
            band.adjustSize()
            x = int(round(bb.x1 * sx)) - band.width()
            y = int(round((fh - bb.y1) * sy)) - band.height() - 1
            band.move(max(0, x), max(0, y))
            band.show()
            band.raise_()

    def _show_add(self, on: bool) -> None:
        if self._add_action is not None:
            self._add_action.setVisible(on)
        else:
            self.add_btn.setVisible(on)

    def _toggle(self, row: int, key: str, on: bool) -> None:
        r = self.rows[row]
        if on and key not in r:
            r.append(key)
        elif not on and key in r:
            r.remove(key)
        self._sync()
        self.changed.emit()

    def _add(self) -> None:
        """An empty plot below the others (its signals chosen with its button)."""
        self.rows.append([])
        self._shape = None
        self.set_state(self.quantities, self.rows)
        self.changed.emit()

    def _remove(self, row: int) -> None:
        if len(self.rows) > 1:
            del self.rows[row]
            self._shape = None
            self.set_state(self.quantities, self.rows)
            self.changed.emit()


class _CompareView(_MapView):
    """Difference of one quantity between two operating strategies (A − B)."""

    def __init__(self, maps: dict, memory: dict):
        self._maps = maps
        super().__init__("Comparison", memory, self._plot)
        keys = list(maps)
        self.a, self.b = Combo(), Combo()
        for box, default in ((self.a, "me" if "me" in maps else keys[0]), (self.b, "mtpa" if "mtpa" in maps else keys[-1])):
            for k, em in maps.items():
                box.addItem(em.label, k)
            box.setCurrentIndex(max(0, box.findData(default)))
            box.currentIndexChanged.connect(lambda _i: self.redraw())
        # A and B in a row of their own below the quantity: in its row they made the page (and with it the results
        # beside the inputs) wider than the window
        ab = FlowLayout()
        for text, box in (("A", self.a), ("minus B", self.b)):
            box.setFixedWidth(200)
            ab.addWidget(_labelled(text, box))
        self.area.options.addLayout(ab)
        self.set_quantities(next(iter(maps.values())).quantities())

    def _plot(self, fig, key, y_axis="torque") -> None:
        if not hasattr(self, "a"):
            return
        plots.plot_efficiency_difference(fig, self._maps[self.a.currentData()], self._maps[self.b.currentData()], key,
                                         y_axis)


class _LossMapView(_LazyFigure, QWidget):
    """Iron (and magnet) losses over the current plane at a selectable speed."""

    def __init__(self, lm, core, magnet=None, sleeve=None, wedge=None):
        super().__init__()
        self._lm, self._core, self._magnet, self._sleeve, self._wedge = lm, core, magnet, sleeve, wedge
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.speed = Combo()
        for n in (500, 1000, 2000, 3000, 5000, 8000, 10000, 15000, 20000):
            self.speed.addItem(f"{n} rpm", float(n))
        self.speed.setCurrentIndex(1)
        self.speed.setFixedWidth(120)
        self.speed.currentIndexChanged.connect(lambda _i: self.redraw())
        self.fig, self.canvas, w = _canvas(self)
        w.add_right(_labelled("Speed", self.speed))
        v.addWidget(w, 1)
        self.redraw()

    def _build(self) -> None:
        self.fig.clear()
        plots.plot_loss_map(self.fig, self._lm, self._core, self.speed.currentData(), self._magnet, self._sleeve,
                            self._wedge)
        title_case_figure(self.fig)
        self.canvas.draw_idle()


class ResultsPanel(QWidget):
    status_changed = Signal(str, str)  # every message of the status line and its kind (the log of the Analyses tab)
    run_requested = Signal()
    stop_requested = Signal()
    cleared = Signal()  # the results were forgotten: the main window fills in the machine constants of the inputs
    gamma_requested = Signal(float)  # "Set γ to operating point": the MTPA current angle of the shown sweep
    reset_requested = Signal()  # "Reset Settings" of the stale overlay: the inputs of the results shown

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.study: StudyResult | None = None
        self.type_id: str | None = None
        self.losses: IronLossResult | None = None
        self.torque_speed: TorqueSpeedResult | None = None
        self.loss_note = ""
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 12, 20, 20)
        v.setSpacing(10)
        self.run_btn = QPushButton("Run")
        self.run_btn.setToolTip("Run the ticked analyses")
        self.run_btn.setObjectName("run")
        self.run_btn.clicked.connect(self.run_requested)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("top")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested)
        self.status = StatusLine("Choose the analyses in the Analyses tab, then press Run.")
        theme.set_kind(self.status, "idle")
        self.status_spinner = LabelSpinner(self.status)  # (turns while a run reports its progress)
        self.export_btn = QPushButton("Export CSV…", self)
        self.export_btn.setToolTip("Save the table and the raw data of every analysis as CSV files into a folder "
                                   "(',' and '.', for MATLAB, Python, …; export_info.txt says what each file holds)")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export)
        self.xlsx_btn = QPushButton("Export Excel…", self)
        self.xlsx_btn.setToolTip("Save the same tables as one Excel workbook (.xlsx), a sheet per table: numbers stay "
                                 "numbers in every language setting of Excel")
        self.xlsx_btn.setEnabled(False)
        self.xlsx_btn.clicked.connect(self._export_xlsx)
        self.fig_btn = QPushButton("Export Figure…", self)
        self.fig_btn.setToolTip("Save the graph, field plot or efficiency map shown now (PNG, SVG or PDF)")
        self.fig_btn.setEnabled(False)
        self.fig_btn.clicked.connect(self._export_figure)
        self.all_btn = QPushButton("Export All Plots…", self)
        self.all_btn.setToolTip("Save every graph, every quantity of every efficiency map, the loss map and the "
                                "field plot shown as PNG files into a folder")
        self.all_btn.setEnabled(False)
        self.all_btn.clicked.connect(self._export_all)
        self.open_btn = QPushButton("Open .fem Folder", self)
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_folder)
        self.export_menu_btn = export_menu([
            (self.export_btn, "Tables as CSV…"), (self.xlsx_btn, "Tables as Excel Workbook…"),
            (self.fig_btn, "Figure Shown…"), (self.all_btn, "All Plots…"), (self.open_btn, "Open .fem Folder")])
        top_row(self.run_btn, self.stop_btn, self.status, self.export_menu_btn, v)
        # background work after a run (the simulation model: inverting the flux maps …): spinner and progress
        self.busy_row = QWidget()
        busy = QHBoxLayout(self.busy_row)
        busy.setContentsMargins(0, 0, 0, 0)
        self.busy_spinner = Spinner(18)
        self.busy_label = QLabel()
        self.busy_bar = QProgressBar()
        self.busy_bar.setMaximumHeight(14)
        self.busy_bar.setMaximumWidth(260)
        self.busy_bar.setTextVisible(True)
        busy.addWidget(self.busy_spinner)
        busy.addWidget(self.busy_label)
        busy.addWidget(self.busy_bar)
        busy.addStretch(1)
        self.busy_row.setVisible(False)
        v.addWidget(self.busy_row)
        # stored results left out because an input or a setting of theirs changed (core.stale_notice): over the table
        # (the status line says it too, until a newer status replaces it)
        self.stale_label = QLabel()
        self.stale_label.setWordWrap(True)
        theme.set_kind(self.stale_label, "warn")
        self.stale_label.setVisible(False)
        self.stale_parts: list[str] = []  # FEMM results (names), set by the main window
        self.stale_reason = ""  # why they are stale where it is known (HESM maps of earlier versions)
        self.derived_stale: list[str] = []  # derived results (STALE_EFFMAPS, STALE_CYCLE), set with set_derived

        # Data Table and Fields, then – after a line – the tabs per study
        self.tabs = ResultTabs()
        self.tabs.setObjectName("resultViews")
        self.tabs.add(self._build_table(), "Data Table", "table")
        # the graphs in tabs by analysis (GRAPH_TABS): one graph page (list, options, figure), moved into the tab shown
        self._graph_page = self._build_graphs()
        self._graph_tabs: dict[str, int] = {}
        self._graph_holders: dict[str, QWidget] = {}  # graph category -> the page the graph page moves into
        self._graph_cat = "single"
        self._graph_choice: dict[str, str] = {}  # graph last shown per tab

        def graph_tab(cat: str, title: str) -> None:
            holder = QWidget()
            QVBoxLayout(holder).setContentsMargins(0, 0, 0, 0)
            i = self.tabs.add(holder, title, TAB_BADGE.get(cat, cat))
            self.tabs.setTabVisible(i, False)
            self._graph_tabs[cat] = i
            self._graph_holders[cat] = holder

        # the field page (choices and the field plot): every field view, also those of the demagnetisation cases
        self._field_page = self._build_field()
        field_holder = QWidget()
        QVBoxLayout(field_holder).setContentsMargins(0, 0, 0, 0)
        field_holder.layout().addWidget(self._field_page)
        self._field_index = self.tabs.add(field_holder, "Fields", "fields")
        graph_tab("single", GRAPH_TABS["single"])
        graph_tab("fluxmap", GRAPH_TABS["fluxmap"])
        graph_tab("torque_speed", GRAPH_TABS["torque_speed"])
        self.eff_tabs = QTabWidget()  # one sub-tab per operating strategy, comparison, loss map
        self.eff_tabs.currentChanged.connect(self._redraw_theme_stale)  # (a theme change: redrawn when shown)
        eff_page = QWidget()
        eff_page.setObjectName("innerTabs")
        ev = QVBoxLayout(eff_page)
        ev.setContentsMargins(0, 0, 0, 0)
        self.eff_profile_check = QCheckBox("Load profile")
        self.eff_profile_check.setToolTip("Draw the operating points of the load profile (Operating Point tab) on the "
                                          "efficiency maps; demands above the torque limit are marked ×")
        self.eff_profile_check.toggled.connect(lambda _on: self._redraw_maps())
        self.eff_profile_check.setVisible(False)
        corner = QWidget()  # top right, by the tabs
        ch = QHBoxLayout(corner)
        ch.setContentsMargins(0, 6, 14, 6)
        ch.addWidget(self.eff_profile_check)
        self.eff_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        ev.addWidget(self.eff_tabs, 1)
        self._eff_index = self.tabs.add(eff_page, "Efficiency", "effmap")
        self.tabs.setTabVisible(self._eff_index, False)
        graph_tab("load_profile", GRAPH_TABS["load_profile"])
        self._graphs_index = self._graph_tabs["single"]  # (the tab of the graphs of a single operating point)
        # demagnetisation (check and critical current): its graphs in a tab of their own; the cases are sections of the
        # table, their field views are in Field
        demag_holder = QWidget()
        QVBoxLayout(demag_holder).setContentsMargins(0, 0, 0, 0)
        self._graph_holders["demag"] = demag_holder
        self._views_all: list[str] = []  # every field view
        self._view_choice: dict[bool, str] = {}  # the view last shown in Field
        self._demag_quantity = "demag_ratio"  # quantity of the demagnetisation views (the utilisation by default)
        self._demag_views: dict[str, str] = {}  # demagnetisation view -> its load case (_case_key)
        self._demag_index = self.tabs.add(demag_holder, DEMAG_TAB, "demag")
        self.tabs.setTabVisible(self._demag_index, False)
        graph_tab("mechanics", GRAPH_TABS["mechanics"])  # (centrifugal stresses: last, as the field views)
        graph_tab("thermal", GRAPH_TABS["thermal"])  # temperatures (evaluated live from the losses)
        graph_tab("simmodel", GRAPH_TABS["simmodel"])  # the tables of the Simulink models
        self.tabs.currentChanged.connect(self._on_tab_changed)
        # results of earlier inputs that stay shown: their tabs greyed, with Reset Settings / Run Simulation
        self.stale_tabs: set[str] = set()  # tab keys (tab_key; "all": every tab)
        self.stale_overlay = StaleOverlay()
        self.stale_overlay.reset_requested.connect(self.reset_requested)
        self.stale_overlay.run_requested.connect(self.run_requested)
        self.tabs.currentChanged.connect(lambda _i: self._place_overlay())
        self._eff_choice: dict[str, str] = {}  # chosen quantity per sub-tab
        v.addWidget(tab_card(self.tabs), 1)

    # ------------------------------------------------------------------ layout
    def _build_table(self) -> QWidget:
        # one section at a time, chosen as the field views: every section with the symbol of its analysis
        self.section_combo = Combo()
        self.section_combo.setIconSize(QSize(20, 20))
        self.section_combo.setToolTip("Section of the results table: the model, the machine constants and one "
                                      "section per analysis (All Sections: everything in one list)")
        self.section_combo.currentIndexChanged.connect(lambda _i: self._show_section())
        self._table_rows: list[tuple[str, str, str, str]] = []
        self._section_choice = title_case(MACHINE_SECTION)  # remembered over refills
        self.table, self.table_notes = ResultTable(), notes_label()
        return table_page(self.section_combo, self.table, self.table_notes, above=(self.stale_label,))

    def _build_graphs(self) -> QWidget:
        page = QWidget()
        split = QHBoxLayout(page)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(0)
        self.graph_list = GraphList()
        self.graph_list.currentRowChanged.connect(self._draw_graph)
        split.addWidget(self.graph_list)
        self.graph_fig, self.graph_canvas, w = _canvas(self)
        self.graph_area = w
        split.addWidget(w, 1)
        rv = w.options
        # EESM: which field current level the 2D flux-map graphs show
        self.field_row = QWidget()
        fr = QHBoxLayout(self.field_row)
        fr.setContentsMargins(4, 0, 0, 0)
        fr.addWidget(QLabel("Field current"))
        self.field_combo = Combo()
        self.field_combo.setMinimumWidth(130)
        self.field_combo.setToolTip("Field current of the flux maps shown")
        self.field_combo.currentIndexChanged.connect(lambda _i: self._draw_graph(self.graph_list.currentRow()))
        fr.addWidget(self.field_combo)
        fr.addStretch(1)
        self.field_row.setVisible(False)
        rv.addWidget(self.field_row)
        # current angle sweep: take its MTPA angle as the current angle of the operating point
        self.gamma_row = QWidget()
        gr = QHBoxLayout(self.gamma_row)
        gr.setContentsMargins(4, 0, 0, 0)
        self.gamma_btn = QPushButton()
        self.gamma_btn.setToolTip("Use the MTPA current angle of this sweep (at Î_max) as the current angle γ of the "
                                  "operating point and open the Operating Point tab.")
        self.gamma_btn.clicked.connect(lambda: self._mtpa_gamma is not None
                                       and self.gamma_requested.emit(self._mtpa_gamma))
        gr.addWidget(self.gamma_btn)
        gr.addStretch(1)
        self.gamma_row.setVisible(False)
        # torque–speed: the electrical limit (voltage and current) as dashed lines
        self.limit_row = QWidget()
        lr = QHBoxLayout(self.limit_row)
        lr.setContentsMargins(4, 0, 0, 0)
        self.limit_check = QCheckBox("Electrical limit")
        self.limit_check.setToolTip("Dashed: the limit set by voltage and current alone: the torque at Î_max up to the "
                                    "corner speed, then the apparent power 3/2·Û·Î_max of the phase windings as "
                                    "mechanical power (cos φ = 1, no losses) – Û the voltage limit of a phase winding "
                                    "(U_dc/√3 in star, U_dc in delta), Î_max the maximum phase current (peak, Drive "
                                    "Limits).")
        self.limit_check.toggled.connect(lambda _on: self._draw_graph(self.graph_list.currentRow()))
        lr.setSpacing(18)
        lr.addWidget(self.limit_check)
        self.ts_profile_check = QCheckBox("Load profile")
        self.ts_profile_check.setToolTip("Draw the operating points of the load profile (Operating Point tab); braking "
                                         "points below the axis with the motor curve mirrored")
        self.ts_profile_check.toggled.connect(lambda _on: self._draw_graph(self.graph_list.currentRow()))
        lr.addWidget(self.ts_profile_check)
        lr.addStretch(1)
        self.limit_row.setVisible(False)
        rv.addWidget(self.limit_row)
        # total loss breakdown: the iron losses by region or by mechanism
        self.iron_row = QWidget()
        ir = QHBoxLayout(self.iron_row)
        ir.setContentsMargins(4, 0, 0, 0)
        ir.addWidget(QLabel("Iron losses by"))
        iron = look.Segments((("region", "Region", "Stator teeth, stator yoke, rotor"),
                              ("mechanism", "Mechanism", "Hysteresis, eddy current, excess losses")))
        self.iron_region_btn, self.iron_mech_btn = iron.buttons["region"], iron.buttons["mechanism"]
        self.iron_mech_btn.toggled.connect(lambda _on: self._draw_graph(self.graph_list.currentRow()))
        ir.addWidget(iron)
        ir.addStretch(1)
        self.iron_row.setVisible(False)
        rv.addWidget(self.iron_row)
        # simulation model: field level of the maps, level of the inverse flux grid, rotor position of the tables
        self.sim_row = QWidget()
        sr = FlowLayout(self.sim_row)
        sr.setContentsMargins(4, 0, 0, 0)
        self.sim_level_combo, self.sim_flux_combo, self.sim_pos_combo = Combo(), Combo(), Combo()
        self.sim_level_combo.setToolTip("Field level of the maps (the field current of a level of the analysis)")
        self.sim_flux_combo.setToolTip("Level of the third axis of the inverse flux grid (ψ_f, or z_3 of the principal "
                                       "axes): the inverse maps over the other two at this level")
        self.sim_pos_combo.setToolTip("Rotor position of the tables of the spatial-harmonics models, or the mean over "
                                      "the period (the tables of the fundamental models)")
        self._sim_items = {}
        for label, combo, key in (("Field current", self.sim_level_combo, "sim_level"),
                                  ("Flux level", self.sim_flux_combo, "sim_flux"),
                                  ("Rotor position", self.sim_pos_combo, "sim_pos")):
            _compact(combo, 16)
            combo.currentIndexChanged.connect(lambda _i: self._draw_graph(self.graph_list.currentRow()))
            item = _labelled(label, combo)
            self._sim_items[key] = item
            sr.addWidget(item)
        self.sim_row.setVisible(False)
        rv.addWidget(self.sim_row)
        # the load profile over time: stacked plots of any quantities
        self.stack_editor = _StackEditor()
        self.stack_editor.changed.connect(self._on_stack_edited)
        self.stack_editor.setVisible(False)  # on the figure (attached below)
        self._stack_rows: list[list[str]] | None = None  # None: the default plots of the profile
        self._mtpa_gamma: float | None = None
        self._graph_gamma: dict[str, callable] = {}  # graph name -> its MTPA angle γ [°]
        rv.addWidget(self.gamma_row)
        # colour range of contour maps (demagnetisation maps): as the colour bar of the field views (added below the
        # plot)
        self.crange_row = QWidget()
        cr = QHBoxLayout(self.crange_row)
        cr.setContentsMargins(4, 0, 4, 2)
        self.crange_min, self.crange_max = NumberSpin(), NumberSpin()
        for sp in (self.crange_min, self.crange_max):
            sp.setDecimals(3)
            sp.setRange(-1e12, 1e12)
            sp.setKeyboardTracking(False)
            sp.setMinimumWidth(95)
            sp.valueChanged.connect(self._crange_spin)
        self.crange_min.setToolTip("Lower colour limit (values below: first colour)")
        self.crange_max.setToolTip("Upper colour limit (values above: the end colour)")
        self.crange_bar = RangeBar()
        self.crange_bar.changed.connect(self._crange_bar_changed)
        self._crange_timer = QTimer(self, singleShot=True, interval=250)  # redraw once the handle rests
        self._crange_timer.timeout.connect(self._redraw_graph)
        self.crange_bar.released.connect(self._redraw_graph)
        self.crange_unit = QLabel()
        crange_auto = QPushButton("Auto")
        crange_auto.setToolTip("Reset the colour range to the automatic limits")
        crange_auto.clicked.connect(self._crange_auto)
        for w in (self.crange_min, self.crange_bar, self.crange_max, self.crange_unit, crange_auto):
            cr.addWidget(w, 1 if w is self.crange_bar else 0)
        self.crange_row.setVisible(False)
        self._graph_limits: dict[str, tuple[float, float]] = {}  # graph name -> user colour range
        self._crange_info: dict | None = None  # colour range data of the graph shown

        # "2D Fields", "3D Fields": to the field of the analysis the graph comes from (where it has one)
        self.show_field_btn = QPushButton("2D Fields")
        self.show_field_btn.clicked.connect(lambda: self._field_target and self.show_field_view(self._field_target))
        self._field_target: str | None = None
        # the same field view on the 3D model (only where a 3D view is offered, set_field3d)
        self.show_field3d_btn = QPushButton("3D Fields")
        self.show_field3d_btn.clicked.connect(
            lambda: self._field_target and self.show_field_view(self._field_target, three_d=True))
        self.graph_area.add_right(self.show_field_btn, self.show_field3d_btn)
        for b in (self.show_field_btn, self.show_field3d_btn):
            b.setVisible(False)
        self.stack_editor.attach(self.graph_canvas)  # the plots of the load profile over time: their menus on them
        self.graph_area.layout().addWidget(self.crange_row)  # below the plot, as the colour bar of the field views
        self._graphs: list[tuple[str, callable]] = []  # the graphs of the tab shown
        self._graphs_all: list[tuple[str, callable]] = []  # every graph (Export All Plots)
        self._graph_opts: dict[str, set] = {}  # graph name -> option rows it uses ("field", "quantity")
        self.effmaps: dict = {}
        self.profile = self.profile_result = None  # load profile and the losses along it
        self._derived_shown: tuple | None = None  # (study, losses, torque–speed, effmaps, mech …) last drawn
        self.derived_shown: dict | None = None  # the derived results on show (engine.derived.Evaluator.evaluate)
        self.field_resistance: float | None = None  # R_f of the EESM field winding (set by the main window)
        self.sim_mirror = True  # simulation model: i_q < 0 mirrored (set by the main window)
        self.sim_refine = (4, 4)  # simulation model: subdivisions of the current / position intervals (main window)
        self.sim_tables: dict | None = None  # the tables of the simulation model shown (with the inverse ones once
        self._sim_src = None  # written) and the maps they come from
        self.machine: dict | None = None  # resistances, masses, inertia (set by the main window)
        self.rotor_periodic = True  # display: rotor of a sector model kept inside the sector
        return page

    def _build_field(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        choices = QWidget()  # the choices (wrap on a narrow window), the animation in a row below
        ctrl = FlowLayout(choices, spacing=10)
        ctrl.setContentsMargins(14, 10, 14, 0)
        self.anim_row = QWidget()
        anim = QHBoxLayout(self.anim_row)
        anim.setContentsMargins(14, 8, 14, 0)
        anim.setSpacing(12)
        # 2D | 3D: the field on the cross-section or on the 3D model (offered where a 3D view is set, set_field3d) –
        # the same choices above drive both
        self.dim_choice = look.Segments((
            ("2d", "2D", "The field on the cross-section"),
            ("3d", "3D", "The field on the 3D model: the cross-section's field along the active length (the "
                         "temperatures of the thermal model also in the end windings, housing, end caps, bearings "
                         "and coolant); opacity, cuts and the exploded view as in the 3D Model view")))
        self.dim_group, self.dim_buttons = self.dim_choice.group, list(self.dim_choice.buttons.values())
        self.dim_choice.setVisible(False)
        ctrl.addWidget(self.dim_choice)
        self.dim_group.idToggled.connect(lambda _i, on: on and self._on_dim_changed())
        self.view_combo = Combo()
        self.view_combo.setIconSize(QSize(20, 20))
        self.view_combo.setFixedWidth(196)
        self.view_combo.currentTextChanged.connect(lambda _: self._draw_field_view())
        ctrl.addWidget(self.view_combo)
        self.quantity_combo = Combo()
        self.quantity_combo.setFixedWidth(142)
        for key, (text, *_rest) in QUANTITIES.items():
            self.quantity_combo.addItem(text, key)
        self.quantity_combo.setToolTip("Field quantity of the magnetic solution: flux density, field strength "
                                       "H (in the magnets including the coercive field), vector potential A_z "
                                       "(its contours are the flux lines) or current density J_z (coils); for a "
                                       "rotation also |B| averaged over one electrical period and its largest value "
                                       "(per element, the rotor elements in the rotor frame; not animated)")
        self.quantity_combo.currentIndexChanged.connect(self._quantity_changed)
        ctrl.addWidget(self.quantity_combo)
        # the solution of a map analysis (flux map, current angle sweep, loss map, demagnetisation) – the fields of
        # its characteristic points, kept while it ran
        self.point_combo = Combo()
        self.point_combo.setToolTip("Solution of the analysis whose field is shown: no load, the largest torque up to "
                                    "the maximum current Î_max (and of the whole map), the strongest field weakening – or "
                                    "the load cases of the demagnetisation check. Kept while the analysis ran (no "
                                    "extra solution); a loss map point also has |B| averaged over its period and its "
                                    "largest value.")
        self.point_combo.setFixedWidth(230)
        self.point_combo.currentIndexChanged.connect(self._point_changed)
        self.point_combo.setVisible(False)
        self._point_choice: dict[str, int] = {}  # view -> point last shown
        ctrl.addWidget(self.point_combo)
        # a skewed rotor: the slice whose field is shown (every field view of the magnetic solutions)
        self.slice_combo = Combo()
        self.slice_combo.setToolTip("Skewed rotor: the axial slice whose field is shown – each slice is the 2D model "
                                    "with its rotor turned by its skew angle (the machine quantities are the means "
                                    "over the slices)")
        self.slice_combo.currentIndexChanged.connect(self._slice_changed)
        self.slice_combo.setVisible(False)
        self._slice_choice: int | None = None  # slice last chosen (None: the middle one)
        ctrl.addWidget(self.slice_combo)
        self.play_btn = QPushButton("Animate")
        look.set_icon(self.play_btn, "play")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(self._toggle_play)
        anim.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        # dragging: the field (slow to draw) follows once the handle rests briefly or is released; the position
        # label follows at once. Keys, clicks and the animation draw immediately.
        self._slider_timer = QTimer(self, singleShot=True, interval=150)
        self._slider_timer.timeout.connect(lambda: self._show_position(self.slider.value()))
        self.slider.valueChanged.connect(self._on_slider)
        self.slider.sliderReleased.connect(self._slider_timer.timeout.emit)
        anim.addWidget(self.slider, 1)
        self.pos_label = QLabel()
        self.pos_label.setMinimumWidth(150)
        self.pos_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        anim.addWidget(self.pos_label)

        self.extent_choice = look.Segments((
            ("section", "Section", "The modelled section of the machine (what FEMM solved)"),
            ("full", "Full Machine", "The whole machine: the solved section repeated around the axis with the symmetry of "
                                     "the model (anti-periodic: every other copy with the opposite sign) – no extra "
                                     "solution; the animation turns the whole rotor")))
        self.extent_group = self.extent_choice.group
        self.extent_buttons = list(self.extent_choice.buttons.values())
        ctrl.addWidget(self.extent_choice)
        self.extent_group.idToggled.connect(lambda _i, on: on and self._on_extent_changed())
        self.outline_check = QCheckBox("Outlines")
        self.outline_check.setChecked(True)
        self.outline_check.setToolTip("Draw the borders of all geometry regions on top of the field")
        self.outline_check.toggled.connect(lambda _: self._draw_field_view())
        ctrl.addStretch(1)
        ctrl.addWidget(self.outline_check)
        self.view_button = None  # the "View" menu of the 3D field view (set_field3d)
        self._field_ctrl, self._field_layout = ctrl, v
        v.addWidget(choices)
        v.addWidget(self.anim_row)
        self._field3d = None  # (widget, draw) of the 3D field view, see set_field3d
        self.field_view = FieldView(self)
        self.field_fig, self.field_canvas = self.field_view.fig, self.field_view.canvas
        self.field_stack = QStackedWidget()
        self.field_stack.addWidget(self.field_view)
        v.addWidget(self.field_stack, 1)
        # animation: the next frame is due 40 ms after the previous one has been drawn (the canvas renders a frame in
        # a worker thread, the interface stays responsive meanwhile); while the field is not shown (another tab) it
        # pauses and goes on when the field is shown again
        self._timer = QTimer(self, singleShot=True, interval=40)
        self._timer.timeout.connect(self._animation_step)
        self.field_canvas.mpl_connect("draw_event", lambda _e: self.play_btn.isChecked() and self._timer.start())
        self.field_view.installEventFilter(self)
        return w

    # ------------------------------------------------------------------ 2D / 3D field view
    def set_field3d(self, widget: QWidget, draw) -> None:
        """Offer the field views on the 3D model: ``widget`` is shown instead of the cross-section with *3D*;
        ``draw(fd, message, context)`` colours it by the field ``fd`` (a :class:`FieldData`, None: ``message``
        instead); ``context``: the view, the skew offset of the shown slice, the extent and outline switches."""
        self._field3d = (widget, draw)
        self.field_stack.addWidget(widget)
        widget.installEventFilter(self)
        self.dim_choice.setVisible(True)
        button = getattr(widget, "view_button", None)
        if button is not None:  # the "View" menu of the 3D view: in the row of the choices
            self.view_button = button
            self._field_ctrl.addWidget(button)
            button.setVisible(False)

    def field3d_on(self) -> bool:
        """The field views show the 3D model."""
        return self._field3d is not None and self.dim_group.checkedId() == 1

    def set_field3d_on(self, on: bool) -> None:
        if self._field3d is not None:
            self.dim_buttons[1 if on else 0].setChecked(True)

    def _on_dim_changed(self) -> None:
        on = self.field3d_on()
        self.field_stack.setCurrentWidget(self._field3d[0] if on else self.field_view)
        self.field_view.data = None  # (drawn again when shown)
        # the 3D view: extent and outlines in its "View" menu, the animation below the model
        self._field_layout.removeWidget(self.anim_row)
        self._field_layout.insertWidget(2 if on else 1, self.anim_row)
        self.anim_row.layout().setContentsMargins(14, 4 if on else 8, 14, 8 if on else 0)
        self.play_btn.setObjectName("playRound" if on else "")
        self.play_btn.setFixedWidth(32) if on else self.play_btn.setFixedWidth(96)
        self.play_btn.style().unpolish(self.play_btn)
        self.play_btn.style().polish(self.play_btn)
        self._sync_play()
        if self.view_button is not None:
            self.view_button.setVisible(on)
            self.outline_check.setVisible(not on)
        self._draw_field_view()

    def _sync_play(self) -> None:
        """The button of the animation: "Animate" / "Pause" with its icon; a round one below the 3D model."""
        on, round_ = self.play_btn.isChecked(), self.field3d_on()
        text = "Pause" if on else "Animate"
        self.play_btn.setText("" if round_ else text)
        self.play_btn.setToolTip(text if round_ else "")
        look.set_icon(self.play_btn, "pause" if on else "play", "accent_text" if round_ else "text")

    def _field_context(self) -> dict:
        offs = self._skew_offsets()
        return {"view": self.view_combo.currentText(), "slice_offset": self._slice_offset() if offs else 0.0,
                "slice_note": self._slice_note(), "full": self.field_full(), "outlines": self.outline_check.isChecked()}

    def _show_fd(self, fd: FieldData) -> None:
        """Show a field: on the cross-section, or on the 3D model (3D)."""
        if not self.field3d_on():
            self.field_view.show(fd)
            return
        self._field3d[1](fd, "", self._field_context())
        if self.play_btn.isChecked():  # (the 3D frame is drawn: the next one is due)
            self._timer.start()

    def _show_none(self, message: str = "") -> None:
        """No field: ``message`` instead (on the cross-section and on the 3D model)."""
        self.field_view.show_empty(message)
        if self._field3d is not None:
            self._field3d[1](None, message, self._field_context())

    def field3d_limits(self, fd: FieldData) -> tuple[float, float]:
        """The colour limits of a field as the cross-section shows them (the user's limits of that quantity, else
        the automatic ones)."""
        return self.field_view._limits.get(fd.key, self.field_view._auto_range(fd))

    def field_full(self) -> bool:
        """Fields of the whole machine (the solved section repeated around the axis)?"""
        return self.extent_group.checkedId() == 1

    def set_field_full(self, on: bool) -> None:
        self.extent_buttons[1 if on else 0].setChecked(True)

    def _on_extent_changed(self) -> None:
        self.field_view.data = None  # another mesh: rebuild
        self._draw_field_view()

    def _full(self) -> bool:
        """The field drawn for the whole machine (the switch, and the model is a section)."""
        sym = getattr(getattr(self.study, "model", None), "symmetry", None)
        # (the 3D model: always the field of the whole machine – its rotor turns as a whole; Section / Full Machine
        # then chooses the sectors drawn)
        return (self.field_full() or self.field3d_on()) and sym is not None and sym.kind != "full"

    def _animation_step(self) -> None:
        if not self.field_stack.currentWidget().isVisible():  # hidden: no frame (resumed by the show event)
            return
        if self.window().isMinimized():  # (the field stays "visible" in a minimised window: no frames, only a check
            # once a second whether it is restored)
            if self.play_btn.isChecked():
                QTimer.singleShot(1000, self._animation_step)
            return
        self.slider.setValue((self.slider.value() + 1) % (self.slider.maximum() + 1))

    def eventFilter(self, obj, event) -> bool:
        if obj is self.field_stack.currentWidget() and event.type() == QEvent.Type.Show and self.play_btn.isChecked():
            self._timer.start()  # the field is shown again: the animation goes on
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ state
    def set_busy(self, text: str | None, share: float | None = None) -> None:
        """The busy row under the status: ``text`` with the turning spinner and a progress bar (``share`` 0 … 1, None:
        running without a known share); ``text`` None hides it."""
        if text is None:
            self.busy_row.setVisible(False)
            return
        self.busy_label.setText(text)
        if share is None:
            self.busy_bar.setRange(0, 0)  # (Qt's own running bar)
        else:
            self.busy_bar.setRange(0, 1000)
            self.busy_bar.setValue(round(1000 * min(max(float(share), 0.0), 1.0)))
            self.busy_bar.setFormat(f"{100 * share:.0f} %")
        self.busy_row.setVisible(True)

    def set_status(self, text: str, kind: str = "idle") -> None:
        # (busy: the turning arc in front instead of the hourglass of the message – the log keeps the message)
        self.status.setText(short_status(text) if kind == "busy" else text)  # (the details: in the log)
        self.status.show_kind(kind)
        self.status_spinner.set_busy(kind == "busy")
        self.status_changed.emit(text, kind)

    def set_stale(self, parts: list[str], reason: str = "", always: bool = False) -> None:
        """Names of the stored results left out because their inputs or settings changed (the stale notice);
        ``reason``: why, where it is known (e.g. HESM maps of an earlier version); ``always``: said also
        without stale parts (results of an earlier model kept on show)."""
        self.stale_parts = list(parts)
        self.stale_reason = reason if parts or always else ""
        self._show_stale()

    def stale_text(self) -> str:
        """The stale notice of what is left out now ("" if everything shown is current)."""
        return " ".join(filter(None, (stale_notice(self.stale_parts + self.derived_stale), self.stale_reason)))

    def _show_stale(self) -> None:
        text = self.stale_text()
        self.stale_label.setText(text)
        self.stale_label.setVisible(bool(text))

    def set_running(self, running: bool) -> None:
        self.running = running  # (no export while an analysis runs)
        self.run_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        if running:
            self.play_btn.setChecked(False)
        self._place_overlay()  # (no Reset / Run over the results while an analysis runs)

    def tab_key(self, i: int) -> str:
        """The key of result tab ``i`` (:data:`STALE_TABS`): "table", "fields", "efficiency", "demag" or a graph tab
        (:data:`GRAPH_TABS`)."""
        if i == self._field_index:
            return "fields"
        if i == self._eff_index:
            return "efficiency"
        if i == self._demag_index:
            return "demag"
        for cat, j in self._graph_tabs.items():
            if i == j:
                return cat
        return "table"

    def set_stale_overlay(self, tabs: set[str]) -> None:
        """Grey the result tabs ``tabs`` (:func:`stale_tabs`; empty: none) – they show results of earlier inputs."""
        self.stale_tabs = set(tabs)
        self._place_overlay()

    def stale_overlay_on(self, i: int | None = None) -> bool:
        """Result tab ``i`` (default: the one shown) is greyed."""
        i = self.tabs.currentIndex() if i is None else i
        return bool(self.stale_tabs) and ("all" in self.stale_tabs or self.tab_key(i) in self.stale_tabs)

    def _place_overlay(self) -> None:
        ov = getattr(self, "stale_overlay", None)
        if ov is None:
            return
        page = self.tabs.currentWidget()
        if page is None or getattr(self, "running", False) or not self.stale_overlay_on():
            ov.hide()
            return
        ov.attach(page)

    def _export_blocked(self, title: str) -> bool:
        """While an analysis runs the exports would write the earlier results and replace the progress line: refused
        with a short message (the status line keeps the progress)."""
        if not getattr(self, "running", False):
            return False
        QMessageBox.information(self, title, "An analysis is running – export when it has finished (or stop it).")
        return True

    def clear(self) -> None:
        """Forget the results (e.g. after the machine topology changed)."""
        self.play_btn.setChecked(False)
        self.study = self.losses = self.torque_speed = self.mech = None
        self.profile = self.profile_result = None
        self.sim_tables = self._sim_src = None
        self.thermal = None
        # (before the tabs: hiding the one in front shows another, which would draw its graph of the results gone)
        self._graphs, self._graphs_all, self._graph_opts = [], [], {}
        self.effmaps = {}
        self._derived_shown = self.derived_shown = None
        _clear_tabs(self.eff_tabs)
        self.tabs.setTabVisible(self._eff_index, False)
        for i in self._graph_tabs.values():
            self.tabs.setTabVisible(i, False)
        self.demag = None
        self.tabs.setTabVisible(self._demag_index, False)
        self.tabs.setTabVisible(self._field_index, True)
        self._views_all = []
        for b in (self.export_btn, self.xlsx_btn, self.fig_btn, self.all_btn, self.open_btn):
            b.setEnabled(False)
        self.table.setRowCount(0)
        self.table_notes.setVisible(False)
        self._table_rows = []
        self.section_combo.blockSignals(True)
        self.section_combo.clear()
        self.section_combo.blockSignals(False)
        self.graph_list.clear()
        self.field_row.setVisible(False)
        self.sim_row.setVisible(False)
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.blockSignals(False)
        self._sync_points(None)
        self.graph_fig.clear()
        self.graph_canvas.draw_idle()
        self._show_none()
        self.pos_label.setText("")  # (the torque of a position of the results gone)
        self.derived_stale = []
        self.set_stale([])
        self.set_stale_overlay(set())
        self.set_status("Choose the analyses in the Analyses tab, then press Run.", "idle")
        self.cleared.emit()

    def view_state(self) -> dict:
        """The view choices that belong to the project: the graph chosen per graph tab, the plots of the load
        profile over time and the "Show load profile" ticks."""
        choice = dict(self._graph_choice)
        row = self.graph_list.currentRow()
        if 0 <= row < len(self._graphs):
            choice[graph_tab_of(self._graphs[row][0])] = self._graphs[row][0]
        return {"graphs": choice, "stack_rows": None if self._stack_rows is None else [list(r) for r in self._stack_rows],
                "ts_profile": self.ts_profile_check.isChecked(), "eff_profile": self.eff_profile_check.isChecked()}

    def set_view_state(self, state: dict | None) -> None:
        """Restore :meth:`view_state` (before the results are shown; missing keys: the defaults)."""
        state = state or {}
        graphs = state.get("graphs")
        self._graph_choice = ({str(k): str(v) for k, v in graphs.items()}
                              if isinstance(graphs, dict) else {})
        rows = state.get("stack_rows")
        self._stack_rows = ([[str(k) for k in r] for r in rows if isinstance(r, list | tuple)]
                            if isinstance(rows, list | tuple) and rows else None)
        for check, key in ((self.ts_profile_check, "ts_profile"), (self.eff_profile_check, "eff_profile")):
            with QSignalBlocker(check):
                check.setChecked(bool(state.get(key, False)))

    def show_study(self, study: StudyResult, type_id: str, derived: dict | None = None) -> None:
        """Show ``study`` with the quantities derived from it (``engine.derived.Evaluator.evaluate``)."""
        self.study, self.type_id = study, type_id
        for b in (self.export_btn, self.xlsx_btn, self.fig_btn, self.all_btn, self.open_btn):
            b.setEnabled(True)
        views = []
        if study.static is not None:
            views.append(VIEW_STATIC)
        if study.rotation is not None:
            views.append(VIEW_ROTATION)
        if getattr(study, "open_circuit", None) is not None:
            views.append(VIEW_OC)
        views += [v for v, (attr, _) in SNAPSHOT_VIEWS.items()
                  if getattr(_snapshot_owner(study, attr), "fields", None) is not None]
        if study.mechanics is not None:
            views += [VIEW_MECH, VIEW_MECH_FULL, VIEW_MECH_DEF]
        self._base_views = views
        self._derived_shown = None  # draw everything
        self.set_derived(derived or {})

    def set_derived(self, derived: dict) -> None:
        """The quantities derived from the FEMM data without a new run (``engine.derived.Evaluator.evaluate``: losses,
        torque–speed, efficiency maps, centrifugal stresses at the evaluation speed, temperatures …)."""
        if self.study is None:
            return
        self.derived_shown = derived
        losses, torque_speed, effmaps = (derived.get(k) for k in ("losses", "torque_speed", "effmaps"))
        mech, demag = derived.get("mechanics"), derived.get("demag")
        profile, profile_result = derived.get("load_profile"), derived.get("profile_losses")
        if "machine" in derived:  # the machine constants of the table, R_f for the field voltage of the rotation
            self.machine = derived["machine"]
            self.field_resistance = derived["copper"].get("R_f")
        self.derived_stale, self.thermal = list(derived.get("stale", ())), derived.get("thermal")
        # only what changed is redrawn (the field view and the efficiency maps take a while to draw); the
        # derived results are reused objects while their inputs stay the same
        prev = self._derived_shown
        # the graphs of rotation and open circuit (induced voltage, field voltage) follow speed, connection and R_f
        rot = self.study.rotation or getattr(self.study, "open_circuit", None)
        graph_inputs = (None if rot is None else (rot.speed_rpm, rot.connection), self.field_resistance)
        self._derived_shown = (self.study, losses, torque_speed, effmaps, mech, graph_inputs, demag, profile,
                               profile_result)
        same = prev is not None and all(x is y for x, y in zip(prev[:5], self._derived_shown, strict=False)) \
            and prev[5] == graph_inputs and prev[6] is demag and prev[7] is profile and prev[8] is profile_result
        profile_changed = prev is None or prev[7] is not profile or prev[8] is not profile_result
        self.profile, self.profile_result = profile, profile_result
        self.losses, self.torque_speed, self.mech = losses, torque_speed, mech
        self.loss_note = derived.get("notes", "")
        self.demag = demag
        self.effmaps = dict(effmaps or {})
        if demag is None:  # (with results: shown while it has graphs – _fill_graphs)
            self.tabs.setTabVisible(self._demag_index, False)
        self._show_stale()
        self._fill_table()
        thermal_changed = getattr(self, "_thermal_shown", None) is not getattr(self, "thermal", None)
        self._thermal_shown = getattr(self, "thermal", None)
        if same:
            if thermal_changed:
                self._fill_graphs()
                self._update_field_views()
            return
        if thermal_changed or prev is None or prev[5] != graph_inputs or prev[6] is not demag or profile_changed or any(
                x is not y for x, y in zip(prev[:3] + prev[4:5], (self.study, losses, torque_speed, mech), strict=True)):
            self._fill_graphs()
        if prev is None or prev[0] is not self.study or prev[3] is not effmaps:
            self._fill_efficiency()
        elif profile_changed:
            self.eff_profile_check.setVisible(profile is not None and bool(self.effmaps))
            if self.eff_profile_check.isChecked():
                self._redraw_maps()
        if prev is not None and prev[0] is self.study and prev[1] is losses and prev[4] is mech and prev[6] is demag \
                and not thermal_changed:
            return  # the field views show the FEMM fields, the loss densities, the stresses, the margins: unchanged
        self._update_field_views()

    def _update_field_views(self) -> None:
        """The list of field views: the FEMM solutions, the loss densities, the demagnetisation cases, the thermal
        cross-section and the stresses."""
        losses, demag = self.losses, self.demag
        extra = ([VIEW_LOSS] if losses is not None else []) + (
            [VIEW_PM] if getattr(losses, "magnets", None) is not None else []) + (
            [VIEW_SL] if getattr(losses, "sleeve", None) is not None else []) + (
            [VIEW_WD] if getattr(losses, "wedges", None) is not None else [])
        self._demag_views = self._demag_view_names(demag)  # (in the order of the results tabs)
        extra += list(self._demag_views)
        th = getattr(self, "thermal", None)
        if th is not None and th.point is not None and th.point.section_temps is not None and th.section is not None:
            extra.append(VIEW_TH)
        mech = [v for v in self._base_views if v in (VIEW_MECH, VIEW_MECH_FULL, VIEW_MECH_DEF)]
        self._views_all = [v for v in self._base_views if v not in mech] + extra + mech
        self.tabs.setTabVisible(self._field_index, bool(self._views_all))
        self._fill_view_combo()

    def _fill_view_combo(self) -> None:
        """Every field view (the view last shown chosen again)."""
        current = self._view_choice.get(False) or self.view_combo.currentText()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        for name in self._views_all:
            self.view_combo.addItem(badge_icon(analysis_of(name), 20), name)
        if current and self.view_combo.findText(current) >= 0:
            self.view_combo.setCurrentText(current)
        self.view_combo.blockSignals(False)
        fit_popup(self.view_combo)  # (the entries in full, however narrow the box)
        self._draw_field_view()

    # ------------------------------------------------------------------ table
    def show_constants(self, model: FemmModel | None, machine: dict | None) -> None:
        """Without results: the machine constants known from the inputs alone (resistances, masses, inertia) in the
        table; flux linkage, inductances and the torque constant follow with the analyses."""
        if self.study is not None:
            return
        self.machine, self._constants_model = machine, model
        self._fill_table()

    def _fill_table(self) -> None:
        if self.study is None:  # no results: the machine constants of the inputs
            model = getattr(self, "_constants_model", None)
            if model is None:
                return
            from types import SimpleNamespace

            bare = SimpleNamespace(model=model, static=None, rotation=None, open_circuit=None, fluxmap=None,
                                   angle_sweep=None)
            later = "Flux linkage, inductances, back-EMF and torque constants follow from the analyses (Run)."
            rows = [*machine_rows(bare, self.machine), (MACHINE_SECTION, "Note", later, "")]
        else:
            rows = summary_rows(self.study, self.type_id, self.losses, self.torque_speed, self.effmaps, self.mech,
                                getattr(self, "demag", None), self.machine, profile_result=self.profile_result)
        rows = demag_limit_warnings(rows, getattr(self, "demag", None))
        if self.study is not None and getattr(self, "thermal", None) is not None:
            from ..thermal.plots import summary_rows as thermal_rows

            rows = [*rows, *thermal_rows(self.thermal)]
        for note in filter(None, (n.strip() for n in (self.loss_note if self.study is not None else "").split("\n"))):
            if note.startswith(STALE_PREFIX):  # (the stale notice: above the tabs)
                continue
            if note.startswith(("Efficiency map:", "Torque–speed:")):  # failed evaluations: shown in any case
                head, _, msg = note.partition(":")
                rows.append((head, "Error", msg.strip(), ""))
            elif self.losses is None:
                rows.append(("Losses (Full Rotation)", "Note", note, ""))
        self._table_rows = [(title_case(sec), name if name in NOTE_NAMES else title_case(name), value, unit)
                            for sec, name, value, unit in rows]
        rows = self._table_rows
        sections = list(dict.fromkeys(sec for sec, *_ in rows))
        combo = self.section_combo
        combo.blockSignals(True)
        combo.clear()
        for sec in sections:
            combo.addItem(badge_icon(analysis_of(sec), 20), sec)
        if len(sections) > 1:
            combo.addItem(ALL_SECTIONS)
        k = combo.findText(self._section_choice)
        if k < 0:  # e.g. an efficiency map of another strategy: the section of the same analysis, else the first
            key = analysis_of(self._section_choice)
            k = next((i for i, sec in enumerate(sections) if key is not None and analysis_of(sec) == key), 0)
        combo.setCurrentIndex(k)
        combo.blockSignals(False)
        self._show_section(remember=False)

    def _show_section(self, remember: bool = True) -> None:
        """The rows of the section chosen in the dropdown (All Sections: every section under its heading); its
        notes and warnings go into the box below the table."""
        chosen = self.section_combo.currentText()
        if remember and chosen:
            self._section_choice = chosen
        every = chosen == ALL_SECTIONS
        self.table.fill(self.table_notes, [r for r in self._table_rows if every or r[0] == chosen], every, HEADING,
                        NOTE_NAMES, ("Total", "Mean Torque", "Peak Efficiency"))

    # ------------------------------------------------------------------ graphs
    def _fill_graphs(self) -> None:
        s = self.study
        g: list[tuple[str, callable]] = []
        opts: dict[str, set] = {}  # graph name -> option rows it uses
        if s.static is not None:
            g.append(("Single position: air-gap flux density", lambda fig: plots.plot_gap(fig.add_subplot(), s.static)))
        if s.rotation is not None:
            sw = s.rotation
            g += [("Rotation: torque", lambda fig: plots.plot_torque(
                       fig.add_subplot(), sw, virtual=sw.virtual_work_torque(), loss_torque=loss_torque(self.losses))),
                  ("Rotation: flux linkage", lambda fig: plots.plot_flux_linkage(fig.add_subplot(), sw)),
                  ("Rotation: phase voltage", lambda fig: plots.plot_back_emf(fig.add_subplot(), sw)),
                  ("Rotation: line voltage", lambda fig: plots.plot_line_voltage(fig.add_subplot(), sw))]
            if getattr(sw, "field_flux_linkage", None) is not None:
                g.append(("Rotation: field winding voltage",
                          lambda fig: plots.plot_field_voltage(fig.add_subplot(), sw, self.field_resistance)))
            if s.static is None:  # the first position of a rotation is a full solution (gap_br, gap_bt)
                g.append(("Rotation: air-gap flux density (first position)",
                          lambda fig: plots.plot_gap(fig.add_subplot(), s.rotation.base)))
        oc = getattr(s, "open_circuit", None)
        if oc is not None:
            def titled(plot, title):
                def draw(fig):
                    ax = fig.add_subplot()
                    plot(ax)
                    ax.set_title(title + plots.skew_note(oc), fontsize=10)
                return draw

            g += [("Open circuit: cogging torque",
                   titled(lambda ax: plots.plot_torque(ax, oc), "Cogging torque (no stator current)")),
                  ("Open circuit: no-load flux linkage",
                   titled(lambda ax: plots.plot_flux_linkage(ax, oc), "No-load flux linkage")),
                  ("Open circuit: phase voltage",
                   titled(lambda ax: plots.plot_back_emf(ax, oc), f"No-load phase voltage at {oc.speed_rpm:g} rpm "
                                                                  f"– phase windings in {oc.connection}")),
                  ("Open circuit: line voltage",
                   titled(lambda ax: plots.plot_line_voltage(ax, oc), f"No-load line voltage at {oc.speed_rpm:g} rpm "
                                                                      f"– {oc.connection} connection")),
                  ("Open circuit: voltage harmonics", lambda fig: plots.plot_emf_harmonics(fig.add_subplot(), oc))]
            if getattr(oc, "field_flux_linkage", None) is not None:
                g.append(("Open circuit: field winding voltage",
                          lambda fig: plots.plot_field_voltage(fig.add_subplot(), oc, self.field_resistance)))
        if self.losses is not None:
            name = "Losses: total breakdown (copper, iron, rotor)"
            g.append((name, lambda fig: plots.plot_total_loss_breakdown(
                fig, self.losses, "mechanism" if self.iron_mech_btn.isChecked() else "region")))
            opts[name] = {"iron"}
            pm = getattr(self.losses, "magnets", None)
            if pm is not None:
                g.append(("Magnet losses: harmonics and magnets", lambda fig: plots.plot_magnet_losses(fig, pm)))
            wd = getattr(self.losses, "wedges", None)
            if wd is not None:
                g.append(("Wedge losses: harmonics and wedges",
                          lambda fig: plots.plot_magnet_losses(fig, wd, "Wedge")))
        levels = getattr(s.fluxmap, "maps", None)  # EESM: FieldFluxMaps
        if levels is not None:
            chosen = self.field_combo.currentIndex()
            self.field_combo.blockSignals(True)
            self.field_combo.clear()
            self.field_combo.addItems([f"i_f = {f:.4g} {s.fluxmap.field_unit}" for f in s.fluxmap.i_f])
            top = next((k for k, m in enumerate(levels) if m is s.fluxmap.top), len(levels) - 1)  # (HESM: aiding)
            self.field_combo.setCurrentIndex(chosen if 0 <= chosen < len(levels) else top)
            self.field_combo.blockSignals(False)
            g.append(("Field current: no-load flux and MTPA torque vs. i_f",
                      lambda fig: plots.plot_field_curves(fig, s.fluxmap)))
        if s.fluxmap is not None:
            fm = _MapSlice(self)
            g += [("Flux map: ψ_d(i_d, i_q) – 3D", lambda fig: plots.plot_map_3d(fig, fm, "psi_d")),
                  ("Flux map: ψ_q(i_d, i_q) – 3D", lambda fig: plots.plot_map_3d(fig, fm, "psi_q")),
                  ("Flux map: torque(i_d, i_q) – 3D", lambda fig: plots.plot_map_3d(fig, fm, "torque")),
                  ("Flux map: L_d, L_q – 3D", lambda fig: plots.plot_inductance_3d(fig, fm)),
                  ("Flux map: operating plane (torque contours, MTPA)", lambda fig: plots.plot_operating_plane(fig, fm)),
                  ("MTPA: torque and angle vs. current", lambda fig: plots.plot_mtpa(fig, fm))]
            if levels is not None:
                opts.update({name: {"field"} for name, _ in g[-6:]})
        gammas: dict[str, callable] = {}
        if s.angle_sweep is not None:
            name = "Current angle sweep at Î_max (torque–speed, fast)"
            g.append((name, lambda fig: plots.plot_angle_sweep(fig, s.angle_sweep)))
            gammas[name] = lambda: s.angle_sweep.mtpa_at()["gamma"]
        elif s.fluxmap is not None:  # the torque–speed methods with flux maps: the same sweep, from the maps
            from ..femm.fluxmap import angle_sweep_from_maps

            name = "Current angle sweep at Î_max (from the flux maps)"
            g.append((name, lambda fig: plots.plot_angle_sweep(fig, angle_sweep_from_maps(s.fluxmap))))
            gammas[name] = lambda: angle_sweep_from_maps(s.fluxmap).mtpa_at()["gamma"]
        for name in gammas:
            opts.setdefault(name, set()).add("gamma")
        dm = getattr(self, "demag", None)
        if dm is not None:
            from ..femm.demag import demag_results

            res = demag_results(s)[0]  # (the critical current: the cases and the solutions along them)
            if dm.cases and dm.critical:  # the share along the cases: with the critical current (the check alone
                # has only its single current points – their shares are in the table)
                g.append(("Demagnetisation: demagnetised share vs. current",
                          lambda fig: plots.plot_demag_share(fig, dm, res)))
            if res.short_circuit is not None and res.short_circuit.t is not None:
                g.append(("Demagnetisation: short-circuit current",
                          lambda fig: plots.plot_short_circuit(fig, res.short_circuit, res.current_unit)))
            if dm.cases and dm.critical:
                g.append(("Critical current: over the magnet temperature",
                          lambda fig: plots.plot_demag_temperature(fig, dm, res)))
            ranged = []  # graphs with a colour range bar: the callable takes the limits and returns the range data
            if dm.map_share is not None:
                ranged.append(("Demagnetisation: d-q map",
                               lambda fig, lim: plots.plot_demag_dq_map(fig, s.demag_map, dm, res, lim)))
            if dm.sc_share is not None:
                ranged.append(("Demagnetisation: short circuit over the efficiency map",
                               lambda fig, lim: plots.plot_demag_sc_map(fig, s.demag_scmap, dm, limits=lim)))
                ranged.append(("Demagnetisation: short-circuit peak current over the efficiency map",
                               lambda fig, lim: plots.plot_demag_sc_map(fig, s.demag_scmap, dm, "current", lim)))
            g += ranged
            opts.update({name: {"crange"} for name, _ in ranged})
        ac_ops = {"rotation": getattr(s, "ac_rotation", None), "open circuit": getattr(s, "ac_open_circuit", None)}
        if any(op is not None for op in ac_ops.values()):  # the AC winding losses (resolved conductors)
            from torqueforge_transient import ac_plots

            live = getattr(self.losses, "speed_rpm", None)
            g += [("AC winding losses: over the speed", lambda fig: ac_plots.plot_ac_speed(fig, ac_ops, live)),
                  ("AC winding losses: per conductor position", lambda fig: ac_plots.plot_ac_positions(fig, ac_ops))]
        sim_g, sim_opts = self._sim_graphs()
        g += sim_g
        opts.update(sim_opts)
        if s.mechanics is not None and self.mech is not None:
            mr, ev = s.mechanics, self.mech
            g.append(("Mechanics: centrifugal stress vs. speed",
                      lambda fig: plots.plot_mech_speed(fig, mr, ev, ev["speed_rpm"] / ev["overspeed"])))
        if self.torque_speed is not None:
            ts = self.torque_speed
            g += [("Torque–speed: torque and power",
                   lambda fig: plots.plot_torque_speed(fig, ts, self.limit_check.isChecked(),
                                                       self.profile if self.ts_profile_check.isChecked() else None)),
                  ("Torque–speed: voltage, current, angle", lambda fig: plots.plot_torque_speed_operating_point(fig, ts))]
            opts["Torque–speed: torque and power"] = {"limit"}
        g += self._profile_graphs()
        opts["Load profile: quantities over time"] = {"stack"}
        g += self._thermal_graphs()
        # names as shown (Title Case): also the keys of the graph options
        g = [(title_case(name), draw) for name, draw in g]
        opts = {title_case(k): v for k, v in opts.items()}
        gammas = {title_case(k): v for k, v in gammas.items()}
        self._graphs_all, self._graph_opts, self._graph_gamma = g, opts, gammas
        cats = {graph_tab_of(name) for name, _ in g}
        for cat, i in self._graph_tabs.items():
            self.tabs.setTabVisible(i, cat in cats)
        self.tabs.setTabVisible(self._demag_index, "demag" in cats)  # (the cases alone: in the table)
        self._show_graph_list()

    def _thermal_graphs(self) -> list:
        """The graphs of the thermal model (temperatures at the operating point, the cross-section, S1, peak
        duration, load profile, network)."""
        th = getattr(self, "thermal", None)
        if th is None:
            return []
        from ..thermal import plots as tp

        g = []
        if th.point is not None or th.runaway:  # (a runaway: the graphs say why there are no temperatures)
            g.append(("Thermal: temperatures at the operating point", lambda fig: tp.plot_point_temperatures(fig, th)))
            # (the temperature field of the cross-section: Fields › Thermal – Cross-Section Temperature)
            g.append(("Thermal: network and heat flows", lambda fig: tp.plot_network(fig, th, th.solver)))
            g.append(("Thermal: heat flows inside the cross-section",
                      lambda fig: tp.plot_section_detail(fig, th, th.solver)))
        if th.s1 is not None:
            g.append(("Thermal: S1 continuous torque", lambda fig: tp.plot_s1(fig, th)))
        if th.peak is not None:
            g.append(("Thermal: peak-torque duration", lambda fig: tp.plot_peak(fig, th)))
        if th.cycle is not None:
            g.append(("Thermal: temperatures along the load profile", lambda fig: tp.plot_cycle(fig, th)))
        return g

    # ------------------------------------------------------------------ simulation model
    def set_sim_tables(self, tables: dict, maps) -> None:
        """The tables the simulation model was written with (main window, after the export: with the inverse maps)
        – shown in the Simulation Model tab while the results hold those ``maps``."""
        self.sim_tables, self._sim_src = tables, maps
        if self.study is not None and getattr(self.study, "simmodel", None) is maps:
            self._fill_graphs()

    def _sim_view_tables(self) -> dict | None:
        """The tables of the simulation model's maps: those written (with the inverse maps), else the forward tables
        computed from the maps (as the export does; with the values per rotor position where the maps hold them)."""
        maps = getattr(self.study, "simmodel", None)
        if maps is None:
            return None
        if self._sim_src is not maps:
            from .. import simmodel

            levels = getattr(maps, "maps", None) or [maps]
            models = ((("harmonics", "dl"),) if all(simmodel._has_positions(m) for m in levels)
                      else (("fundamental", "dl"),))
            try:
                self.sim_tables = simmodel.refine_tables(simmodel.sim_tables(maps, models, self.sim_mirror),
                                                         *self.sim_refine)
            except ValueError:  # (no mirror possible, e.g. positions not from θ_el = 0: the maps as solved)
                try:
                    self.sim_tables = simmodel.sim_tables(maps, models, False)
                except ValueError:  # (no ψ_f of an EESM: old results – nothing to show)
                    self.sim_tables = None
            self._sim_src = maps
        return self.sim_tables

    def _sim_fill_combo(self, combo: QComboBox, labels: list[str], first: str | None = None,
                        default: int = 0) -> None:
        items = ([first] if first else []) + labels
        if [combo.itemText(k) for k in range(combo.count())] == items:
            return
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItems(items)
            combo.setCurrentIndex(min(max(default, 0), len(items) - 1))
        fit_popup(combo)

    def _sim_slice(self):
        from ..simmodel_plots import Slice

        pos = self.sim_pos_combo.currentIndex() - 1
        return Slice(level=max(0, self.sim_level_combo.currentIndex()), flux=max(0, self.sim_flux_combo.currentIndex()),
                     pos=pos if pos >= 0 else None)

    def _sim_graphs(self) -> tuple[list, dict]:
        """The graphs of the Simulation Model tab and their option rows."""
        from .. import simmodel_plots as sp

        t = self._sim_view_tables()
        if t is None:
            return [], {}
        levels = sp.level_labels(t)
        self._sim_fill_combo(self.sim_level_combo, levels, default=len(levels) - 1)
        flux = sp.flux_labels(t) if sp.has_inverse(t) else []
        self._sim_fill_combo(self.sim_flux_combo, flux, default=len(flux) // 2)
        pos = sp.position_labels(t)
        self._sim_fill_combo(self.sim_pos_combo, pos, "Mean over the period (fundamental)" if pos else None)
        field = {"sim_level"} if sp.has_field(t) else set()
        at = {"sim_pos"} if pos else set()
        inv_at = {"sim_pos_inv"} if len(sp.positions(t, inverse=True)) else set()
        inv_flux = {"sim_flux"} if flux else set()

        def draw(fn):
            return lambda fig: fn(fig, t, self._sim_slice())

        g = [("Simulation model: flux linkages ψ_d, ψ_q" + (", ψ_f" if "psif" in t else "") + " – 3D",
              draw(sp.plot_flux_maps), field | at),
             ("Simulation model: differential inductances L_dd, L_dq, L_qd, L_qq – 3D", draw(sp.plot_inductances),
              field | at)]
        if sp.has_field(t):
            g.append(("Simulation model: field-winding inductances L_df, L_qf, L_ff, L_fd, L_fq – 3D",
                      draw(sp.plot_field_inductances), field | at))
        g.append(("Simulation model: torque from the flux maps vs. FEMM", draw(sp.plot_torque), set(field)))
        if sp.has_inverse(t):
            g += [("Simulation model: inverse flux maps i(ψ)", draw(sp.plot_inverse_maps), inv_flux | inv_at),
                  ("Simulation model: inverse flux maps i(ψ) – 3D", draw(sp.plot_inverse_3d), inv_flux | inv_at),
                  ("Simulation model: inversion round trip ψ(i(ψ)) − ψ", draw(sp.plot_round_trip), inv_flux | inv_at),
                  ("Simulation model: flux grid over the maps", draw(sp.plot_flux_grid), inv_at)]
        else:
            def note(fig):
                ax = fig.add_subplot()
                ax.axis("off")
                ax.text(0.5, 0.5, "The inverse flux maps are computed when an inverse-flux model is written:\n"
                        "tick one in Analyses › Simulation model and press Run Analyses\n"
                        "(the stored maps are used again – nothing is solved anew).",
                        ha="center", va="center", fontsize=11, transform=ax.transAxes)
            g.append(("Simulation model: inverse flux maps i(ψ)", note, set()))
        return [(n, d) for n, d, _ in g], {n: o for n, _, o in g if o}

    def _shown_graph_cat(self) -> str | None:
        """The graph category of the tab shown, None: no graphs."""
        i = self.tabs.currentIndex()
        if i == self._demag_index:
            return "demag"
        return next((c for c, k in self._graph_tabs.items() if k == i), None)

    def _shown_field_host(self) -> bool | None:
        """False: the field page (Field) is shown, None: not shown."""
        return False if self.tabs.currentIndex() == self._field_index else None

    def _on_tab_changed(self, i: int) -> None:
        cat = self._shown_graph_cat()
        if cat is None:
            return
        self._graph_cat = cat
        holder = self._graph_holders[cat]
        if self._graph_page.parent() is not holder:  # the one graph page moves into the tab shown
            holder.layout().addWidget(self._graph_page)
            self._graph_page.show()
        self._show_graph_list()

    def _show_graph_list(self) -> None:
        """The graphs of the tab shown (the graph last shown there selected) – drawn when that tab is in front."""
        row = self.graph_list.currentRow()
        if 0 <= row < len(self._graphs):
            self._graph_choice[graph_tab_of(self._graphs[row][0])] = self._graphs[row][0]
        cat = self._graph_cat
        self._graphs = [(n, d) for n, d in self._graphs_all if graph_tab_of(n) == cat]
        if cat == "torque_speed":  # the torque–speed graphs first, then the sweep they come from
            self._graphs.sort(key=lambda g: not g[0].startswith("Torque–Speed"))
        self.graph_list.blockSignals(True)
        self.graph_list.clear()
        for name, _ in self._graphs:
            self.graph_list.addItem(QListWidgetItem(name))
        self.graph_list.set_tab(TAB_BADGE.get(cat, cat))
        names = [name for name, _ in self._graphs]
        chosen = self._graph_choice.get(cat, DEFAULT_GRAPH.get(cat))
        self.graph_list.setCurrentRow(names.index(chosen) if chosen in names else 0)
        self.graph_list.blockSignals(False)
        if self._shown_graph_cat() == cat:
            self._draw_graph(self.graph_list.currentRow())

    def _draw_graph(self, row: int) -> None:
        self.graph_fig.clear()
        self.graph_fig.set_layout_engine("constrained")
        opts = self._graph_opts.get(self._graphs[row][0], set()) if 0 <= row < len(self._graphs) else set()
        self.field_row.setVisible("field" in opts)
        sim = {k for k in opts if k.startswith("sim_")}
        self.sim_row.setVisible(bool(sim))
        for key, item in self._sim_items.items():
            item.setVisible(key in sim or (key == "sim_pos" and "sim_pos_inv" in sim))
        self.limit_row.setVisible("limit" in opts)
        self.iron_row.setVisible("iron" in opts)
        self.stack_editor.setVisible("stack" in opts)
        if "stack" in opts and self.profile is not None:
            from ..loadprofile import series_quantities
            from ..loadprofile.plots import default_stack

            if self._stack_rows is None:
                self._stack_rows = default_stack(self.profile)
            self.stack_editor.set_state(series_quantities(self.profile, self.profile_result), self._stack_rows)
        self.ts_profile_check.setVisible(self.profile is not None)
        self._mtpa_gamma = None
        if "gamma" in opts:
            try:
                self._mtpa_gamma = round(float(self._graph_gamma[self._graphs[row][0]]()), 1)
            except Exception:  # noqa: BLE001,S110 – no MTPA angle: no button
                pass
        self.gamma_row.setVisible(self._mtpa_gamma is not None)
        if self._mtpa_gamma is not None:
            self.gamma_btn.setText(f"Set γ to Operating Point (MTPA γ = {self._mtpa_gamma:g}°)")
        self._crange_info = None
        self._field_target = (field_view_of(self._graphs[row][0], self._views_all)
                              if 0 <= row < len(self._graphs) else None)
        self.show_field_btn.setVisible(self._field_target is not None)
        self.show_field3d_btn.setVisible(self._field_target is not None and self._field3d is not None)
        if self._field_target is not None:
            self.show_field_btn.setToolTip(f"Show the field plot of this analysis on the cross-section: "
                                           f"{self._field_target}")
            self.show_field3d_btn.setToolTip(f"Show the field of this analysis on the 3D model: {self._field_target}")
        if 0 <= row < len(self._graphs):
            name, draw = self._graphs[row]
            if "crange" in opts:
                self._crange_info = draw(self.graph_fig, self._graph_limits.get(name))
            else:
                draw(self.graph_fig)
            title_case_figure(self.graph_fig)
        self.crange_row.setVisible(self._crange_info is not None)
        self._sync_crange()
        if any(ax.name == "3d" for ax in self.graph_fig.axes):
            # rotating a 3D plot moves its tick labels: the constrained layout would then re-fit the axes on every
            # frame (the plot jumps). Lay it out once and keep these positions while it is turned.
            self.graph_canvas.draw()
            self.graph_fig.set_layout_engine("none")
        self.graph_canvas.draw_idle()

    # ------------------------------------------------------------------ colour range of contour graphs
    def _graph_name(self) -> str | None:
        row = self.graph_list.currentRow()
        return self._graphs[row][0] if 0 <= row < len(self._graphs) else None

    def _sync_crange(self) -> None:
        """Range bar and spin boxes of the colour range row from the graph shown (user limits or automatic)."""
        info = self._crange_info
        if info is None:
            return
        lo, hi = self._graph_limits.get(self._graph_name(), info["auto"])
        v0, v1 = min(info["data"][0], lo), max(info["data"][1], hi)
        self.crange_bar.set_state(v0, v1, lo, hi, info["cmap"], info["over"])
        for sp, v in ((self.crange_min, lo), (self.crange_max, hi)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self.crange_unit.setText(info["unit"])

    def _crange_set(self, lo: float, hi: float) -> None:
        name = self._graph_name()
        if name is not None and hi > lo:
            self._graph_limits[name] = (lo, hi)

    def _crange_bar_changed(self, lo: float, hi: float) -> None:
        self._crange_set(lo, hi)
        for sp, v in ((self.crange_min, lo), (self.crange_max, hi)):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        self._crange_timer.start()

    def _crange_spin(self, *_) -> None:
        self._crange_set(self.crange_min.value(), self.crange_max.value())
        self._redraw_graph()

    def _crange_auto(self) -> None:
        self._graph_limits.pop(self._graph_name(), None)
        self._redraw_graph()

    def _redraw_graph(self) -> None:
        self._crange_timer.stop()
        self._draw_graph(self.graph_list.currentRow())

    def _profile_graphs(self) -> list:
        """Graphs of the load profile and of the losses along it."""
        from ..loadprofile import plots as lp_plots

        prof, res = self.profile, self.profile_result
        if prof is None:
            return []
        def stack(fig):
            shown = fig is self.graph_fig  # (an export: the plots without the room for their buttons)
            axes = lp_plots.plot_profile_stack(fig, prof, res, self.stack_editor.rows or None, controls=shown)
            if shown:
                self.stack_editor.axes = axes  # (its buttons follow them once drawn)

        g = [("Load profile: quantities over time", stack)]
        if res is not None:
            em = res.motor_map if getattr(res, "motor_map", None) is not None else next(
                (self.effmaps[k] for k in ("me", *self.effmaps) if k in self.effmaps), None)  # (the map evaluated)
            g += [("Load profile: losses over time", lambda fig: lp_plots.plot_profile_losses(fig, res)),
                  ("Load profile: loss energy over time", lambda fig: lp_plots.plot_profile_energy(fig, res)),
                  ("Load profile: loss energy by component", lambda fig: lp_plots.plot_profile_breakdown(fig, res)),
                  ("Load profile: loss energy over speed and torque",
                   lambda fig: lp_plots.plot_profile_loss_density(fig, res, em))]
        return g

    def _on_stack_edited(self) -> None:
        """The plots edited: the chosen quantities – those not offered now (e.g. the losses without Drive-cycle losses)
        stay in their plot for later."""
        shown, q = self.stack_editor.rows, self.stack_editor.quantities
        old = self._stack_rows or []
        if len(old) == len(shown):
            self._stack_rows = [row + [k for k in prev if k not in q and k not in row] for row, prev in zip(shown, old,
                                                                                                          strict=True)]
        else:  # a plot added or removed
            self._stack_rows = [list(row) for row in shown]
        self._draw_graph(self.graph_list.currentRow())

    def _redraw_maps(self) -> None:
        """Redraw the efficiency-map views (e.g. the load profile switched on / off)."""
        for i in range(self.eff_tabs.count()):
            view = self.eff_tabs.widget(i)
            if isinstance(view, _MapView):
                view.redraw()

    def refresh_theme(self) -> None:
        """The theme changed: the efficiency- and loss-map views take the new colours – the one shown at once,
        the others when their tab is shown (each map takes a while to draw) – and the graph shown is drawn again."""
        from matplotlib import rcParams

        for i in range(self.eff_tabs.count()):
            view = self.eff_tabs.widget(i)
            if isinstance(view, _MapView | _LossMapView):
                view.fig.set_facecolor(rcParams["figure.facecolor"])
                view.theme_stale = True
        self._redraw_theme_stale()
        row = self.graph_list.currentRow()
        if self.study is not None and 0 <= row < len(self._graphs):
            self._draw_graph(row)

    def _redraw_theme_stale(self, *_) -> None:
        view = self.eff_tabs.currentWidget()
        if getattr(view, "theme_stale", False):
            view.theme_stale = False
            view.redraw()

    # ------------------------------------------------------------------ efficiency maps
    def _fill_efficiency(self) -> None:
        """One sub-tab per operating strategy, a comparison of two strategies and the loss map."""
        current = self.eff_tabs.tabText(self.eff_tabs.currentIndex()) if self.eff_tabs.count() else ""
        _clear_tabs(self.eff_tabs)
        maps, lm = self.effmaps, self.study.lossmap if self.study else None
        for em in maps.values():
            view = _MapView(em.label, self._eff_choice,
                            lambda fig, key, y, em=em, **kw: plots.plot_efficiency_map(
                                fig, em, key, y, *self._map_profile(), **kw))
            view.set_quantities(em.quantities())
            i = self.eff_tabs.addTab(view, title_case(em.label.split(" – ")[0]))
            self.eff_tabs.setTabToolTip(i, em.label)
        if len(maps) >= 2:
            self.eff_tabs.addTab(_CompareView(maps, self._eff_choice), "Comparison")
        self.eff_profile_check.setVisible(self.profile is not None and bool(maps))
        any_map = next(iter(maps.values()), None)
        if lm is not None and any_map is not None and any_map.material is not None:
            self.eff_tabs.addTab(_LossMapView(lm, any_map.material, getattr(any_map, "magnet", None),
                                              getattr(any_map, "sleeve", None), getattr(any_map, "wedge", None)),
                                "Loss Map")
        names = [self.eff_tabs.tabText(i) for i in range(self.eff_tabs.count())]
        if current in names:
            self.eff_tabs.setCurrentIndex(names.index(current))
        self.tabs.setTabVisible(self._eff_index, bool(names))

    def _map_profile(self) -> tuple:
        """(profile, its losses) to draw on the efficiency maps, or (None, None)."""
        if self.profile is None or not self.eff_profile_check.isChecked():
            return None, None
        return self.profile, self.profile_result

    # ------------------------------------------------------------------ field
    def _outlines(self):
        """Region borders of the solved model (cached per model), or None if switched off."""
        if not self.outline_check.isChecked() or self.study is None:
            return None
        model = self.study.model
        if getattr(self, "_outline_cache", (None, None))[0] is not model:
            self._outline_cache = (model, plots.model_outlines(model))
        return self._outline_cache[1]

    def _draw_field_view(self) -> None:
        view = self.view_combo.currentText()
        if view:
            self._view_choice[False] = view
        s = self.study
        self._sync_slices(view)  # (before the data of the views: they read the chosen slice)
        if view in self._demag_views:
            self._draw_demag_view(view)
            return
        rotation_view = self._sweep() is not None
        fs = self._snapshots()  # fields kept by a map analysis
        self._sync_points(fs)
        self._sync_quantities(rotation_view or (fs is not None and fs.has_period))
        # mean / largest |B| over the period: no animation
        period = (rotation_view or fs is not None) and self._period_quantity()
        for w in (self.slider, self.play_btn, self.pos_label):
            w.setVisible(rotation_view and not period)
        self.anim_row.setVisible(rotation_view and not period)
        self.quantity_combo.setVisible(view in (VIEW_STATIC, VIEW_ROTATION, VIEW_OC) or fs is not None)
        sym = getattr(getattr(s, "model", None), "symmetry", None)
        sectional = sym is not None and sym.kind != "full"
        self.extent_offered = sectional and view not in (VIEW_MECH, VIEW_MECH_FULL, VIEW_MECH_DEF)
        self.extent_choice.setVisible(self.extent_offered and not (self.view_button is not None and self.field3d_on()))
        if not rotation_view or period:
            self.play_btn.setChecked(False)
        if s is None:
            self._show_none()
            return
        if view == VIEW_STATIC and s.static is not None:
            res, k = s.static, self._slice()
            statics = getattr(res, "skew_statics", None) or []  # a skewed rotor: every slice's own solution
            if k is not None and len(statics) == len(self._skew_offsets()):
                res = statics[k]
            elif k is not None and k != len(self._skew_offsets()) // 2:
                self._show_none("The fields of the other skew slices are not in these results (older "
                                           "version) – run the single position again.")
                return
            step = _step_of(res)
            self._ranges = _quantity_ranges([step])
            off = self._slice_offset(res.model)  # a skewed rotor: the slice at its own angle
            angle = res.model.rotor_angle_deg + off
            note = self._slice_note()
            self._show_quantity(res, step, angle, f"({res.n_elements} elements"
                                + (f", {note}: rotor at {angle:.2f}° mech.)" if note else ")"))
        elif fs is not None:
            self._show_snapshot(fs, SNAPSHOT_VIEWS[view][1], period)
        elif period:
            self._show_period_stat(self._sweep(), "load" if view == VIEW_ROTATION else "open circuit",
                                   self.quantity_combo.currentData() == "B_max")
        elif rotation_view:
            sw = self._sweep()
            # one colour scale for all positions (|B|: 99.8th percentile over every step, at most 2.4 T); the bar
            # spans the overall range, values above the limit show in the over-range colour
            self._ranges = _quantity_ranges([self._step_at(sw, k) for k in range(len(sw.torque))])
            self.slider.blockSignals(True)
            self.slider.setRange(0, len(sw.torque) - 1)
            self.slider.blockSignals(False)
            self._show_position(self.slider.value())
        elif view in (VIEW_MECH, VIEW_MECH_FULL) and s.mechanics is not None and self.mech is not None:
            self._show_fd(_mech_stress_field(s.mechanics, self.mech, full=view == VIEW_MECH_FULL))
        elif view == VIEW_MECH_DEF and s.mechanics is not None and self.mech is not None:
            self._show_fd(_mech_deformation_field(s.mechanics, self.mech))
        elif view == VIEW_TH and getattr(self, "thermal", None) is not None:
            outlines, full = self._outlines(), self._full()
            hit = getattr(self, "_thermal_fd", None)  # (the same result and switches: the field data as it was)
            if hit is not None and hit[0] is self.thermal and hit[1] is outlines and hit[2] == full:
                fd = hit[3]
            else:
                fd = _thermal_field(self.thermal, outlines, full)
                self._thermal_fd = (self.thermal, outlines, full, fd)
            if fd is None:
                self._show_none("No temperature field of the cross-section in these results.")
            else:
                self._show_fd(fd)
        elif view == VIEW_LOSS and self.losses is not None:
            sw, lo, angle, note = self._loss_slice()
            d = lo.density
            fd = _sector_field(sw.base, angle, d, {}, self._outlines(),
                               periodic=self.rotor_periodic, extent=self._rotation_extent(sw), full=self._full())
            fd.update(key="loss", label="p_Fe", unit="W/kg", cmap="inferno", outline_color="white",
                      nan_color=LOSS_NO_VALUE_COLOR,  # (no value outside the part: not "0")
                      title=f"Iron loss density at {lo.speed_rpm:g} rpm (time average{note})",
                      auto_range=(0.0, float(np.nanpercentile(d, 99.5))))
            self._show_fd(FieldData(**fd))
        elif view == VIEW_SL and getattr(self.losses, "sleeve", None) is not None:
            sw, lo, angle, note = self._loss_slice()
            sl = lo.sleeve
            d = sl.density * 1e-3  # kW/m³
            fd = _sector_field(sw.base, angle, d, {}, self._outlines(),
                               periodic=self.rotor_periodic, extent=self._rotation_extent(sw), full=self._full())
            fd.update(key="sl_loss", label="p_SL", unit="kW/m³", cmap="inferno", outline_color="white",
                      nan_color=LOSS_NO_VALUE_COLOR,
                      title=f"Sleeve loss density at {sl.speed_rpm:g} rpm ({sl.data.label}, mean along the "
                            f"stack{note})",
                      auto_range=(0.0, float(np.nanpercentile(d, 99.5))))
            self._show_fd(FieldData(**fd))
        elif view == VIEW_WD and getattr(self.losses, "wedges", None) is not None:
            sw, lo, angle, note = self._loss_slice()
            wd = lo.wedges
            d = wd.density * 1e-3  # kW/m³
            fd = _sector_field(sw.base, angle, d, {}, self._outlines(),
                               periodic=self.rotor_periodic, extent=self._rotation_extent(sw), full=self._full())
            fd.update(key="wd_loss", label="p_WD", unit="kW/m³", cmap="inferno", outline_color="white",
                      nan_color=LOSS_NO_VALUE_COLOR,
                      title=f"Wedge loss density at {wd.speed_rpm:g} rpm ({wd.data.label}, mean along the "
                            f"stack{note})",
                      auto_range=(0.0, float(np.nanpercentile(d, 99.5))))
            self._show_fd(FieldData(**fd))
        elif view == VIEW_PM and getattr(self.losses, "magnets", None) is not None:
            sw, lo, angle, note = self._loss_slice()
            pm = lo.magnets
            d = pm.density * 1e-3  # kW/m³
            fd = _sector_field(sw.base, angle, d, {}, self._outlines(),
                               periodic=self.rotor_periodic, extent=self._rotation_extent(sw), full=self._full())
            fd.update(key="pm_loss", label="p_PM", unit="kW/m³", cmap="inferno", outline_color="white",
                      nan_color=LOSS_NO_VALUE_COLOR,
                      title=f"Magnet loss density at {pm.speed_rpm:g} rpm ({pm.data.nc} × {pm.data.segments_axial} "
                            f"segments, mean along the stack{note})",
                      auto_range=(0.0, float(np.nanpercentile(d, 99.5))))
            self._show_fd(FieldData(**fd))
        else:
            self._show_none("No field for this view.")

    def _loss_slice(self):
        """``(rotation, losses, rotor angle, title note)`` of the loss density views: a skewed rotor's chosen slice
        (its own losses, at its rotor angle), else the losses of the machine at the first position."""
        sw, lo = self.study.rotation, self.losses
        parts, k = getattr(lo, "skew_parts", None) or [], self._slice()
        slices = getattr(sw, "skew_slices", None) or []
        if k is None or len(parts) != len(self._skew_offsets()):
            return sw, lo, sw.rotor_angle_mech[0], ""
        swk = slices[k] if len(slices) == len(parts) else sw
        return swk, parts[k], sw.rotor_angle_mech[0] + self._slice_offset(), f"; {self._slice_note()}"

    def _quantity_changed(self, _i: int) -> None:
        if self.view_combo.currentText() in self._demag_views and self.quantity_combo.currentData():
            self._demag_quantity = self.quantity_combo.currentData()
        self._draw_field_view()

    def _period_quantity(self) -> bool:
        return self.quantity_combo.currentData() in PERIOD_QUANTITIES

    def _sync_quantities(self, rotation: bool) -> None:
        """The quantities of the shown view: the mean and largest |B| over the period only for a rotation (the
        quantity chosen is kept where it exists, else |B|)."""
        keys = list(QUANTITIES) + (list(PERIOD_QUANTITIES) if rotation else [])
        combo = self.quantity_combo
        if [combo.itemData(k) for k in range(combo.count())] == keys:
            return
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for key in keys:
            combo.addItem((QUANTITIES | PERIOD_QUANTITIES)[key][0], key)
        combo.setCurrentIndex(keys.index(current) if current in keys else 0)
        combo.blockSignals(False)
        fit_popup(combo)

    def _show_period_stat(self, sw, case: str, largest: bool) -> None:
        """|B| averaged over one electrical period per element (``largest``: the largest |B| over the period), the
        rotor drawn at the first position; the read-out adds the other one."""
        stats = None if sw is None else _period_stats(sw)
        if stats is None:
            what = "largest" if largest else "mean"
            self._show_none(f"The {what} flux density over a period needs a rotation over a full electrical "
                                       "period – set the rotation range to the full period in the Analyses tab and "
                                       "run again.")
            return
        self._show_period_values(sw.base, sw.rotor_angle_mech[0], *stats, largest,
                                 f"{case}, {len(sw.torque)} positions"
                                 + (f", {self._slice_note()}" if self._slice_note() else ""), self._rotation_extent(sw))

    def _show_period_values(self, base, rotor_angle: float, mean: np.ndarray, peak: np.ndarray, largest: bool,
                            what: str, extent=None) -> None:
        """Mean (``largest``: largest) |B| over one electrical period per element on the mesh of ``base``, the rotor
        drawn at ``rotor_angle``; the read-out adds the other one."""
        from ..femm.model import ROTOR_GROUPS

        mean, peak = np.asarray(mean, dtype=float), np.asarray(peak, dtype=float)
        shown, other = (peak, mean) if largest else (mean, peak)
        full = self._full()
        fd = _sector_field(base, rotor_angle, shown, {}, self._outlines(), periodic=self.rotor_periodic,
                           extent=extent, full=full)
        if full and len(fd["values"]) > len(other):  # the section repeated (unsigned, no sign flip)
            other = np.tile(other, len(fd["values"]) // len(other))
        elif len(fd["values"]) > len(other):  # sector model: the rotor drawn a second time (unsigned, no sign flip)
            other = np.concatenate([other, other[np.isin(base.element_groups, ROTOR_GROUPS)]])
        fd["extra"] = {"|B|_mean" if largest else "|B|_max": (other, "T")}
        fd.update(key="b_max" if largest else "b_mean", label="|B|_max" if largest else "|B|_mean", unit="T",
                  cmap="turbo",
                  title=f"{'Max' if largest else 'Mean'} flux density |B| over one electrical period ({what}; "
                        "stator and rotor each in their own frame)",
                  auto_range=(0.0, float(plots.field_norm(shown).vmax)), data_range=(0.0, float(shown.max())))
        self._show_fd(FieldData(**fd))

    def _snapshots(self):
        """The fields kept by the map analysis of the shown view (snapshots.FieldSnapshots), else None."""
        entry = SNAPSHOT_VIEWS.get(self.view_combo.currentText())
        if entry is None or self.study is None:
            return None
        fs = getattr(_snapshot_owner(self.study, entry[0]), "fields", None)
        slices, k = getattr(fs, "slices", None), self._slice()
        if slices and k is not None and k < len(slices):  # a skewed rotor: the fields the chosen slice kept
            fs = slices[k]
        return fs if fs is not None and fs.snapshots else None

    def _sync_points(self, fs) -> None:
        """The solutions of the shown map analysis in the point menu (the one last shown in this view again)."""
        combo = self.point_combo
        combo.setVisible(fs is not None)
        labels = [] if fs is None else fs.labels
        shown = (self.view_combo.currentText(), id(fs))
        if getattr(self, "_points_of", None) == shown and combo.count() == len(labels):
            return
        self._points_of = shown
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(labels)
        if labels:
            combo.setCurrentIndex(min(self._point_choice.get(self.view_combo.currentText(), 0), len(labels) - 1))
        combo.blockSignals(False)
        fit_popup(combo)

    def _point_changed(self, k: int) -> None:
        if k >= 0:
            self._point_choice[self.view_combo.currentText()] = k
        self._draw_field_view()

    def _demag_view_names(self, ev) -> dict[str, str]:
        """The demagnetisation views -> their load case (:func:`_case_key`): the cases of the evaluated check (no load
        and the q-axis solution are auxiliary solutions of it – the start of the critical current, ψ_PM and L_q of
        the short circuit – not judged: no view)."""
        names: dict[str, str] = {}
        for c in (ev.cases if ev is not None else []):
            names.setdefault(_case_key(c.label), c.label)
        return {VIEW_DM + text: key for key, text in names.items()}

    def _demag_case_of(self, view: str):
        """The evaluated load case of a demagnetisation view (None: a solution kept as field only)."""
        ev, key = getattr(self, "demag", None), self._demag_views.get(view)
        return next((c for c in (ev.cases if ev is not None else []) if _case_key(c.label) == key), None)

    def _demag_snapshot(self, view: str):
        """``(fields, index)`` of the solution of a demagnetisation view kept by the check (the chosen skew slice's),
        else ``(None, None)``."""
        fs = getattr(_snapshot_owner(self.study, "demag"), "fields", None) if self.study is not None else None
        slices, k = getattr(fs, "slices", None), self._slice()
        if slices and k is not None and k < len(slices):
            fs = slices[k]
        key = self._demag_views.get(view)
        hits = [i for i, label in enumerate(fs.labels if fs is not None and fs.snapshots else [])
                if _case_key(label) == key]
        return (fs, hits[0]) if hits else (None, None)

    def _demag_quantities(self, view: str) -> list[str]:
        """Quantities of a demagnetisation view: the utilisation and the field of the magnets (an evaluated case),
        the fields of its solution (kept while the check ran)."""
        return ([*DEMAG_QUANTITIES] if self._demag_case_of(view) is not None else []) + (
            [*QUANTITIES] if self._demag_snapshot(view)[1] is not None else [])

    def _demag_shown_quantity(self, view: str) -> str:
        """The quantity a demagnetisation view shows: the one last chosen there where it exists, else the first."""
        keys = self._demag_quantities(view)
        return self._demag_quantity if self._demag_quantity in keys else (keys[0] if keys else "")

    def _draw_demag_view(self, view: str) -> None:
        """A demagnetisation view (one load case) in the chosen quantity: the utilisation H_d/H_k (default) or the
        field H_d of the magnets, or a field quantity of the solution of the case."""
        keys, q = self._demag_quantities(view), self._demag_shown_quantity(view)
        combo = self.quantity_combo
        with QSignalBlocker(combo):
            if [combo.itemData(k) for k in range(combo.count())] != keys:
                combo.clear()
                for key in keys:
                    combo.addItem(DEMAG_QUANTITIES.get(key) or QUANTITIES[key][0], key)
                fit_popup(combo)
            if q:
                combo.setCurrentIndex(keys.index(q))
        combo.setVisible(bool(keys))
        self.point_combo.setVisible(False)
        self._points_of = None  # (the next map view fills its menu again)
        for w in (self.slider, self.play_btn, self.pos_label):
            w.setVisible(False)
        self.play_btn.setChecked(False)
        sym = getattr(getattr(self.study, "model", None), "symmetry", None)
        for b in self.extent_buttons:
            b.setVisible(sym is not None and sym.kind != "full")
        case = self._demag_case_of(view)
        if q in DEMAG_QUANTITIES and case is not None:
            self._show_fd(self._demag_field(case, q == "demag_ratio"))
            return
        fs, k = self._demag_snapshot(view)
        if fs is None:
            self._show_none("No field for this view.")
            return
        self._show_snapshot(fs, "demagnetisation, first rotor position", False, k)

    def _show_snapshot(self, fs, what: str, period: bool, k: int | None = None) -> None:
        """The chosen solution of a map analysis (``k``: this one, else the one of the point menu): a field quantity,
        or |B| over the period of a loss map point."""
        if k is None:
            k = max(0, min(self.point_combo.currentIndex(), len(fs.snapshots) - 1))
        snap = fs.snapshots[k]
        if period:
            if snap.b_mean is None:
                self._show_none("No flux density over a period for this solution.")
                return
            note = self._slice_note()
            self._show_period_values(fs.base, snap.rotor_angle_mech, snap.b_mean, snap.b_max,
                                     self.quantity_combo.currentData() == "B_max",
                                     f"{what.split(',')[0]} point, {fs.positions} positions"
                                     f"{', ' + note if note else ''} – {snap.label}")
            return
        # one colour scale for the solutions of the analysis (cached; H follows from B)
        if getattr(self, "_snap_cache", (None,))[0] is not fs:
            steps = [{"b": s.b, "b_vec": s.b_vec, "a": s.a, "h": fs.h_vectors(s), "j": s.j} for s in fs.snapshots]
            self._snap_cache = (fs, steps, _quantity_ranges(steps))
        _, steps, self._ranges = self._snap_cache
        note = self._slice_note()
        self._show_quantity(fs.base, steps[k], snap.rotor_angle_mech,
                            f"({what}, {note + ', ' if note else ''}rotor at {snap.rotor_angle_mech:.2f}° mech.) – "
                            f"{snap.label}")

    def _demag_field(self, case, ratio: bool) -> FieldData:
        """Demagnetisation views of a load case, only the magnets coloured: the field against the magnetisation
        H_d = −H_∥ (strongest over the positions), or its ratio to the knee field H_d/H_k – red above the upper colour
        limit (1 = the knee at the magnet temperature; the slider moves it)."""
        from ..femm.demag import demag_results

        res, ev = demag_results(self.study)[0], self.demag
        h_d = ev.hk - case.margin  # = −min H_∥ over the positions [A/m]
        share, angle = case.demag_share, res.rotor_angles[0]
        where = f"{case.label}, {res.temp:g} °C"
        n, k = int(getattr(res, "skew_slices", 1) or 1), self._slice()
        raw = getattr(res.cases.get(case.name), "hpar", None)
        if n > 1 and k is not None and raw is not None and len(raw) % n == 0:
            # a skewed rotor: the chosen slice's positions only (the rows of the case are slice by slice)
            from ..femm.demag import demagnetised_share

            rows = len(raw) // n
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # (a sample point without a value: NaN)
                hmin = np.nanmin(np.asarray(raw[k * rows:(k + 1) * rows], dtype=float), axis=0)
            h_d = -hmin
            share = float(demagnetised_share(hmin, res.areas, ev.hk))
            angle = res.rotor_angles[k * rows]
            where += f", {self._slice_note()}"
        values = np.full(res.base.n_elements, np.nan)
        if ratio:
            values[res.elements] = h_d / ev.hk
            fd = _sector_field(res.base, angle, values, {}, self._outlines(), periodic=True,
                               full=self._full())
            state = (f"{100 * share:.2f} % above the knee" if share > 0
                     else "nowhere above the knee")
            fd.update(key="demag_ratio", label="H_d/H_k", unit="–", cmap="Blues", over_color="#DC2626",
                      nan_color=NO_VALUE_COLOR, outline_color="black", auto_range=(0.0, 1.0),
                      data_range=(0.0, max(1.5, float(np.nanmax(values)))),
                      title=f"H_d/H_k – {where}: {state} (red: above the upper limit, 1 = knee)")
        else:
            values[res.elements] = h_d / 1e3
            fd = _sector_field(res.base, angle, values, {}, self._outlines(), periodic=True,
                               full=self._full())
            fd.update(key="demag_field", label="H_d", unit="kA/m", cmap="viridis", nan_color=NO_VALUE_COLOR,
                      outline_color="black",
                      auto_range=(min(0.0, float(np.nanmin(values))), float(np.nanmax(values))),
                      title=f"H_d = −H_∥ (strongest over the positions) – {where}, H_k = {ev.hk / 1e3:.0f} kA/m")
        return FieldData(**fd)

    def _show_quantity(self, base, step: dict, rotor_angle: float, where: str) -> None:
        """The selected field quantity of one solution (``step``: its per-element arrays, see _step_of)."""
        q = self.quantity_combo.currentData() or "B"
        text, label, unit, cmap, signed = QUANTITIES[q]
        name = text.split(" – ")[1]
        values, extra = _quantity_values(base, step, q)
        if values is None:
            self._show_none(f"The {name} is not in these results (older version) – run the analysis "
                                       "again.")
            return
        rng = self._ranges.get(q, {})
        sw = self._sweep()
        extent = self._rotation_extent(sw) if sw is not None and sw.base is base else None
        fd = _sector_field(base, rotor_angle, values, extra, self._outlines(), step.get("a"),
                           periodic=self.rotor_periodic, extent=extent, signed=signed, full=self._full())
        fd.update(key=q, label=label, unit=unit, cmap=cmap, title=f"{name.capitalize()} {label} {where}",
                  auto_range=rng.get("auto"), a_max=self._ranges.get("A", {}).get("abs"),
                  data_range=rng.get("data"))
        self._show_fd(FieldData(**fd))

    def _rotation_extent(self, sw):
        """View of the moving-rotor animation: everything the turning rotor and the stator cover (cached)."""
        if self.rotor_periodic or sw is None:
            return None
        key = (sw, len(sw.rotor_angle_mech))  # (the sweep itself: an id() may be reused by a later one)
        cached = getattr(self, "_extent_cache", None)
        if cached is not None and cached[0][0] is sw and cached[0][1] == key[1]:
            return cached[1]
        from ..femm.model import ROTOR_GROUPS

        base = sw.base
        nodes0 = base.nodes_unrotated
        rotor = np.unique(base.elements[np.isin(base.element_groups, ROTOR_GROUPS)])
        pts = [nodes0]
        for ang in np.linspace(float(np.min(sw.rotor_angle_mech)), float(np.max(sw.rotor_angle_mech)), 9):
            c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            pts.append(nodes0[rotor] @ np.array([[c, s], [-s, c]]))
        allp = np.vstack(pts)
        (x0, y0), (x1, y1) = allp.min(axis=0), allp.max(axis=0)
        m = 0.03 * max(x1 - x0, y1 - y0)
        extent = ((x0 - m, x1 + m), (y0 - m, y1 + m))
        self._extent_cache = (key, extent)
        return extent

    def set_rotor_periodic(self, periodic: bool) -> None:
        """Display option: rotor of a sector model kept in the sector (periodic) or turning out of it."""
        if periodic != self.rotor_periodic:
            self.rotor_periodic = periodic
            if self.study is not None:
                self.field_view.data = None  # different mesh layout: rebuild
                self._draw_field_view()

    def _sweep(self):
        """The rotor sweep of the shown field view (rotation or open circuit) – of the chosen skew slice –, else
        None."""
        sw = self._full_sweep()
        k = self._slice()
        slices = getattr(sw, "skew_slices", None) or []
        if k is None or k == len(slices) // 2 or k >= len(slices):  # (the middle slice: the sweep itself, in full)
            return sw
        return slices[k]

    def _full_sweep(self):
        """The rotor sweep of the shown field view (rotation or open circuit), else None."""
        s = self.study
        if s is None:
            return None
        view = self.view_combo.currentText()
        if view == VIEW_ROTATION:
            return s.rotation
        if view == VIEW_OC:
            return getattr(s, "open_circuit", None)
        return None

    # ------------------------------------------------------------------ skew slices
    def _skew_offsets(self) -> tuple:
        """Rotor angles of the skew slices of the solved model [° mech] (() without skew)."""
        from ..femm import skew

        offs = skew.offsets(getattr(self.study, "model", None)) if self.study is not None else ()
        return offs if len(offs) >= 2 else ()

    def _slice(self) -> int | None:
        """The skew slice chosen for the field views (None: not skewed, or a view without slices)."""
        if not getattr(self, "_slice_shown", False):  # (set with the menu: isVisible is False while hidden)
            return None
        k = self.slice_combo.currentIndex()
        return k if 0 <= k < len(self._skew_offsets()) else None

    def _slice_offset(self, model=None) -> float:
        """Rotor angle of the shown slice against the unskewed rotor [° mech] (the middle one by default; 0 without
        skew)."""
        offs = self._skew_offsets()
        k = self._slice()
        if k is not None and offs:
            return float(offs[k])
        return _skew_middle(model if model is not None else getattr(self.study, "model", None))

    def _slice_note(self) -> str:
        offs, k = self._skew_offsets(), self._slice()
        if not offs:
            return ""
        k = len(offs) // 2 if k is None else k
        return f"skew slice {k + 1}/{len(offs)}{' (middle)' if k == len(offs) // 2 else ''}"

    def _sync_slices(self, view: str) -> None:
        """The slice menu: shown for a skewed rotor in the views of the magnetic solutions (not the mechanics)."""
        offs = self._skew_offsets()
        on = bool(offs) and self._view_has_slices(view, len(offs))
        combo = self.slice_combo
        items = [f"Slice {k + 1}/{len(offs)}: rotor {o:+.2f}° mech." + (" (middle)" if k == len(offs) // 2 else "")
                 for k, o in enumerate(offs)]
        if [combo.itemText(i) for i in range(combo.count())] != items:
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            k = self._slice_choice if self._slice_choice is not None and self._slice_choice < len(items) else None
            combo.setCurrentIndex(len(items) // 2 if k is None else k)
            combo.blockSignals(False)
            fit_popup(combo)
        combo.setVisible(on)
        self._slice_shown = on  # (isVisible is False while the panel itself is hidden)

    def _view_has_slices(self, view: str, n: int) -> bool:
        """The results of ``view`` hold the fields of each of the ``n`` skew slices (results of older versions kept
        the middle slice's only – no menu then)."""
        s = self.study
        if s is None or not view:
            return False
        if view == VIEW_STATIC:
            return len(getattr(s.static, "skew_statics", None) or []) == n
        if view in (VIEW_ROTATION, VIEW_OC):
            return len(getattr(self._full_sweep(), "skew_slices", None) or []) == n
        if view in self._demag_views:
            if self._demag_shown_quantity(view) in DEMAG_QUANTITIES:  # (the magnets: every slice's positions)
                from ..femm.demag import demag_results

                return int(getattr(demag_results(s)[0], "skew_slices", 1) or 1) == n
            fs = getattr(_snapshot_owner(s, "demag"), "fields", None)
            return len(getattr(fs, "slices", None) or []) == n
        if view in SNAPSHOT_VIEWS:
            fs = getattr(_snapshot_owner(s, SNAPSHOT_VIEWS[view][0]), "fields", None)
            return len(getattr(fs, "slices", None) or []) == n
        if view in (VIEW_LOSS, VIEW_SL, VIEW_WD, VIEW_PM):
            return len(getattr(self.losses, "skew_parts", None) or []) == n
        return False

    def _step_at(self, sw, k: int) -> dict:
        """The fields of position ``k`` of the rotation ``sw`` (:func:`_rotation_step`). A skew slice keeps B and A
        only: H follows from its B with the materials of the solution (as at every further position of a rotation),
        J from the rotation itself – the stator currents are the same in every slice (cached per slice)."""
        step = _rotation_step(sw, k)
        if step["h"] is not None and step["j"] is not None:
            return step
        cache = getattr(self, "_slice_steps", None)
        if cache is None or cache[0] is not sw:
            from ..femm.runner import _HFromB

            self._slice_steps = cache = (sw, _HFromB(sw.base.model, sw.base), {})
        _, h_of, done = cache
        if k not in done:
            if step["h"] is None and step["b_vec"] is not None and h_of.ok:
                step["h"] = h_of(step["b_vec"])
            full = self._full_sweep()
            if step["j"] is None and full is not None and full is not sw:
                step["j"] = _rotation_step(full, k)["j"] if k < len(full.torque) else None
            done[k] = step
        return done[k]

    def _slice_changed(self, k: int) -> None:
        if k >= 0:
            self._slice_choice = k
            self._draw_field_view()

    def _on_slider(self, k: int) -> None:
        if self.slider.isSliderDown():
            self._set_position_label(k)
            self._slider_timer.start()
        else:
            self._show_position(k)

    def _set_position_label(self, k: int) -> None:
        sw = self._sweep()
        if sw is not None:
            self.pos_label.setText(f"{sw.angle_el[k]:.1f}° el. &nbsp; <b>T = {sw.torque[k]:.4g} Nm</b>")
            self.pos_label.setToolTip(f"Position {k + 1} of {len(sw.torque)}")

    def _show_position(self, k: int) -> None:
        self._slider_timer.stop()
        sw = self._sweep()
        if sw is None or self._period_quantity():  # (a statistic over the period: no position)
            return
        off = self._slice_offset(sw.model)  # a skewed rotor: the slice at its own angle
        note = self._slice_note()
        self._show_quantity(sw.base, self._step_at(sw, k), sw.rotor_angle_mech[k] + off,
                            f"at rotor position {sw.rotor_angle_mech[k] + off:.2f}° mech." + (f" ({note})" if note else ""))
        self._set_position_label(k)

    def _toggle_play(self, on: bool) -> None:
        self._sync_play()
        if on:
            self._timer.start()
        else:
            self._timer.stop()

    # ------------------------------------------------------------------ export
    def _export(self) -> None:
        if self.study is None or self._export_blocked("Export CSV"):
            return
        tables = self._export_tables("Export CSV")
        if tables is None:
            return
        tables = self._choose_tables("Export CSV", tables)
        if tables is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export results to folder")
        if not folder:
            return
        names = export_files(tables)
        earlier = previous_export_files(folder)
        existing = sorted(n for n in set(names) | earlier if os.path.exists(os.path.join(folder, n)))
        if existing:  # a folder used before: say what is replaced (and removed) before anything is written
            stale = sorted(set(existing) - set(names))
            msg = (f"The folder already holds {len(existing)} of these export files ({_short_list(existing)}). "
                   "Replace them?")
            if stale:
                msg += (f"\n\nThe earlier export also wrote {len(stale)} files this one does not ({_short_list(stale)}): "
                        "they are removed, so the folder holds one consistent export.")
            if QMessageBox.question(self, "Export CSV", msg) != QMessageBox.StandardButton.Yes:
                return
        try:
            written = write_csv_tables(folder, tables, self.type_id)
        except OSError as e:
            self._export_failed("Export CSV", "The CSV files could not be written", e)
            return
        self.set_status(f"Exported {len(written)} files to {folder} (export_info.txt says what each holds)", "ok")

    def _export_tables(self, title: str):
        """The tables of the exports (None after an error, which is shown)."""
        try:
            return export_tables(self.study, self.type_id, self.losses, self.torque_speed, self.effmaps, self.mech,
                                 getattr(self, "demag", None), self.machine, profile_result=self.profile_result,
                                 profile_extra=self._profile_extra()[1])
        except Exception as e:  # noqa: BLE001 – shown, not raised
            self._export_failed(title, "The results could not be prepared for the export", e)
            return None

    def _profile_extra(self) -> tuple[str, dict | None]:
        """More quantities along the load profile for the export, computed by other analyses: (title of their group in
        the export dialog, key -> (label, unit, values at every sample) or None): the temperatures of the thermal
        model along the profile."""
        from ..thermal.analysis import cycle_series

        return "Thermal model along the profile", cycle_series(getattr(getattr(self, "thermal", None), "cycle", None))

    def _choose_tables(self, title: str, tables):
        """The tables the user chooses in the export dialog: by analysis, and the quantities of the load profile
        (None: cancelled). Only the summary and no load profile: nothing to choose, no dialog. The choice is kept
        for the next export."""
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QDialog

        from .results_export_dialog import ResultsExportDialog

        groups = export_groups(tables)
        res = self.profile_result
        extra_title, extra = self._profile_extra()
        quantities = None
        if res is not None and any(t.name == "load_profile" for t in tables):
            from ..loadprofile import export_quantities

            quantities = export_quantities(res.profile, res, extra)
        if len(groups) < 2 and quantities is None:
            return tables
        settings = QSettings("TorqueForge", "TorqueForge")

        def saved(key, allowed):
            v = settings.value(key, None)
            if v is None:
                return None
            v = [v] if isinstance(v, str) else list(v)
            # (a key new since then – e.g. an analysis exported for the first time – stays ticked)
            seen = settings.value(key + "_offered", None)
            seen = set([seen] if isinstance(seen, str) else seen or [])
            return [k for k in allowed if k in v or k not in seen]

        dlg = ResultsExportDialog(title, groups, quantities,
                                  saved("results_export_analyses", [g[0] for g in groups]),
                                  saved("results_export_profile_keys", list(quantities or {})), self,
                                  extra_title=extra_title, extra_keys=list(extra or {}))
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        analyses, keys = dlg.selected(), dlg.selected_quantities()
        dlg.deleteLater()  # (a child of this panel: it would stay until the program ends)
        if not accepted:
            return None
        for key, chosen, offered in (("results_export_analyses", analyses, [g[0] for g in groups]),
                                     ("results_export_profile_keys", keys, list(quantities or {}))):
            if chosen is not None:
                old = settings.value(key + "_offered", None)
                old = set([old] if isinstance(old, str) else old or [])
                prev = settings.value(key, None)
                prev = set([prev] if isinstance(prev, str) else prev or [])
                # (what was not offered now keeps its earlier choice)
                settings.setValue(key, [*chosen, *sorted((prev & old) - set(offered))])
                settings.setValue(key + "_offered", sorted(old | set(offered)))
        try:
            return select_tables(tables, analyses, res, keys, extra)
        except Exception as e:  # noqa: BLE001 – shown, not raised
            self._export_failed(title, "The results could not be prepared for the export", e)
            return None

    def _export_xlsx(self) -> None:
        """The tables of the CSV export as one Excel workbook: opens with numbers in every language setting."""
        if self.study is None or self._export_blocked("Export Excel"):
            return
        tables = self._export_tables("Export Excel")
        if tables is None:
            return
        tables = self._choose_tables("Export Excel", tables)
        if tables is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Excel", "results.xlsx", "Excel workbook (*.xlsx)")
        if not path:
            return
        if not path.lower().endswith(".xlsx"):
            path += ".xlsx"
        try:
            write_xlsx_tables(path, tables, self.type_id)
        except (OSError, ValueError) as e:
            self._export_failed("Export Excel", "The workbook could not be written", e)
            return
        self.set_status(f"Exported {len(tables)} tables to {path} (sheet “info” says what each holds)", "ok")

    def _export_failed(self, title: str, what: str, e: Exception) -> None:
        """An export that failed: the status and a message say which file and why (e.g. open in Excel)."""
        where = getattr(e, "filename", None)
        cause = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
        text = f"{what}{f': {where}' if where else ''}\n{cause}"
        if isinstance(e, PermissionError):
            text += "\n\nIs the file open in another program (e.g. Excel), or is the folder write-protected?"
        text += path_length_hint(where, e) if isinstance(where, str) else ""  # (a path over 259 characters)
        self.set_status(f"{what}{f' ({where})' if where else ''}: {cause}", "error")
        QMessageBox.warning(self, title, text)

    def show_field_view(self, view: str, three_d: bool = False) -> None:
        """The Fields tab with the field view ``view`` (from "Show 2D Fields" / "Show 3D Fields" of a graph): on the
        cross-section, or on the 3D model (``three_d``, where offered)."""
        if self.view_combo.findText(view) < 0:
            return
        with QSignalBlocker(self.view_combo):
            self.view_combo.setCurrentText(view)
        with QSignalBlocker(self.dim_group):
            self.set_field3d_on(three_d)
        if self._field3d is not None:
            self.field_stack.setCurrentWidget(self._field3d[0] if self.field3d_on() else self.field_view)
        self.field_view.data = None
        self.tabs.setCurrentIndex(self._field_index)
        self._draw_field_view()

    def show_field_tab(self) -> None:
        """Bring the field plot to the front (after a run), if there is a field view to show."""
        if self._views_all:
            self.tabs.setCurrentIndex(self._field_index)

    def show_analysis(self, key: str) -> None:
        """Bring the results of the analysis ``key`` (``analysis_style`` key of an Analyses card) to the front: its
        own tab where it has one, else the data table at its section."""
        tab = {"rotation": "single", "open_circuit": "single", "static": "single", "fluxmap": "fluxmap",
               "torque_speed": "torque_speed", "load_profile": "load_profile", "mechanics": "mechanics",
               "simmodel": "simmodel"}.get(key)
        index = (self._eff_index if key == "effmap" else self._demag_index if key in DEMAG_KEYS
                 else self._graph_tabs.get(tab, -1) if tab is not None else -1)
        if index >= 0 and self.tabs.isTabVisible(index):
            self.tabs.setCurrentIndex(index)
            return
        self.tabs.setCurrentIndex(0)  # the data table, at the analysis' section if it has one
        combo = self.section_combo
        for i in range(combo.count()):
            if analysis_of(combo.itemText(i)) == key:
                combo.setCurrentIndex(i)
                break

    def _shown_figure(self) -> tuple[Figure | None, str]:
        """Figure of the result tab shown now and a name for it (None in the table)."""
        i = self.tabs.currentIndex()
        if self._shown_graph_cat() is not None:
            item = self.graph_list.currentItem()
            return (self.graph_fig, item.text()) if item is not None else (None, "")
        if self._shown_field_host() is not None and self.field3d_on():
            return None, ""  # (the 3D model: no figure)
        if self._shown_field_host() is not None:
            self.field_canvas.finish_render()  # (a frame being rendered: done before the figure is saved)
            return self.field_fig, self.view_combo.currentText() or "Field"
        if i == self._eff_index:
            view = self.eff_tabs.currentWidget()
            if view is None:
                return None, ""
            name = self.eff_tabs.tabText(self.eff_tabs.currentIndex())
            combo = getattr(view, "combo", None)
            return view.fig, f"Efficiency map – {name}" + (f" – {combo.currentText()}" if combo is not None else "")
        return None, ""

    def _export_figure(self) -> None:
        if self._export_blocked("Export Figure"):
            return
        fig, name = self._shown_figure()
        if fig is None:
            self.set_status("Choose a graph, the field plot or an efficiency map to export it (the table: Export CSV).",
                            "warn")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Figure", _file_name(name) + ".png",
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if path:
            try:
                fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
            except (OSError, ValueError) as e:
                self._export_failed("Export Figure", "The figure could not be written", e)
                return
            self.set_status(f"Figure written to {path}", "ok")

    def _export_all(self) -> None:
        """Every graph, every quantity of every efficiency map tab, the loss map and the field plot as PNG files."""
        if self.study is None or self._export_blocked("Export All Plots"):
            return
        folder = QFileDialog.getExistingDirectory(self, "Export all plots to folder")
        if not folder:
            return
        written, failed = [], []

        def save(name: str, draw) -> None:
            fig = Figure(figsize=(10, 6.5), layout="constrained")
            try:
                draw(fig)
                title_case_figure(fig)
                path = os.path.join(folder, _file_name(name) + ".png")
                fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
                written.append(path)
            except Exception as e:  # noqa: BLE001 – one failing plot does not stop the others
                failed.append(f"{name}: {e}")

        for k, (name, draw) in enumerate(self._graphs_all, start=1):
            self.set_status(f"Exporting graph {k}/{len(self._graphs_all)}: {name}", "info")
            if "crange" in self._graph_opts.get(name, set()):  # a graph with a colour range: as it is set
                save(f"{k:02d} {name}", lambda fig, d=draw, n=name: d(fig, self._graph_limits.get(n)))
            else:
                save(f"{k:02d} {name}", draw)
        for t in range(self.eff_tabs.count()):
            view, tab = self.eff_tabs.widget(t), self.eff_tabs.tabText(t)
            if isinstance(view, _MapView):
                y = view.y_axis.currentData() or "torque"
                for q in range(view.combo.count()):
                    key, label = view.combo.itemData(q), view.combo.itemText(q)
                    save(f"Efficiency map – {tab} – {label}", lambda fig, v=view, k=key, y=y: v.draw_into(fig, k, y))
            elif isinstance(view, _LossMapView):
                save(f"Efficiency map – {tab} at {view.speed.currentText()} rpm",
                     lambda fig, v=view: plots.plot_loss_map(fig, v._lm, v._core, v.speed.currentData()))
        if self.view_combo.count():  # the field plot as it is shown (position, quantity, colour range)
            name = f"Field – {self.view_combo.currentText()}"
            try:
                path = os.path.join(folder, _file_name(name) + ".png")
                self.field_canvas.finish_render()
                self.field_fig.savefig(path, dpi=200, facecolor=self.field_fig.get_facecolor())
                written.append(path)
            except Exception as e:  # noqa: BLE001 – reported with the others
                failed.append(f"{name}: {e}")
        if not written and failed:
            self.set_status(f"No plot could be written to {folder}: {failed[0]}", "error")
            QMessageBox.warning(self, "Export All Plots", f"No plot could be written to {folder}:\n\n"
                                + "\n".join(failed[:5]) + ("\n…" if len(failed) > 5 else ""))
            return
        msg = f"Exported {len(written)} plots to {folder}"
        if failed:
            msg = f"Exported {len(written)} plots to {folder} – {len(failed)} failed: " + "; ".join(failed)
        self.set_status(msg, "warn" if failed else "ok")

    def _open_folder(self) -> None:
        if self.study is not None:
            from ..femm.runner import default_workdir

            # (a stored study names its file without the folder)
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.study.fem_file) or default_workdir()))


def _short_list(names: list[str], n: int = 4) -> str:
    return ", ".join(names[:n]) + (f", … ({len(names) - n} more)" if len(names) > n else "")


def _file_name(name: str) -> str:
    """A file name (without extension) from a plot title."""
    return re.sub(r"[^\w\-.,() ]+", "_", name).strip(" _.") or "plot"


_NODAL_SOLVERS: dict = {}  # mesh id -> factorised normal equations of the centroid -> node map


def nodal_average(elements: np.ndarray, areas: np.ndarray | None, values: np.ndarray, n_nodes: int) -> np.ndarray:
    """Node values of a first-order field from its element (centroid) values: FEMM gives A_z per element as the
    mean of its three node values, so the node values follow from the least-squares problem
    min ‖M·a − a_elem‖ (M: 1/3 per element node). The normal equations are factorised once per mesh (a few
    ms per solve afterwards); a tiny regularisation keeps them regular."""
    from scipy.sparse import csc_matrix, identity
    from scipy.sparse.linalg import splu

    key = (id(elements), len(elements), n_nodes)
    entry = _NODAL_SOLVERS.get(key)
    if entry is None or entry[0] is not elements:
        rows = np.repeat(np.arange(len(elements)), 3)
        M = csc_matrix((np.full(rows.size, 1.0 / 3.0), (rows, elements.ravel())), shape=(len(elements), n_nodes))
        lu = splu(csc_matrix(M.T @ M + 1e-10 * identity(n_nodes)))
        entry = (elements, M, lu)
        _NODAL_SOLVERS.clear()  # one mesh at a time
        _NODAL_SOLVERS[key] = entry
    _, M, lu = entry
    return lu.solve(M.T @ np.asarray(values, dtype=float))


def skew_slices(model) -> int:
    """Slices of a rotor step skew (0 without skew)."""
    from ..femm import skew

    offs = skew.offsets(model)
    return len(offs) if len(offs) >= 2 else 0


def _skew_middle(model) -> float:
    """Rotor angle of the middle skew slice – the one the field views show – against the unskewed rotor [° mech]
    (0 without skew; ≠ 0 for an even number of slices)."""
    from ..femm import skew

    offs = skew.offsets(model)
    return float(skew.middle(list(offs))) if len(offs) >= 2 else 0.0


def _step_of(res) -> dict:
    """Per-element arrays of one magnetic solution (missing ones None: results of an older version)."""
    return {"b": res.b_elements, "b_vec": res.b_vectors, "a": getattr(res, "a_elements", None),
            "h": getattr(res, "h_vectors", None), "j": getattr(res, "j_elements", None)}


def _rotation_step(sw, k: int) -> dict:
    def at(name):
        steps = getattr(sw, name, None) or []
        return steps[k] if k < len(steps) else None

    b, b_vec = at("b_steps"), at("b_vec_steps")
    if b is None and b_vec is not None:  # a skew slice keeps B only (|B| follows from it)
        b = np.hypot(b_vec[:, 0], b_vec[:, 1])
    return {"b": b, "b_vec": b_vec, "a": at("a_steps"), "h": at("h_vec_steps"), "j": at("j_steps")}


def _case_key(label: str) -> str:
    """A load case of the demagnetisation check from its label – the same in the case list of the check ("Overcurrent
    (−i_d)") and in the labels of its kept fields ("Overcurrent: i_d = …", a hybrid excitation ", i_f = …")."""
    return re.split(r"[(:,]", label)[0].strip().lower()


def _period_stats(sw):
    """``(mean |B|, max |B|)`` over one electrical period of a rotation (:meth:`SweepResult.b_period_stats`); a skew
    slice keeps B only: from its B vectors."""
    stats = sw.b_period_stats()
    if stats is not None or not getattr(sw, "full_period", False) or not getattr(sw, "b_vec_steps", None):
        return stats
    b = np.array([np.hypot(v[:, 0], v[:, 1]) for v in sw.b_vec_steps], dtype=float)
    return b.mean(axis=0), b.max(axis=0)


def _quantity_values(base, step: dict, q: str):
    """``(values, read-out extras)`` of quantity ``q`` (keys of QUANTITIES); values None if not available.
    Vectors give their radial and tangential components in the read-out."""
    def polar(vec, name, unit, scale):
        c = base.element_centroids
        if vec is None or c is None or len(vec) != len(c):
            return {}
        # from the unrotated element position: vector and position turn together
        x, y = c[:, 0], c[:, 1]
        r = np.maximum(np.hypot(x, y), 1e-12)
        vx, vy = vec[:, 0] * scale, vec[:, 1] * scale
        return {f"{name}_r": ((vx * x + vy * y) / r, unit), f"{name}_θ": ((vy * x - vx * y) / r, unit)}

    if q == "B":
        return step["b"], polar(step["b_vec"], "B", "T", 1.0)
    if q == "H":
        h = step["h"]
        if h is None:
            return None, {}
        return np.hypot(h[:, 0], h[:, 1]) / 1e3, polar(h, "H", "kA/m", 1e-3)
    key = "a" if q == "A" else "j"
    v = step[key]
    return (None, {}) if v is None else (np.asarray(v, dtype=float) * (1e3 if q == "A" else 1.0), {})


def _quantity_ranges(steps: list[dict]) -> dict:
    """Colour ranges of every quantity over all ``steps`` (one scale for an animation): ``auto`` the default
    colour limits, ``data`` the extent of the range bar; ``abs`` (A) the |A| spanned by the flux lines."""
    out = {}
    b = [s["b"] for s in steps if s["b"] is not None]
    if b:
        all_b = np.concatenate(b)
        out["B"] = {"auto": (0.0, float(plots.field_norm(all_b).vmax)), "data": (0.0, float(all_b.max()))}
    h = [np.hypot(s["h"][:, 0], s["h"][:, 1]) / 1e3 for s in steps if s["h"] is not None]
    if h:
        all_h = np.concatenate(h)
        all_h = all_h[np.isfinite(all_h)]
        if len(all_h):
            out["H"] = {"auto": (0.0, float(np.percentile(all_h, 99.5))), "data": (0.0, float(all_h.max()))}
    for q, key, scale in (("A", "a", 1e3), ("J", "j", 1.0)):
        vals = [np.abs(np.asarray(s[key], dtype=float)) * scale for s in steps if s[key] is not None]
        if vals:
            m = float(np.nanmax(np.concatenate(vals))) or 1.0
            out[q] = {"auto": (-m, m), "data": (-m, m), "abs": m / scale}
    return out


def _sector_field(base, rotor_angle: float, values: np.ndarray, extra: dict, outlines, a_elements=None,
                  periodic: bool = True, extent=None, signed: bool = False, full: bool = False) -> dict:
    """Mesh, values and outlines of a magnetic solution with the rotor turned to ``rotor_angle`` for display.

    Full model: the rotor mesh is simply turned. Sector model: the rotor is turned by the angle modulo the
    sector angle and drawn a second time one sector further back, and the view is clipped to the sector –
    the field is (anti)periodic, so this is exactly the field of the turned rotor inside the modelled sector.
    Signed read-out quantities flip with every anti-periodic sector step. ``periodic=False``: the rotor of a
    sector model is simply turned (it moves out of the stator sector), the view keeps ``extent``.
    ``signed``: the values themselves flip like the signed read-out quantities (A_z, J_z).
    ``full``: the whole machine – the sector (stator sector, rotor sector turned to ``rotor_angle``) repeated around
    the axis, every copy turned by the sector angle and, anti-periodic, every other one with the opposite sign
    (exact: the field of the machine has this symmetry); no clipping, the rotor turns as a whole."""
    import math

    from ..femm.model import ROTOR_GROUPS

    model, groups, el = base.model, base.element_groups, base.elements
    sym = model.symmetry
    nodes0 = base.nodes_unrotated

    def turned(pts, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return pts @ np.array([[c, s], [-s, c]])

    rotor_el = np.isin(groups, ROTOR_GROUPS)
    rotor_nodes = np.unique(el[rotor_el])
    a_nodes = None
    if a_elements is not None and len(a_elements) == len(el):
        # rotor and stator separately: the AGE ring between them is not meshed, nodes are not shared
        a_nodes = nodal_average(el, base.element_areas, np.asarray(a_elements, dtype=float), len(nodes0))
    if full and sym.kind != "full":
        return _full_machine(nodes0, el, groups, rotor_nodes, rotor_angle, values, extra, outlines, a_nodes, sym,
                             signed, turned)
    if sym.kind == "full" or not periodic:
        nodes = nodes0.copy()
        nodes[rotor_nodes] = turned(nodes0[rotor_nodes], rotor_angle)
        return {"nodes": nodes, "elements": el, "values": values, "groups": groups, "extra": extra,
                "outlines": outlines, "rotor_angle_deg": rotor_angle, "a_nodes": a_nodes, "extent": extent}
    th = sym.angle_deg
    n = math.floor(rotor_angle / th + 1e-9)
    a = rotor_angle - n * th
    sign = -1.0 if sym.kind == "antiperiodic" else 1.0
    nodes = nodes0.copy()
    nodes[rotor_nodes] = turned(nodes0[rotor_nodes], a)
    idx = np.full(len(nodes0), -1)
    idx[rotor_nodes] = len(nodes0) + np.arange(len(rotor_nodes))
    nodes = np.vstack([nodes, turned(nodes0[rotor_nodes], a - th)])  # the copy one sector back
    elements = np.vstack([el, idx[el[rotor_el]]])
    flip = np.where(rotor_el, sign**n, 1.0)
    out_extra = {k: (np.concatenate([v * flip, v[rotor_el] * sign ** (n + 1)]), u) for k, (v, u) in extra.items()}
    if outlines is not None:
        rotor, stator = outlines

        def on_edge(ln):  # the sector cuts of the rotor are no region borders once it is turned
            ang = np.degrees(np.arctan2(ln[:, 1], ln[:, 0]))
            return bool(np.all(np.abs(ang) < 1e-4) or np.all(np.abs(ang - th) < 1e-4))

        rotor = [ln for ln in rotor if not on_edge(ln)]
        outlines = (rotor + turned_lines(rotor, -th), stator)
    if a_nodes is not None and len(a_nodes) == len(nodes0):  # A flips with the field
        a_rot = np.ones(len(nodes0))
        a_rot[rotor_nodes] = sign**n
        a_nodes = np.concatenate([a_nodes * a_rot, a_nodes[rotor_nodes] * sign ** (n + 1)])
    else:
        a_nodes = None
    if signed:
        values = np.concatenate([values * flip, values[rotor_el] * sign ** (n + 1)])
    else:
        values = np.concatenate([values, values[rotor_el]])
    return {"nodes": nodes, "elements": elements, "values": values,
            "groups": np.concatenate([groups, groups[rotor_el]]), "extra": out_extra, "outlines": outlines,
            "rotor_angle_deg": a, "clip_deg": th, "a_nodes": a_nodes}


def _full_machine(nodes0, el, groups, rotor_nodes, rotor_angle, values, extra, outlines, a_nodes, sym, signed,
                  turned) -> dict:
    """The field of a sector model repeated around the axis (see :func:`_sector_field`, ``full``)."""
    th, reps = sym.angle_deg, int(sym.repeats)
    sign = -1.0 if sym.kind == "antiperiodic" else 1.0
    nodes = nodes0.copy()
    nodes[rotor_nodes] = turned(nodes0[rotor_nodes], rotor_angle)
    n = len(nodes0)
    signs = sign ** np.arange(reps)
    all_nodes = np.vstack([turned(nodes, k * th) for k in range(reps)])
    elements = np.vstack([el + k * n for k in range(reps)])
    vals = np.concatenate([values * sk for sk in signs]) if signed else np.tile(values, reps)
    out_extra = {k: (np.concatenate([v * sk for sk in signs]), u) for k, (v, u) in extra.items()}
    if a_nodes is not None and len(a_nodes) == n:
        a_nodes = np.concatenate([a_nodes * sk for sk in signs])
    else:
        a_nodes = None
    if outlines is not None:
        rotor, stator = outlines

        def inner(lines):  # the sector cuts are no region borders in the whole machine
            keep = []
            for ln in lines:
                off = ln[np.hypot(ln[:, 0], ln[:, 1]) > 1e-6]  # (a point on the axis lies on both cuts)
                ang = np.degrees(np.arctan2(off[:, 1], off[:, 0]))
                if not len(ang) or not (np.all(np.abs(ang) < 1e-4) or np.all(np.abs(ang - th) < 1e-4)):
                    keep.append(ln)
            return keep

        rotor, stator = inner(rotor), inner(stator)
        outlines = ([ln for k in range(reps) for ln in turned_lines(rotor, k * th)],
                    [ln for k in range(reps) for ln in turned_lines(stator, k * th)])
    return {"nodes": all_nodes, "elements": elements, "values": vals, "groups": np.tile(groups, reps),
            "extra": out_extra, "outlines": outlines, "rotor_angle_deg": rotor_angle, "a_nodes": a_nodes}


def _thermal_field(th, outlines, full: bool = False) -> FieldData | None:
    """The temperature field of the thermal cross-section at the operating point (the FE heat-flow mesh, the
    hottest axial slice; per element the mean of its nodes). ``full``: the sector repeated around the axis (the
    temperature repeats from sector to sector)."""
    import math

    from ..thermal.section_fe import REGION_LABELS

    op, sec = th.point, th.section
    if op is None or op.section_temps is None or sec is None or not getattr(sec, "nodes", np.zeros(0)).size:
        return None
    nodes = np.asarray(sec.nodes, float)
    el = np.asarray(sec.tri, int)
    t_nodes = np.asarray(op.section_temps, float)
    values = t_nodes[el].mean(axis=1)
    labels = np.array([REGION_LABELS.get(r, r.replace("_", " ").capitalize()) for r in sec.roles])
    regions = labels[np.asarray(sec.elem_region, int)]
    sector = float(sec.sector_deg)
    cond = [np.asarray(c, float) for c in ((getattr(sec, "conductors", None) or {}).get("outlines") or [])]
    if cond:  # the meshed conductors (round wires / hairpins) with the stator's outlines
        outlines = ([], cond) if outlines is None else (list(outlines[0]), list(outlines[1]) + cond)
    n_copy = max(1, round(360.0 / sector)) if full and sector < 359.9 else 1
    if n_copy > 1:
        nodes = np.vstack([turned_lines([nodes], k * sector)[0] for k in range(n_copy)])
        el = np.vstack([el + k * len(sec.nodes) for k in range(n_copy)])
        values, regions = np.tile(values, n_copy), np.tile(regions, n_copy)
        if outlines is not None:  # (the sector cuts are no region borders in the whole machine)
            def cut(ln):
                ang = np.degrees(np.arctan2(ln[:, 1], ln[:, 0]))
                return bool(np.all(np.abs(ang) < 1e-4) or np.all(np.abs(ang - sector) < 1e-4)
                            or np.all(np.abs(ang - sector + 360.0) < 1e-4))

            rotor, stator = ([ln for ln in part if not cut(ln)] for part in outlines)
            outlines = ([ln for k in range(n_copy) for ln in turned_lines(rotor, k * sector)],
                        [ln for k in range(n_copy) for ln in turned_lines(stator, k * sector)])
    n_sl = op.info.get("slices", 1)
    speed, torque = getattr(op, "speed_rpm", float("nan")), getattr(op, "torque", float("nan"))
    at = f"{speed:g} rpm" + (f", {torque:.1f} Nm" if math.isfinite(torque) else "")
    t_xy = np.asarray(sec.nodes, float)
    hot = []  # (x, y, label) of the hottest node of every region (in the solved sector), as the 2D graph had them
    for r, v in (getattr(op, "hotspots", None) or {}).items():
        k = sec.roles.index(r) if r in sec.roles else -1
        sel = np.asarray(sec.tri)[np.asarray(sec.elem_region) == k].ravel() if k >= 0 else []
        if len(sel):
            i = sel[np.argmax(t_nodes[sel])]
            name = "Stator conductors" if r == "winding" and cond else REGION_LABELS.get(r, r)
            hot.append((*t_xy[i], f"{name} {v:.0f} °C"))

    def decorate(ax):
        from matplotlib import patheffects

        halo = [patheffects.withStroke(linewidth=2.2, foreground="black")]  # (readable on the bright colours)
        span = float(np.ptp(t_xy, axis=0).max()) or 1.0
        placed = []
        for x, y, text in sorted(hot, key=lambda h: -h[1]):
            near = sum(1 for px, py in placed if math.hypot(x - px, y - py) < 0.06 * span)  # (labels one under another)
            placed.append((x, y))
            ax.plot(x, y, "x", color="white", ms=6, zorder=4, path_effects=halo)
            ax.annotate(text, (x, y), color="white", fontsize=7, xytext=(4, 4 - 10 * near), textcoords="offset points",
                        zorder=4, path_effects=halo)

    return FieldData(key="thermal", nodes=nodes, elements=el, values=values, label="T", unit="°C", cmap="inferno",
                     decorate=decorate,
                     title=f"Temperature at {at} (thermal OP), slice {op.slice_hot + 1}/{n_sl} – hottest",
                     regions=regions, outlines=outlines, outline_color="white",
                     auto_range=(float(np.nanmin(values)), float(np.nanmax(values))))


def turned_lines(lines, deg: float) -> list:
    import math

    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    rot = np.array([[c, s], [-s, c]])
    return [ln @ rot for ln in lines]


def _mech_stress_field(mr, ev: dict, full: bool = False) -> FieldData:
    """Von Mises stress of the centrifugal load at the evaluation speed (pole sector or whole rotor)."""
    import math

    from matplotlib.collections import LineCollection

    vm = mr.von_mises_at(ev["speed_rpm"]) / 1e6
    nodes, tri, v = plots._mech_full(mr, vm, mr.nodes) if full else (mr.nodes, mr.tri, vm)
    reps = round(360.0 / mr.sector_deg) if full else 1
    regions = np.tile(mr.region, reps)
    y = ev["yield"] / 1e6
    peak, k = mr.peak_von_mises(mr.stress_at(ev["speed_rpm"]), "iron")
    c = mr.nodes[mr.tri[k]].mean(axis=0)
    edges = mr.outlines()

    def decorate(ax):
        for j in range(reps):
            a = math.radians(j * mr.sector_deg)
            rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            # (white: the low stresses that fill most of the rotor are dark in the colour map – black edges vanished
            # there, in either theme)
            ax.add_collection(LineCollection(edges @ rot, colors="white", linewidths=0.4, alpha=0.6))
        ax.plot(*c, "w*", ms=12, mec="black", label=f"peak lamination {peak / 1e6:.0f} MPa (0.1 mm mean)")
        ax.legend(fontsize=8, loc="upper right")

    # the scale ends at the largest (0.1 mm-averaged) peak of all parts – not at the lamination yield, which would
    # saturate a sleeve or shaft far below their own strength (as plots.plot_mech_stress)
    peaks = [d["max"] / 1e6 for d in ev.get("regions", {}).values() if math.isfinite(d.get("max", math.nan))]
    top = float(max(peaks)) if peaks and max(peaks) > 0 else float(vm.max()) if vm.max() > 0 else 1.0
    return FieldData(key="vm", nodes=nodes, elements=tri, values=v, label="σ_vM", unit="MPa", regions=regions,
                     title=f"Von Mises stress{plots.mech_rotor(mr)} at {ev['speed_rpm']:.0f} rpm (centrifugal) – "
                           "safety factor "
                           f"{ev['safety']:.2f} (R_p0.2 = {y:.0f} MPa)", auto_range=(0.0, top), decorate=decorate)


def _mech_deformation_field(mr, ev: dict) -> FieldData:
    """Deformed rotor sector (exaggerated) coloured by the displacement magnitude (element mean)."""
    from matplotlib.collections import LineCollection

    u = mr.u_at(ev["speed_rpm"]) * 1e3  # [mm]
    mag = np.hypot(u[:, 0], u[:, 1]) * 1e3  # [µm]
    scale = 0.03 * mr.r_out / max(mag.max() / 1e3, 1e-12)
    edges = mr.outlines()
    return FieldData(
        key="u", nodes=mr.nodes + scale * u, elements=mr.tri, values=mag[mr.tri].mean(axis=1), label="|u|",
        unit="µm", regions=mr.region, auto_range=(0.0, float(mag.max())),
        title=(f"Displacement{plots.mech_rotor(mr)} at {ev['speed_rpm']:.0f} rpm (deformation × {scale:.0f}); radial "
               f"growth {ev['growth_max'] * 1e3:.1f} µm = {ev['growth_gap_pct']:.1f} % of the air gap"
               + plots.gap_growth_note(mr)),
        decorate=lambda ax: ax.add_collection(LineCollection(edges, colors="gray", linewidths=0.4, alpha=0.6,
                                                             linestyles=":")))
