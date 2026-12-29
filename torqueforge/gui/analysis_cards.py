"""The Analyses tab as a list: per analysis an arrow (what it does and its settings), its tick, its tile – grey until
ticked, then in its colour –, its name and its Run button (Results once it is done). While a run goes on, a ring round
the tile shows the share solved.

Only display: what an analysis solves is decided by the main window (``app.MainWindow``) as before. Everything here is
painted by the widgets themselves (no style sheet changes while a run reports its progress), so the progress of a run
costs a repaint of the ring and a label text – the window stays fluent."""

from __future__ import annotations

import math

import html
import re
import time

from PySide6.QtCore import (QEasingCurve, QObject, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from . import look, theme
from .analysis_style import STYLE, paint_badge

# card states
IDLE, QUEUED, RUNNING, DONE, FAILED = "idle", "queued", "running", "done", "failed"
# the names in the list (the titles of the results say more)
NAMES = {"static": "Single position", "rotation": "Rotor rotation", "open_circuit": "Open circuit",
         "fluxmap": "Flux map", "torque_speed": "Torque–speed envelope", "effmap": "Efficiency map",
         "load_profile": "Drive-cycle losses", "ac_losses": "AC winding losses", "demag": "Demagnetisation check",
         "demag_crit": "Critical current", "mechanics": "Centrifugal stresses", "thermal": "Thermal model",
         "simmodel": "Simulink model"}


def _ok_color() -> QColor:
    return QColor(theme.current().status["ok"][1])


class StatusRing(QWidget):
    """The tile of an analysis – grey while it is not ticked – and, during a run, the ring round it: dashed while
    queued, the share solved in the analysis colour while running (a turning arc while the share is not known), red
    where the run failed. The tile is a little smaller inside the ring. Changes are animated (≈ 0.25 s)."""

    clicked = Signal()

    def __init__(self, key: str, size: int = 38, parent: QWidget | None = None):
        super().__init__(parent)
        self.key = key
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._badge_size = size - 10
        self._color = QColor(STYLE[key][1])
        self.lit = True  # in its colour (ticked)
        self.state, self._share, self._target = IDLE, 0.0, 0.0
        self._known = True  # the share is known (else: the turning arc)
        self._angle = 0
        self._scale = 1.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(250)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self._zoom = QVariantAnimation(self)
        self._zoom.setDuration(250)
        self._zoom.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._zoom.valueChanged.connect(self._on_zoom)
        self._spin = QTimer(self)
        self._spin.setInterval(40)
        self._spin.timeout.connect(self._turn)

    def mousePressEvent(self, event) -> None:
        event.accept()  # (not a click on the row behind it)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()

    def set_lit(self, on: bool) -> None:
        if on != self.lit:
            self.lit = on
            self.update()

    def _on_zoom(self, value) -> None:
        self._scale = float(value)
        self.update()

    def _fit_tile(self) -> None:
        target = 0.8 if self.state in (QUEUED, RUNNING, FAILED) else 1.0
        self._zoom.stop()
        if self.isVisible() and abs(target - self._scale) > 1e-3:
            self._zoom.setStartValue(self._scale)
            self._zoom.setEndValue(target)
            self._zoom.start()
        else:
            self._scale = target

    def sizeHint(self) -> QSize:
        return self.size()

    def set_state(self, state: str, share: float | None = None) -> None:
        known = share is not None
        share = min(max(float(share or 0.0), 0.0), 1.0)
        if state == self.state and known == self._known and abs(share - self._target) < 1e-4:
            return
        new_run = state == RUNNING and self.state != RUNNING
        failed_at = self._share if state == FAILED else 0.0
        changed = state != self.state
        self.state, self._known = state, known
        if changed:
            self._fit_tile()
        if state == FAILED:
            self._anim.stop()
            self._share = self._target = failed_at
        elif state != RUNNING or new_run:
            self._anim.stop()
            self._share = self._target = share if state == RUNNING else (1.0 if state == DONE else 0.0)
        elif abs(share - self._target) > 1e-4 and abs(share - self._share) < 0.03 and not self._anim.state() == \
                QVariantAnimation.State.Running:  # (the estimate between reports: small steps 20 times a second)
            self._share = self._target = share
        elif abs(share - self._target) > 1e-4:
            self._target = share
            self._anim.stop()
            self._anim.setStartValue(self._share)
            self._anim.setEndValue(share)
            self._anim.start()
        spin = state == RUNNING and not known
        if spin and not self._spin.isActive():
            self._spin.start()
        elif not spin:
            self._spin.stop()
        self.update()

    def _on_anim(self, value) -> None:
        self._share = float(value)
        self.update()

    def _turn(self) -> None:
        if not self.isVisible():
            return
        self._angle = (self._angle + 10) % 360
        self.update()

    def paintEvent(self, _event) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = self.width()
        w = 2.6
        ring = QRectF(w / 2 + 0.3, w / 2 + 0.3, s - w - 0.6, s - w - 0.6)
        inner = self._badge_size * self._scale
        busy = self.state in (QUEUED, RUNNING, FAILED)
        paint_badge(p, self.key, QRectF((s - inner) / 2, (s - inner) / 2, inner, inner), self.lit or busy)
        if self.state == QUEUED:
            pen = QPen(QColor(t.muted if t.dark else "#A9B3C2"), 1.6, Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([1.6, 2.2])
            p.setPen(pen)
            p.drawEllipse(ring)
        elif busy:
            p.setPen(QPen(QColor(t.border), w))
            p.drawEllipse(ring)
            pen = QPen(QColor(t.status["error"][1]) if self.state == FAILED else self._color, w)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            if self._known or self.state == FAILED:
                share = max(self._share, 0.02 if self.state == RUNNING else 0.6 if not self._share else 0.02)
                p.drawArc(ring, 90 * 16, -round(share * 360 * 16))  # from the top, clockwise
            else:
                p.drawArc(ring, (90 - self._angle) * 16, -100 * 16)
        p.end()


class StatusPill(QWidget):
    """The state of an analysis beside its button: a green check mark when complete; in place of the button "70 %"
    while it runs, "Queued" while it waits, "Log" where the run failed (a click opens the log)."""

    clicked = Signal()
    _WIDE = 76

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.share = IDLE, None
        self.setFixedSize(0, 30)

    def set_state(self, state: str, share: float | None = None) -> None:
        share = None if share is None else math.floor(100 * share + 1e-9)
        if (state, share) == (self.state, self.share):
            return
        if state != self.state:
            self.setFixedWidth({DONE: 17, IDLE: 0}.get(state, self._WIDE))
            self.setCursor(Qt.CursorShape.PointingHandCursor if state == FAILED else Qt.CursorShape.ArrowCursor)
        self.state, self.share = state, share
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.state == FAILED:
            self.clicked.emit()

    def mousePressEvent(self, event) -> None:
        event.setAccepted(self.state == FAILED)

    def paintEvent(self, _event) -> None:
        if self.state == IDLE:
            return
        t = theme.current()
        p = QPainter(self)
        r = QRectF(self.rect())
        if self.state == DONE:
            p.drawPixmap(0, 6, look.icon_pixmap("check", t.status["ok"][1], 17, 2.0))
        elif self.state == FAILED:
            red = t.status["error"][1]
            p.drawPixmap(14, 7, look.icon_pixmap("warn", red, 16, 1.6))
            p.setPen(QColor(red))
            p.drawText(r.adjusted(36, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "Log")
        elif self.state == RUNNING:
            f = QFont(self.font())
            f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            p.setPen(QColor(t.text))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Running" if self.share is None else f"{self.share} %")
        else:
            p.setPen(QColor(t.muted))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Queued")
        p.end()


class _Name(QLabel):
    """The name of an analysis: a click ticks it, as on the tile; grey while it is not ticked."""

    clicked = Signal()

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("analysisName")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_lit(self, on: bool) -> None:
        if self.property("off") != (not on):
            self.setProperty("off", not on)
            self.style().unpolish(self)
            self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()


class Chevron(QToolButton):
    """The arrow that folds a card: a thin chevron in the muted text colour – pointing right while folded, down while
    open, turned in 0.15 s."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("chevron")
        self.setAutoRaise(True)
        self.setFixedSize(20, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._angle = 0.0  # 0: right, 90: down
        self._hover = False
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def set_open(self, open_: bool, animate: bool = True) -> None:
        target = 90.0 if open_ else 0.0
        self._anim.stop()
        if animate and self.isVisible() and abs(target - self._angle) > 0.5:
            self._anim.setStartValue(self._angle)
            self._anim.setEndValue(target)
            self._anim.start()
        else:
            self._angle = target
            self.update()

    def _on_anim(self, value) -> None:
        self._angle = float(value)
        self.update()

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(self.width() / 2, self.height() / 2)
        pen = QPen(QColor(t.text if self._hover else t.muted), 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.translate(c)
        p.rotate(self._angle)
        path = QPainterPath(QPointF(-1.75, -3.5))
        path.lineTo(QPointF(1.75, 0.0))
        path.lineTo(QPointF(-1.75, 3.5))
        p.drawPath(path)
        p.end()


class _Header(QWidget):
    """The head row of a card: a click on its free space folds the settings away or opens them."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class AnalysisCard(QFrame):
    """One analysis of the Analyses tab: a row with its tick (``head``: a form of one check box), its tile, its name and
    its buttons; what the analysis does (:meth:`set_about`), what it solves, its settings and its notes are the body
    (:meth:`add_body`), shown when the row is open. A click on the tile or the name ticks it, a click on the free space
    of the row and a click on its arrow are signalled (``head_clicked``, ``arrow_clicked``) – a :class:`CardAccordion`
    decides what opens; a card without one folds itself."""

    run_requested = Signal(str)  # the analysis key
    results_requested = Signal(str)
    collapsed_changed = Signal(str, bool)
    head_clicked = Signal(str)
    arrow_clicked = Signal(str)
    log_requested = Signal()

    def __init__(self, key: str, head: QWidget, runnable: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("analysisCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = _Header()
        self.header.setMinimumHeight(46)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(0)
        middle = Qt.AlignmentFlag.AlignVCenter
        self.chevron = Chevron()
        self.chevron.clicked.connect(self._arrow)
        hl.addWidget(self.chevron, 0, middle)
        hl.addSpacing(10)
        self.tick = head.findChild(QCheckBox) if runnable else None
        name = NAMES.get(key, STYLE[key][2])
        if self.tick is not None:
            self.tick.setProperty("bare", True)  # (its text: the name behind the tile)
            self.tick.setText("")
            self.tick.setAccessibleName(name)
            self.tick.toggled.connect(lambda _on: self._sync_tick())
            row = self.tick.parentWidget().layout()  # (the box alone, without the room for a unit and a help mark)
            row.setSpacing(0)
            for i in reversed(range(row.count())):
                if row.itemAt(i).spacerItem() is not None:
                    row.takeAt(i)
        head.setFixedSize(20, 30)
        hl.addWidget(head, 0, middle)
        hl.addSpacing(5)
        self.ring = StatusRing(key)
        hl.addWidget(self.ring, 0, middle)
        hl.addSpacing(9)
        self.name = _Name(name)
        hl.addWidget(self.name, 0, middle)
        for w in (self.ring, self.name):
            w.clicked.connect(self._toggle_tick)
        self.warning = QLabel()  # (a warning of the plan: its text in the tooltip)
        self.warning.setPixmap(look.icon_pixmap("warn", theme.current().status["warn"][1], 16))
        self.warning.setContentsMargins(8, 0, 0, 0)
        self.warning.hide()
        hl.addWidget(self.warning, 0, middle)
        hl.addStretch(1)
        self.summary = QLabel()  # what it solves: at the top of the open card, else the tooltip of the row
        self.summary.setObjectName("cardSub")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.summary.setMinimumWidth(80)
        self.pill = StatusPill()
        self.pill.clicked.connect(self.log_requested)
        hl.addWidget(self.pill, 0, middle)
        self.run_btn = QPushButton("Run")
        self.run_btn.setObjectName("cardRun")
        self.run_btn.setToolTip("Run only this analysis (the ticks of the others stay as they are)")
        self.run_btn.clicked.connect(lambda: self.run_requested.emit(self.key))
        self.results_btn = QPushButton("Results")
        self.results_btn.setObjectName("cardResults")
        self.results_btn.setToolTip("Show the results of this analysis")
        self.results_btn.clicked.connect(lambda: self.results_requested.emit(self.key))
        hl.addSpacing(10)
        for b in (self.run_btn, self.results_btn):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFixedSize(76, 30)
            hl.addWidget(b, 0, middle)
        self.results_btn.setVisible(False)
        self.run_btn.setVisible(runnable)
        self.runnable = runnable
        self.header.clicked.connect(self._head)
        outer.addWidget(self.header)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(30, 0, 0, 12)  # under the tick
        self.body_layout.setSpacing(6)
        self.about = QLabel()  # what the analysis does (the help text that was behind its "?")
        self.about.setObjectName("cardAbout")
        self.about.setWordWrap(True)
        self.about.setTextFormat(Qt.TextFormat.RichText)
        self.about.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.about.setMinimumWidth(80)
        self.about.setVisible(False)
        self.body_layout.addWidget(self.about)
        self.body_layout.addWidget(self.summary)
        self.summary.hide()
        outer.addWidget(self.body)
        self.collapsed = True
        self.body.setVisible(False)
        self.pinned = False  # opened with the arrow: stays open when another card is clicked
        self.accordion = None
        self.state, self._busy = IDLE, False
        self._sync_chevron(animate=False)
        self._sync_tick()

    # ------------------------------------------------------------------ the tick
    def ticked(self) -> bool:
        return self.tick is None or self.tick.isChecked()

    def _toggle_tick(self) -> None:
        if self.tick is not None and self.tick.isEnabled():
            self.tick.click()
        elif self.tick is None:
            self._head()

    def _sync_tick(self) -> None:
        """Grey until ticked (an analysis of the run going on: in its colour)."""
        on = self.ticked()
        self.ring.set_lit(on)
        self.name.set_lit(on or self.state in (QUEUED, RUNNING, FAILED))
        if self.run_btn.property("off") != (not on):
            self.run_btn.setProperty("off", not on)
            self.run_btn.style().unpolish(self.run_btn)
            self.run_btn.style().polish(self.run_btn)

    # ------------------------------------------------------------------ folding
    def add_body(self, widget: QWidget) -> None:
        self.body_layout.addWidget(widget)

    def set_about(self, text: str) -> None:
        """What the analysis does, at the top of the open card."""
        self.about.setText(text or "")
        self.about.setVisible(bool(text))

    def has_body(self) -> bool:
        return any(not self.body_layout.itemAt(i).widget().isHidden() for i in range(self.body_layout.count())
                   if self.body_layout.itemAt(i).widget() is not None)

    def set_collapsed(self, collapsed: bool, emit: bool = False) -> None:
        if collapsed:
            self.pinned = False
        if collapsed == self.collapsed:
            return
        self.collapsed = collapsed
        self.body.setVisible(not collapsed)
        self._sync_chevron()
        if emit:
            self.collapsed_changed.emit(self.key, collapsed)

    def toggle(self) -> None:
        self.set_collapsed(not self.collapsed, emit=True)

    def _head(self) -> None:
        (self.head_clicked.emit(self.key) if self.accordion is not None else self.toggle())

    def _arrow(self) -> None:
        (self.arrow_clicked.emit(self.key) if self.accordion is not None else self.toggle())

    def sync_body(self) -> None:
        """(The arrow is always shown – kept for the callers after the visibility of the rows changed.)"""
        self._sync_chevron(animate=False)

    def _sync_chevron(self, animate: bool = True) -> None:
        self.chevron.set_open(not self.collapsed, animate)
        self.chevron.setToolTip("Fold the card" if not self.collapsed else
                                "Open the card and keep it open (a click on the card opens it instead of the one "
                                "opened before)")

    # ------------------------------------------------------------------ state
    def set_summary(self, text: str, tooltip: str = "") -> None:
        if text != self.summary.text():
            self.summary.setText(text)
            self.header.setToolTip(text)
            self.warning.setVisible(text.endswith("warning"))
        self.summary.setVisible(bool(text))
        if tooltip != self.summary.toolTip():
            self.summary.setToolTip(tooltip)
            self.warning.setToolTip(tooltip)
        self._sync_tick()

    def set_state(self, state: str, share: float | None = None) -> None:
        changed = state != self.state
        self.state = state
        self.ring.set_state(state, share)
        self.pill.set_state(state, share if state == RUNNING else None)
        if changed:
            self._sync_buttons()
            self._sync_tick()

    def set_busy(self, busy: bool, in_run: bool = False) -> None:
        """A run is going on (``in_run``: this analysis is part of it): no new run from the card; the Results of an
        analysis that is not part of the run stay reachable."""
        if (busy, in_run) != (self._busy, getattr(self, "_in_run", False)):
            self._busy, self._in_run = busy, in_run
            self._sync_buttons()

    def _sync_buttons(self) -> None:
        if not self.runnable:
            return
        in_run = getattr(self, "_in_run", False)
        self.results_btn.setVisible(self.state == DONE)
        self.results_btn.setEnabled(not in_run)  # (solved, but the run goes on: shown when it has ended)
        self.run_btn.setVisible(self.state == IDLE and not in_run)
        self.run_btn.setEnabled(not self._busy)

    def refresh_theme(self) -> None:
        self.warning.setPixmap(look.icon_pixmap("warn", theme.current().status["warn"][1], 16))


class CardAccordion(QObject):
    """One card open at a time: a click on a card opens it and folds the card opened before by a click (a click on
    an open card folds it). A card opened with its arrow stays open, independent of the clicks, until its arrow (or a
    click on it) folds it."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.cards: list[AnalysisCard] = []
        self._open: AnalysisCard | None = None  # the card opened by a click

    def add(self, card: AnalysisCard) -> None:
        self.cards.append(card)
        card.accordion = self
        card.head_clicked.connect(lambda _k, c=card: self.clicked(c))
        card.arrow_clicked.connect(lambda _k, c=card: self.arrow(c))

    def clicked(self, card: AnalysisCard) -> None:
        if card.collapsed:
            prev = self._open
            if prev is not None and prev is not card and not prev.pinned:
                prev.set_collapsed(True, emit=True)
            card.set_collapsed(False, emit=True)
            self._open = card
        else:
            card.set_collapsed(True, emit=True)
            if self._open is card:
                self._open = None
        self.changed.emit()

    def arrow(self, card: AnalysisCard) -> None:
        if card.collapsed:
            card.set_collapsed(False, emit=True)
            card.pinned = True
        else:
            card.set_collapsed(True, emit=True)
        if self._open is card:
            self._open = None
        self.changed.emit()

    def set_all(self, collapsed: bool) -> None:
        """Every card folded (or every card open and kept open)."""
        for card in self.cards:
            card.set_collapsed(collapsed)
            card.pinned = not collapsed
        self._open = None
        self.changed.emit()


_LOG_KINDS = {"ok": "ok", "warn": "warn", "error": "error", "busy": "busy"}


def _plain(text: str) -> str:
    """A status text (maybe rich text) as one plain line."""
    text = re.sub(r"<br\s*/?>", " · ", text or "")
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


class RunLog(QFrame):
    """The log under the analyses: every message of the status line, with its time and in the colour of its kind –
    success green, warnings amber, errors red, a run's progress in the accent colour, the rest muted. The progress
    of a run updates its own line (no flood of lines). Folds to its head line (the last message: its tooltip)."""

    MAX_LINES = 400

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("runLog")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        head = _Header()
        head.setFixedHeight(40)
        head.setCursor(Qt.CursorShape.PointingHandCursor)
        h = QHBoxLayout(head)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(7)
        self.chevron = Chevron()
        self.chevron.clicked.connect(self.toggle)
        head.clicked.connect(self.toggle)
        h.addWidget(self.chevron)
        title = QLabel("<b>Log</b>")
        h.addWidget(title)
        self.last = QLabel(self)  # the last message while folded: the tooltip of the head
        self.last.hide()
        self.head = head
        h.addStretch(1)
        self.copy_btn = QPushButton("Copy")
        self.clear_btn = QPushButton("Clear")
        for b, tip in ((self.copy_btn, "Copy the log to the clipboard"), (self.clear_btn, "Empty the log")):
            b.setObjectName("linkBtn")
            b.setFlat(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            h.addWidget(b)
        self.copy_btn.clicked.connect(self.copy)
        self.clear_btn.clicked.connect(self.clear)
        v.addWidget(head)
        self.view = QTextEdit()
        self.view.setObjectName("logView")
        self.view.setReadOnly(True)
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.setStyleSheet("QTextEdit#logView { background:transparent; border:none; }")
        self.view.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSizeF(max(7.5, self.font().pointSizeF() * 0.88))
        self.view.setFont(mono)
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)  # (its lines, up to 150 px)
        v.addWidget(self.view)
        self.lines: list[tuple[str, str, str]] = []  # (time, text, kind)
        self.collapsed = True  # (the arrow opens the lines)
        self._render_timer = QTimer(self, singleShot=True, interval=80)  # (a run's progress: one render per burst)
        self._render_timer.timeout.connect(self._render)
        self.chevron.set_open(False, animate=False)
        self._sync()

    def add(self, text: str, kind: str = "idle") -> None:
        text = _plain(text)
        if not text:
            return
        kind = _LOG_KINDS.get(kind, "idle")
        stamp = time.strftime("%H:%M:%S")
        if self.lines and self.lines[-1][1] == text:
            return
        if kind == "busy" and self.lines and self.lines[-1][2] == "busy":  # the progress of a run: its own line
            self.lines[-1] = (self.lines[-1][0], text, kind)
        else:
            self.lines.append((stamp, text, kind))
            del self.lines[:-self.MAX_LINES]
        self._last = text
        self.last.setText(text if self.collapsed else "")
        self.head.setToolTip(text)
        if not self._render_timer.isActive():
            self._render_timer.start()

    def text(self) -> str:
        return "\n".join(f"{t}  {m}" for t, m, _k in self.lines)

    def copy(self) -> None:
        QApplication.clipboard().setText(self.text())

    def clear(self) -> None:
        self.lines = []
        self._last = ""
        self.last.setText("")
        self._render()

    def toggle(self) -> None:
        self.set_collapsed(not self.collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self.collapsed = collapsed
        self.chevron.set_open(not collapsed)
        self._sync()
        if not collapsed:
            self._render()

    def _sync(self) -> None:
        self.view.setVisible(not self.collapsed)
        self.last.setText(getattr(self, "_last", "") if self.collapsed else "")  # (open: the lines say it)

    def _render(self) -> None:
        if self.collapsed:
            return
        t = theme.current()
        colour = {"ok": t.status["ok"][1], "warn": t.status["warn"][1], "error": t.status["error"][1],
                  "busy": t.accent}
        rows = []
        n = len(self.lines)
        for i, (stamp, text, kind) in enumerate(self.lines):
            fg = colour.get(kind, t.text if i == n - 1 else t.muted)
            rows.append(f"<div style='margin:0'><span style='color:{t.muted}'>{stamp}</span>&nbsp;&nbsp;"
                        f"<span style='color:{fg}'>{html.escape(text)}</span></div>")
        self.view.setHtml("".join(rows) or f"<span style='color:{t.muted}'>No messages yet.</span>")
        doc = self.view.document()
        doc.setTextWidth(self.view.viewport().width())
        self.view.setFixedHeight(int(min(max(doc.size().height() + 6, 24), 150)))
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def refresh_theme(self) -> None:
        self._render()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self.collapsed and event.oldSize().width() != event.size().width():
            self._render_timer.start()  # (the wrapped lines: the height of the view)


class AnalysesHeader(QWidget):
    """Top of the Analyses tab: the title and how many analyses are selected or complete (what the ticked analyses
    solve: the tooltip)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)
        self.title = QLabel("Analyses")
        self.title.setObjectName("analysesTitle")
        v.addWidget(self.title)
        self.sub = QLabel()
        self.sub.setObjectName("hint")
        v.addWidget(self.sub)
        v.addSpacing(8)
        v.addWidget(look.hairline())

    def set_text(self, text: str, tooltip: str = "") -> None:
        if text != self.sub.text():
            self.sub.setText(text)
        if tooltip != self.sub.toolTip():
            self.sub.setToolTip(tooltip)


def solutions_text(n: int) -> str:
    return f"{n} solution{'s' if n != 1 else ''}"


def progress_text(done: int, total: int) -> str:
    """"45 % · 33 of 72 points" while an analysis runs."""
    share = done / total if total else 0.0
    return f"{math.floor(100 * share):.0f} % · {done} of {total} points"


def _ease(x: float) -> float:
    """Progress towards the next report: linear (as the time goes) up to 0.6, then slower and slower towards 1 (never
    reached: the report itself completes the step) – a solution that takes longer slows the ring down instead of
    stopping it."""
    return x if x < 0.6 else 0.6 + 0.4 * (1.0 - math.exp(-(x - 0.6) / 0.4))


class RunEstimate:
    """The share of every analysis of a run between the solver's reports, estimated from the time: drawing the model
    (``draw_seconds``, learnt from the earlier runs) and the solutions (``sec_per_solution`` per FEMM instance) on
    ``instances`` FEMM processes in parallel – so that the progress ring turns on instead of standing still between
    the solutions (one solution: a single step otherwise).

    Only display: it never runs ahead of the next report (a step stays below the solution that completes it), never
    goes back, and every report sets it to at least the solved share. The solver's queue is solved in the order its
    analyses were counted: the free instances are given to the first analyses with solutions left."""

    def __init__(self, instances: int, sec_per_solution: float, draw_seconds: float, now: float):
        self.n = max(1, int(instances))
        self.tau0 = min(60.0, max(0.02, float(sec_per_solution)))
        self.t_draw = min(60.0, max(0.1, float(draw_seconds)))
        self.t0 = now
        self.t_count: float | None = None  # first count of solutions: the model is drawn
        self.first: tuple[float, int] | None = None  # (time, solutions done) at the first solution done
        self.parts: dict[str, list] = {}  # part -> [done, total, time of its last report]
        self._shown: dict[object, float] = {}

    def report(self, part: str, done: int, total: int, now: float) -> None:
        if self.t_count is None:
            self.t_count = now
        old = self.parts.get(part)
        changed = old is None or old[0] != done
        self.parts[part] = [done, total, now if changed else old[2]]
        solved = sum(d for d, _t, _l in self.parts.values())
        if self.first is None and solved > 0:  # (the first solutions take longer: FEMM meshes, loads …)
            self.first = (now, solved)

    def drawn_seconds(self) -> float | None:
        """Time from the start to the first count of solutions (the next run's drawing time), None if not reached."""
        return None if self.t_count is None else self.t_count - self.t0

    def _tau(self, now: float) -> float:
        """Time of one solution per instance: learnt in this run from the solutions after the first ones, else the
        stored one."""
        done = sum(d for d, _t, _l in self.parts.values())
        total = sum(t for _d, t, _l in self.parts.values())
        if self.first is not None and done - self.first[1] >= 2:
            return min(60.0, max(0.02, (now - self.first[0]) * min(self.n, total) / (done - self.first[1])))
        return self.tau0

    def _slots(self) -> dict[str, int]:
        free, slots = self.n, {}
        for part, (done, total, _l) in self.parts.items():
            slots[part] = min(free, max(0, total - done))
            free -= slots[part]
        return slots

    def share(self, key, parts, now: float, expected: int = 0) -> float:
        """Estimated share 0 … < 1 of the analysis ``key`` solving ``parts`` (``expected``: its solutions as
        planned, until the solver has counted them)."""
        tau = self._tau(now)
        mine = [self.parts[p] for p in parts if p in self.parts]
        total = sum(t for _d, t, _l in mine) or max(1, int(expected))
        n = min(self.n, total)
        t_solve = tau * total / n
        if not mine:
            # drawing (or waiting behind the analyses before it): towards the end of the drawing time
            x = (now - self.t0) / self.t_draw if self.t_count is None else 0.0
            progress = self.t_draw * _ease(x)
        else:
            done = sum(d for d, _t, _l in mine)
            slots = self._slots()
            k = sum(slots.get(p, 0) for p in parts)
            last = max(l for _d, _t, l in mine)
            # k instances on it: k solutions in flight, done after ≈ τ (one each) – never ahead of them
            ahead = k * _ease((now - last) / tau) if k and done < total else 0.0
            progress = self.t_draw + (done + ahead) / total * t_solve
        share = min(progress / (self.t_draw + t_solve), 0.99)
        shown = max(self._shown.get(key, 0.0), share)
        self._shown[key] = shown
        return shown
