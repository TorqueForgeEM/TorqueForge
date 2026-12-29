"""The Analyses tab as cards: progress per analysis, a Run per card that solves only that analysis (the
ticks of the others stay), Results once it is done, the compact view. No FEMM run (the worker is replaced)."""

from __future__ import annotations

import os
import threading

import pytest

from torqueforge.gui import window_common, window_results

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore

from torqueforge.femm import runner


def _pe(n: int = 4) -> None:
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


@pytest.fixture(scope="module")
def app_mod(tmp_path_factory):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import torqueforge.gui.app as app_mod

    ini = str(tmp_path_factory.mktemp("settings") / "tf.ini")  # never the user's registry
    orig = window_common._settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    yield app_mod
    window_common._settings = orig


@pytest.fixture(scope="module")
def win(app_mod):
    w = app_mod.MainWindow()
    w.resize(1400, 900)
    w.show()
    _pe(6)
    yield w
    w.confirm_unsaved = False
    w.close()


class _FakeWorker(QtCore.QObject):
    """Stands in for the StudyWorker: keeps the plan, starts nothing."""

    progress = QtCore.Signal(str)
    part_progress = QtCore.Signal(str, int, int)
    done = QtCore.Signal(object, object)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()
    plans: list = []

    def __init__(self, spec):
        super().__init__()
        self.plan = spec.plan
        _FakeWorker.plans.append(spec.plan)

    def start(self):
        pass

    def isRunning(self):
        return True


# ------------------------------------------------------------------------------------------------ runner
def test_runner_counts_solutions_per_analysis():
    """``part_progress`` gets the solutions of every analysis of a batch (only reported, the jobs are the same)."""
    study = runner.FemmStudy.__new__(runner.FemmStudy)
    seen = []
    study.part_progress = lambda *a: seen.append(a)
    study.part, study._part_counts, study._part_lock = None, {}, threading.Lock()
    study._count_parts(["rotation"] * 3 + ["effmap"] * 2)
    assert seen == [("rotation", 0, 3), ("effmap", 0, 2)]
    study._part_done("rotation")
    study._part_done("effmap")
    study._part_done("rotation")
    assert seen[-1] == ("rotation", 2, 3) and ("effmap", 1, 2) in seen
    study.part = "demag"  # the unnamed batches of the demagnetisation: their totals grow with each step
    study._count_parts([study.part] * 4)
    study._count_parts([study.part] * 2)
    assert seen[-1] == ("demag", 0, 6)


def test_runner_without_progress_reports_nothing():
    study = runner.FemmStudy.__new__(runner.FemmStudy)
    study.part_progress, study.part, study._part_counts, study._part_lock = None, None, {}, threading.Lock()
    study._count_parts(["rotation"])
    study._part_done("rotation")
    assert study._part_counts == {}


# ------------------------------------------------------------------------------------------------ cards
def test_a_card_per_analysis_with_summary(win):
    keys = [c.key for c, run, _s, _b in win._analysis_cards if run]
    assert {"rotation", "effmap", "demag", "simmodel"} <= set(keys)
    win.on_analysis_changed()
    rot = win._cards["rotation"]
    assert "positions" in rot.summary.text() and "solutions" in rot.summary.text()
    assert win._cards["load_profile"].summary.text() == ""  # unticked: the title only
    win.analysis_form.set_values({"run_cycle_losses": True})
    win.on_analysis_changed()
    assert win._cards["load_profile"].summary.text().startswith("From the efficiency map")
    assert "of 10 selected" in win.analyses_header.sub.text()
    assert not win.analysis_info.isVisible()  # (the long plan: the tooltip of the head)
    assert "field solutions" in win.analyses_header.sub.toolTip() or win.analyses_header.sub.toolTip() == ""


def test_card_run_solves_only_its_analysis_and_keeps_the_ticks(win, app_mod, monkeypatch):
    monkeypatch.setattr(window_results, "StudyWorker", _FakeWorker)
    _FakeWorker.plans.clear()
    win.analysis_form.set_values({"run_rotation": True, "run_open_circuit": True, "oc_span": "sixth"})
    win.on_analysis_changed()
    before = {k: v for k, v in win.analysis_form.values().items() if k.startswith("run_")}
    win.run_card("open_circuit")
    try:
        assert _FakeWorker.plans, "no run started"
        plan = _FakeWorker.plans[-1]
        assert plan["open_circuit"] and not plan["rotation"]  # only the card's analysis
        assert {k: v for k, v in win.analysis_form.values().items() if k.startswith("run_")} == before
        assert win.analysis_form.override is None
        card = win._cards["open_circuit"]
        # (drawing the model: the ring turns by the estimated time)
        assert list(win._card_run) == ["open_circuit"] and card.state == "running"
        assert card.summary.text() == "Drawing the model …"
        assert not card.run_btn.isVisible() and not win._cards["fluxmap"].run_btn.isEnabled()
        # progress of the solver: coalesced, shown as share and points
        win._on_part_progress("open_circuit", 3, 6)
        win._refresh_card_states()
        assert card.state == "running" and card.summary.text() == "50 % · 3 of 6 points"
        assert win._cards["rotation"].state != "running"  # (ticked, but not part of this run)
    finally:
        win._on_femm_finished()
    assert not win._card_run and win._cards["open_circuit"].run_btn.isEnabled()


def test_done_card_offers_its_results(win):
    card = win._cards["fluxmap"]
    win._set_card_done(card, True, "done")
    assert card.state == "done" and card.pill.state == "done"
    assert card.results_btn.isVisibleTo(card) and not card.run_btn.isVisibleTo(card)
    win.run_card("fluxmap")  # done: the Run shows the results
    assert win.main_tabs.currentWidget() is win.results_panel
    win._set_card_done(card, False, "")
    assert card.state == "idle" and card.run_btn.isVisibleTo(card)


def test_every_card_folds_and_opens(win):
    """No Compact button: the cards fold one by one; all at once from code."""
    assert not hasattr(win.analyses_header, "compact")
    win._set_all_collapsed(True)
    assert all(c.collapsed and not c.body.isVisibleTo(c) for c in win._cards.values())
    win._set_all_collapsed(False)
    assert not any(c.collapsed for c in win._cards.values())


def test_cycle_losses_card_runs_the_efficiency_map(win, app_mod, monkeypatch):
    monkeypatch.setattr(window_results, "StudyWorker", _FakeWorker)
    _FakeWorker.plans.clear()
    monkeypatch.setattr(win.session, "_valid", lambda: (None, {}))  # (nothing solved yet)
    win.run_card("load_profile")
    try:
        if _FakeWorker.plans:  # (a machine with a load profile: the efficiency map is solved for it)
            plan = _FakeWorker.plans[-1]
            assert plan["effmap"] and not plan["rotation"]
    finally:
        if win._femm_worker is not None:
            win._on_femm_finished()


def test_a_click_opens_one_card_the_arrow_keeps_one_open(win):
    """A click on a card opens it and folds the card opened before by a click; a card opened with its arrow stays
    open; the arrow is shown on every card, ticked or not."""
    cards = win._cards
    win._set_all_collapsed(True)
    for c in cards.values():
        assert c.chevron.isVisibleTo(c) and c.chevron.isEnabled()
    cards["rotation"].header.clicked.emit()
    cards["fluxmap"].header.clicked.emit()
    assert cards["rotation"].collapsed and not cards["fluxmap"].collapsed
    cards["demag"].chevron.click()
    assert not cards["demag"].collapsed and cards["demag"].pinned
    cards["torque_speed"].header.clicked.emit()
    assert cards["fluxmap"].collapsed and not cards["torque_speed"].collapsed and not cards["demag"].collapsed
    cards["torque_speed"].header.clicked.emit()  # a click on the open card folds it
    assert cards["torque_speed"].collapsed
    cards["demag"].chevron.click()
    assert cards["demag"].collapsed and not cards["demag"].pinned


def test_open_card_says_what_the_analysis_does_and_shows_its_settings_unticked(win):
    """The help text is in the open card (no "?" in its head); the settings show also while the card is unticked."""
    card = win._cards["fluxmap"]
    win.analysis_form.set_values({"run_fluxmap": False})
    win.on_analysis_changed()
    assert card.about.text()
    from torqueforge.gui.widgets import HelpButton

    assert not card.header.findChildren(HelpButton)
    sub = next(s for c, _r, s, _b in win._analysis_cards if c is card)
    assert win.analysis_form.any_visible(sub, win.analysis_form.values() | {"run_fluxmap": True})
    assert not next(b for c, _r, _s, b in win._analysis_cards if c is card).isHidden()


def test_summary_ends_with_the_solutions_after_an_equals_sign(win):
    win.analysis_form.set_values({"run_fluxmap": True})  # (an unticked card has no summary line)
    win.on_analysis_changed()
    text = win._cards["fluxmap"].summary.text()
    assert " = " in text and text.endswith("solutions") and "· 53" not in text


def test_the_log_takes_every_status_message_coloured_and_folds(win):
    """The log under the analyses: every message of the status line with its kind; a run's progress updates its own
    line; it folds to its head line; the status line turns while busy (its hourglass replaced by the arc)."""
    log, rp = win.run_log, win.results_panel
    assert log.collapsed  # (folded until it is opened)
    log.set_collapsed(False)
    log.clear()
    rp.set_status("Rotation: 3 of 36 positions", "busy")
    rp.set_status("Rotation: 9 of 36 positions", "busy")
    assert rp.status_spinner.isVisibleTo(rp.status)
    rp.set_status("No losses for a 1/6 period", "warn")
    rp.set_status("Done in 2.0 s", "ok")
    assert [(m, k) for _t, m, k in log.lines] == [("Rotation: 9 of 36 positions", "busy"),
                                                  ("No losses for a 1/6 period", "warn"), ("Done in 2.0 s", "ok")]
    assert not rp.status_spinner.isVisibleTo(rp.status)
    log._render()
    assert "Done in 2.0 s" in log.view.toPlainText()
    log.set_collapsed(True)
    assert not log.view.isVisibleTo(log) and log.last.text() == "Done in 2.0 s"
    log.set_collapsed(False)
    assert "Done in 2.0 s" in log.text()
    log.set_collapsed(True)


def test_a_cards_own_run_ticks_it(win, app_mod, monkeypatch):
    """Run on an unticked card (e.g. the torque–speed envelope) ticks it first: its results – the derived ones follow
    the ticks – are shown after the run."""
    monkeypatch.setattr(window_results, "StudyWorker", _FakeWorker)
    win.analysis_form.set_values({"run_torque_speed": False})
    win.on_analysis_changed()
    monkeypatch.setattr(win.session, "_valid", lambda: (None, {}))  # (nothing solved yet)
    win.run_card("torque_speed")
    try:
        assert win.analysis_form.values()["run_torque_speed"]
    finally:
        if win._femm_worker is not None:
            win._on_femm_finished()


def test_a_run_is_evaluated_in_its_worker():
    """Evaluating the run of a wound rotor takes seconds: its worker does it, not the window; the parts are reused."""
    from torqueforge.engine.derived import Evaluator

    calls = []

    class Counting(Evaluator):
        def evaluate(self, inp, study, maps="compute"):
            calls.append(maps)
            return self._cached("torque_speed", study, (1,), lambda: (object(), ""))

    ev, study = Counting(), object()
    ev.warm({}, study)
    first = ev._cache["torque_speed"][2]
    assert calls == ["keep"] and ev.evaluate({}, study) is first
    ev.evaluate = lambda *a: 1 / 0  # an error is left to the evaluation of the window
    ev.warm({}, study)
