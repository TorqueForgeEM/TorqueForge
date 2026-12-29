"""2D GUI: About dialog, the demo without scripting, start and theme switch without the slow style-sheet re-polish,
the BLAS thread default, number inputs, the overlap message, field levels and positions in the Analyses texts,
background maps that fail, the learnt time per solution, long paths, the proposed file name, the field winding of the
double rotor and the magnet temperature range. No FEMM run."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time

import pytest
from PySide6 import QtWidgets

from torqueforge.gui import window_common, window_project

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore, QtTest

from torqueforge import edition

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    w.show()
    _pe(6)
    yield w
    w.confirm_unsaved = False
    w.close()


@pytest.fixture
def demo(monkeypatch):
    import types

    monkeypatch.setattr(edition, "_cfg", types.SimpleNamespace(
        EDITION="demo", EXPIRES="2026-12-01", CLOCK_SECRET=bytes(range(16)).hex()))


class Messages:
    """Records the static message boxes (information / critical / warning / question)."""

    def __init__(self, monkeypatch, app_mod, answer=None):
        self.seen = []
        answer = answer or QtWidgets.QMessageBox.StandardButton.Yes
        for kind in ("information", "critical", "warning", "question"):
            monkeypatch.setattr(app_mod.QMessageBox, kind, staticmethod(
                lambda *a, kind=kind, **k: (self.seen.append((kind, a[1], a[2])), answer)[1]))


# ---------------------------------------------------------------------------------------------- About
def test_about_finds_the_license_texts_in_the_source_tree():
    from torqueforge.gui.about import license_documents

    docs = dict(license_documents())
    titles = list(docs)
    assert titles[0].startswith("TorqueForge – PolyForm Strict License")
    assert os.path.samefile(docs[titles[0]], os.path.join(ROOT, "LICENSE"))
    assert any("Disclaimer" in t for t in titles) and any(t.startswith("Third-party") for t in titles)
    assert any("pyfemm-qt" in t for t in titles)
    assert any(t.startswith("Python package: numpy") for t in titles)  # the environment's package licenses
    assert all(os.path.isfile(p) for p in docs.values())


def test_about_finds_the_license_texts_of_the_installed_program(tmp_path, monkeypatch):
    """The layout of installer.iss: licenses\\… and THIRD_PARTY_NOTICES.txt next to TorqueForge3D.exe."""
    from torqueforge.gui import about

    lic = tmp_path / "licenses"
    (lic / "python-packages" / "numpy").mkdir(parents=True)
    (lic / "python-packages" / "pyfemm_qt").mkdir(parents=True)
    (lic / "TorqueForge-LICENSE.txt").write_text("PolyForm text", encoding="utf-8")
    (lic / "TorqueForge-DISCLAIMER.txt").write_text("Disclaimer text", encoding="utf-8")
    (lic / "TorqueForge-DISCLAIMER_DE.txt").write_text("Hinweise", encoding="utf-8")
    (lic / "texts").mkdir()
    (lic / "texts" / "LGPL-3.0.txt").write_text("LGPL", encoding="utf-8")
    (lic / "python-packages" / "numpy" / "LICENSE.txt").write_text("BSD", encoding="utf-8")
    (lic / "python-packages" / "pyfemm_qt" / "LICENSE.txt").write_text("MIT", encoding="utf-8")
    (lic / "python-packages" / "Python-LICENSE.txt").write_text("PSF", encoding="latin-1")
    (tmp_path / "THIRD_PARTY_NOTICES.txt").write_text("﻿Notices", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "TorqueForge3D.exe"))
    docs = about.license_documents()
    assert docs[0][0].startswith("TorqueForge – PolyForm Strict")
    own = [d for d in docs if d[1].endswith("LICENSE-tangle.txt")]  # (part of the built-in field solver's folder)
    assert len(own) == 1 and "MIT" in about.read_text(own[0][1])
    docs.remove(own[0])
    files = [os.path.relpath(p, tmp_path) for _t, p in docs]
    assert files == [os.path.join("licenses", "TorqueForge-LICENSE.txt"),
                     os.path.join("licenses", "TorqueForge-DISCLAIMER.txt"),
                     os.path.join("licenses", "TorqueForge-DISCLAIMER_DE.txt"), "THIRD_PARTY_NOTICES.txt",
                     os.path.join("licenses", "python-packages", "pyfemm_qt", "LICENSE.txt"),
                     os.path.join("licenses", "texts", "LGPL-3.0.txt"),
                     os.path.join("licenses", "python-packages", "Python-LICENSE.txt"),
                     os.path.join("licenses", "python-packages", "numpy", "LICENSE.txt")]
    assert about.read_text(docs[3][1]) == "Notices"  # (the BOM is not shown)


def test_about_dialog_shows_version_edition_and_contact(win, app_mod, demo):
    import torqueforge
    from torqueforge.gui.about import AboutDialog

    d = AboutDialog(window_common.LICENSE_CONTACT, win)
    text = next(lab.text() for lab in d.findChildren(QtWidgets.QLabel) if "Contact" in lab.text())
    assert f"TorqueForge {torqueforge.__version__}" in text and "info@torqueforge.de" in text
    assert "Demo edition – valid up to and including 2026-12-01" in text
    assert d.text.isReadOnly() and "PolyForm Strict License" in d.text.toPlainText()
    d.choice.setCurrentIndex(1)
    assert "Disclaimer" in d.text.toPlainText()
    d.choice.setCurrentIndex(2)
    assert "Haftung" in d.text.toPlainText()
    d.choice.setCurrentIndex(3)
    assert "Third-party" in d.text.toPlainText() and d.where.text().endswith("THIRD_PARTY_NOTICES.txt")
    d.close()
    calls = []
    from torqueforge.gui import about

    original = about.AboutDialog.exec
    about.AboutDialog.exec = lambda self: calls.append(self.windowTitle())
    try:
        win.show_about()  # the "i" button next to the name
    finally:
        about.AboutDialog.exec = original
    assert calls == ["About TorqueForge"]


# ---------------------------------------------------------------------------------------------- demo
def test_demo_offers_no_scripts_and_refuses_them_plainly(win, app_mod, demo, monkeypatch, tmp_path):
    seen = {}

    def save_dialog(_parent, _title, start, filters):
        seen["save"] = (start, filters)
        return str(tmp_path / "model.py"), filters.split(";;")[0]

    def open_dialog(_parent, _title, _start, filters):
        seen["open"] = filters
        return str(tmp_path / "model.py"), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(save_dialog))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(open_dialog))
    msgs = Messages(monkeypatch, app_mod)
    assert not win.save_project_as()  # typed "model.py" anyway: refused, nothing written
    assert ".py" not in seen["save"][1] and ".m)" not in seen["save"][1]
    assert not (tmp_path / "model.py").exists()
    assert msgs.seen[-1][0] == "information" and "not available in the TorqueForge demo" in msgs.seen[-1][2]
    (tmp_path / "model.py").write_text("raise SystemExit('must not run')\n", encoding="utf-8")
    win.open_project()
    assert ".py" not in seen["open"]
    kinds = [k for k, _t, _x in msgs.seen]
    assert "question" not in kinds  # (not "Only open scripts you trust" first)
    assert msgs.seen[-1][0] == "information" and "Traceback" not in msgs.seen[-1][2]


def test_full_version_still_offers_scripts(win, app_mod, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(
        lambda _p, _t, start, filters: (seen.setdefault("f", (start, filters)), ("", ""))[1]))
    assert not win.save_project_as()
    assert "Python model script (*.py)" in seen["f"][1] and "MATLAB model script (*.m)" in seen["f"][1]


def test_demo_date_is_unambiguous(demo):
    assert edition.backstop_text() == "2026-12-01"


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell"), reason="Windows PowerShell")
@pytest.mark.parametrize("args, message", [(["-Expires", "2000-01-01"], "lies in the past"),
                                           (["-Expires", "01.12.2030"], "no date of the form yyyy-MM-dd"),
                                           ([], "needs its last day")])
def test_build_refuses_an_expired_or_missing_demo_date(args, message):
    """Checked before anything is built (the script stops at once)."""
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        os.path.join(ROOT, "packaging", "build.ps1"), "-Edition", "demo", *args],
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode != 0 and message in (r.stdout + r.stderr)
    assert "== Nuitka" not in r.stdout and "uv sync" not in r.stdout


# ---------------------------------------------------------------------------------------------- BLAS threads
@pytest.mark.parametrize("preset", [None, "3"])
def test_blas_threads_default_before_numpy(preset):
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    if preset:
        env["OPENBLAS_NUM_THREADS"] = preset
    code = "import torqueforge, os, sys; print(os.environ['OPENBLAS_NUM_THREADS'], 'numpy' in sys.modules)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT, check=True)
    value, numpy_loaded = r.stdout.split()
    assert value == (preset or str(min(os.cpu_count() or 1, 8))) and numpy_loaded == "False"


# ---------------------------------------------------------------------------------------------- style sheet
def test_theme_switch_and_deferred_sheet_give_the_same_widgets(app_mod):
    """The fast way of replacing the style sheet (remove, then set) and building without it give the same pixels as
    the sheet set in place / present while building."""
    from torqueforge.gui import theme
    from torqueforge.gui.widgets import DoubleSpin, ParamForm

    app = QtWidgets.QApplication.instance()
    from torqueforge.femm.settings import ANALYSIS_PARAMS

    def build(show: bool = True):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        box = QtWidgets.QGroupBox("Box")
        QtWidgets.QVBoxLayout(box).addWidget(ParamForm(ANALYSIS_PARAMS[:12]))
        v.addWidget(box)
        v.addWidget(DoubleSpin())
        w.resize(500, 700)
        if show:  # (the main window: shown once the sheet is back)
            w.show()
            _pe(3)
        return w

    theme.apply(app, "light")
    a = build()
    app.setStyleSheet(theme.stylesheet(theme.DARK))  # in place (slow with many widgets)
    _pe(3)
    img_a = a.grab().toImage()
    theme.apply(app, "light")
    b = build()
    theme.set_style_sheet(app, theme.stylesheet(theme.DARK))  # removed, then set
    assert app.styleSheet() == theme.stylesheet(theme.DARK)
    _pe(3)
    assert b.grab().toImage() == img_a
    theme.apply(app, "light")
    with theme.deferred_style_sheet(app):
        assert app.styleSheet() == ""
        c = build(show=False)
    assert app.styleSheet() == theme.stylesheet(theme.LIGHT)
    c.show()
    _pe(3)
    img_c = c.grab().toImage()
    d = build()  # built under the sheet: its widgets keep size hints from before their contents were final (Qt
    # caches them) – after any theme switch it looks exactly like the one built without the sheet
    for t in ("dark", "light"):
        theme.apply(app, t)
    _pe(3)
    assert c.grab().toImage() == img_c == d.grab().toImage()
    for w in (a, b, c, d):
        w.close()


# ---------------------------------------------------------------------------------------------- inputs
def _typed(spin, text: str, locale: str = "en_US"):
    spin.setLocale(QtCore.QLocale(locale))
    spin.setKeyboardTracking(False)
    spin.show()
    spin.setFocus()
    spin.lineEdit().selectAll()
    QtTest.QTest.keyClicks(spin.lineEdit(), text)
    QtTest.QTest.keyClick(spin.lineEdit(), QtCore.Qt.Key.Key_Return)
    value = spin.value()
    spin.close()
    return value


@pytest.mark.parametrize("locale", ["de_DE", "en_US"])
@pytest.mark.parametrize("typed, value", [("1e6", 1e6), ("2.5e-3", 0.0025), ("2,5E-3", 0.0025), ("-1.5e2", -150.0),
                                          ("1,5.3", 7.0), ("1e", 7.0), ("1e9", 7.0)])
def test_number_field_reads_exponents_and_drops_nothing_silently(app_mod, locale, typed, value):
    """Exponents are read ("1e6"); text that is no number (or out of range) is not
    taken – the field keeps its value (7) instead of a misread one."""
    from torqueforge.gui.widgets import DoubleSpin

    s = DoubleSpin()
    s.setRange(-1e7, 1e7)
    s.setDecimals(4)
    s.setValue(7.0)
    assert _typed(s, typed, locale) == pytest.approx(value)


@pytest.mark.parametrize("typed, value", [("12.5", 7), ("12,5", 7), ("125", 125)])
def test_whole_number_field_does_not_drop_a_decimal_separator(app_mod, typed, value):
    """"12.5" / "12,5" is not read as 125."""
    from torqueforge.gui.widgets import IntSpin

    s = IntSpin()
    s.setRange(0, 1000)
    s.setValue(7)
    assert _typed(s, typed, "de_DE") == value
    assert s.validate("12.5", 4)[0] == s.validate("12,5", 4)[0] != s.validate("125", 3)[0]


def test_group_box_shows_the_ampersand(win):
    """"Slot opening & wedge" keeps its ampersand (not taken as a mnemonic: "Slot opening _wedge")."""
    box = win.material_boxes["slot_opening"]
    assert box.title() == "Slot opening && wedge"


def test_input_column_grows_with_the_window(win):
    """The input column is not fixed in width: on a large screen no choice is cut."""
    splitter = win.centralWidget()
    win.resize(1400, 880)
    _pe(3)
    narrow = splitter.sizes()[0]
    win.resize(2400, 880)
    _pe(3)
    wide = splitter.sizes()[0]
    win.resize(1400, 880)
    _pe(3)
    assert wide > narrow * 1.4


def test_short_circuit_speed_label_has_no_title_case_artefact():
    """"Base Speed (n_max If It is Higher)"."""
    from torqueforge.femm.settings import ANALYSIS_PARAMS
    from torqueforge.text import title_case

    p = {q.key: q for q in ANALYSIS_PARAMS}["demag_sc_speed_mode"]
    assert title_case(dict(p.choices)["base"]) == "Base Speed (Capped at n_max)"


def test_position_counts_name_their_per_period_equivalent(win):
    """Positions per 60° el., per period and per slot pitch – the help and the Analyses info name the
    count per electrical period too."""
    from torqueforge.femm.settings import ANALYSIS_PARAMS

    helps = {q.key: q.help for q in ANALYSIS_PARAMS}
    assert "per electrical period: × 6" in helps["steps_per_60"].lower()
    assert "÷ 6 gives the positions per 60° el." in helps["em_positions"]
    assert "n·Q/p" in helps["demag_positions"]
    win.type_combo.set_type("ipmsm_v")
    win.analysis_form.set_values({"run_rotation": True, "rotation_span": "full", "steps_per_60": 12})
    win.on_analysis_changed()
    assert "72 positions = 12 per 60° el." in win.analysis_info.text()


# ---------------------------------------------------------------------------------------------- overlaps
def test_magnet_over_the_pole_boundary_is_named_and_marked(win):
    w = win
    w.type_combo.set_type("ipmsm_v")
    before = w.rotor_form.values()
    try:
        w.rotor_form.set_values({"h_m": 14.0})
        w.on_rotor_changed("h_m")
        w.update_geometry()
        text = w.status.text()
        assert "the rotor magnets reach over the pole boundary" in text, text
        assert "Magnet Thickness h_m" in text and "V Angle α_V" in text and "(marked yellow" in text
        assert any(abs(sum(p.get_facecolor()[:3]) - (1 + 0.831 + 0)) < 0.01 for p in w.ax.patches)  # yellow
    finally:
        w.rotor_form.set_values(before)
        w.update_geometry()


def test_neighbouring_magnets_get_one_clear_name(app_mod):
    from torqueforge.geometry import default_params, generate_machine

    m = generate_machine("ipmsm_v", default_params("ipmsm_v") | {"h_m": 14.0}, full_machine=True)
    assert not m.valid
    assert window_common.pole_boundary_overreach(m)  # (the web between the poles)
    ok = generate_machine("ipmsm_v", default_params("ipmsm_v"), full_machine=True)
    assert ok.valid and not window_common.pole_boundary_overreach(ok)
    spoke = generate_machine("ipmsm_spoke", default_params("ipmsm_spoke"), full_machine=True)
    assert not window_common.pole_boundary_overreach(spoke)  # spoke magnets sit on the pole boundary by design


def test_overlap_text_of_north_and_south_magnets(win, monkeypatch):
    from shapely.geometry import Point

    from torqueforge.geometry import default_params, generate_machine

    w = win
    m = generate_machine("ipmsm_v", default_params("ipmsm_v") | {"h_m": 14.0}, full_machine=True)
    disc = Point(0.0, 0.0).buffer(5.0)
    monkeypatch.setattr(m, "rotor", {"magnets_north": disc, "magnets_south": disc})
    monkeypatch.setattr(m, "stator", {})
    assert "rotor magnets of opposite polarity (neighbouring poles) overlap" in w._overlap_status(m)


# ---------------------------------------------------------------------------------------------- field levels
def test_presets_and_info_name_the_field_levels(win):
    w = win
    w.type_combo.set_type("eesm")
    w.analysis_form.set_values({"run_effmap": True, "em_resolution": "fast"})
    w.on_analysis_changed()
    combo = next(f._widgets["em_resolution"] for f in w.analysis_form.forms if "em_resolution" in f._widgets)
    assert "37 Points × 5 Field Levels" in combo.itemText(0), combo.itemText(0)
    info = w.analysis_info.text()
    assert "current points × 5 field levels ×" in info, info
    w.type_combo.set_type("ipmsm_v")
    w.on_analysis_changed()
    assert "Field Levels" not in combo.itemText(0)
    w.analysis_form.set_values({"run_effmap": False})
    w.on_analysis_changed()


# ---------------------------------------------------------------------------------------------- background maps
def test_background_maps_that_fail_end_the_job_with_the_error(win, app_mod, monkeypatch):
    from torqueforge import core
    from torqueforge.femm.runner import StudyResult

    w = win

    go = threading.Event()  # (the job must not end before it is looked at)

    def boom(*_a, **_k):
        go.wait(10)
        raise ValueError("no maps today")

    monkeypatch.setattr(core, "efficiency_maps_of", boom)
    study = StudyResult(model=None, fem_file="", lossmap=object())
    ev = w.session.derived
    w.analysis_form.set_values({"run_effmap": True})
    try:
        out = w._derived(study, maps="background")
        assert out["effmaps"] is None and ev.job is not None
        go.set()
        deadline = time.monotonic() + 10
        while ev.job is not None and time.monotonic() < deadline:
            _pe(2)
            time.sleep(0.02)
        assert ev.job is None  # (no "being computed in the background …" for ever)
        assert "no maps today" in w._derived(study, maps="keep")["notes"]
    finally:
        ev.clear()
        w.analysis_form.set_values({"run_effmap": False})


# ---------------------------------------------------------------------------------------------- time estimate
def test_learnt_time_per_solution_is_kept_for_the_next_start(app_mod):
    s = window_common._settings()
    s.setValue(window_common.SEC_PER_SOLUTION_KEY, 0.42)
    s.sync()
    assert window_common._stored_sec_per_solution() == pytest.approx(0.42)
    s.setValue(window_common.SEC_PER_SOLUTION_KEY, "nonsense")
    assert window_common._stored_sec_per_solution() == window_common.SEC_PER_SOLUTION_START
    s.setValue(window_common.SEC_PER_SOLUTION_KEY, 1e9)
    assert window_common._stored_sec_per_solution() == 30.0
    s.remove(window_common.SEC_PER_SOLUTION_KEY)


def test_a_finished_run_stores_its_time_per_solution(win, app_mod, monkeypatch):
    import types

    w = win
    # (a stand-in run and study: only the time per solution is checked)
    w._run_spec = types.SimpleNamespace(signature="old", kept=None, kept_done={}, run_parts={}, currents={}, inputs={},
                                        plan={"field_solver": "femm"})
    w._run_timing = (100, 4)
    w._on_femm_done(types.SimpleNamespace(elapsed=21.0, instances=4), None)
    assert window_common._stored_sec_per_solution() == pytest.approx(0.8)
    window_common._settings().remove(window_common.SEC_PER_SOLUTION_KEY)


# ---------------------------------------------------------------------------------------------- long paths
def test_long_path_hint(monkeypatch, tmp_path):
    from torqueforge.gui import widgets

    monkeypatch.setattr(widgets, "long_paths_enabled", lambda: False)
    long_path = str(tmp_path / ("x" * 120) / ("y" * 140) / "machine.tqf")
    hint = widgets.path_length_hint(long_path, FileNotFoundError(2, "No such file or directory"))
    assert "characters" in hint and "LongPathsEnabled" in hint
    assert widgets.path_length_hint(str(tmp_path / "a.tqf"), FileNotFoundError()) == ""
    assert widgets.path_length_hint(long_path, ValueError("bad data")) == ""
    monkeypatch.setattr(widgets, "long_paths_enabled", lambda: True)
    assert widgets.path_length_hint(long_path, FileNotFoundError()) == ""


def test_save_error_names_the_path_length(win, app_mod, monkeypatch, tmp_path):
    monkeypatch.setattr(window_project, "path_length_hint", lambda path, e=None: " [hint]")

    def fail(*_a, **_k):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(window_project, "save_project_file", fail)
    msgs = Messages(monkeypatch, app_mod)
    assert not win._write_project(str(tmp_path / "m.tqf"))
    assert msgs.seen[-1][0] == "critical" and msgs.seen[-1][2].endswith(" [hint]")


def test_export_error_names_the_path_length(win, monkeypatch):
    import torqueforge.gui.results_panel as rp_mod

    monkeypatch.setattr(rp_mod, "path_length_hint", lambda path, e=None: f" [hint {os.path.basename(path)}]")
    seen = []
    monkeypatch.setattr(rp_mod.QMessageBox, "warning", staticmethod(lambda _p, _t, text: seen.append(text)))
    win.results_panel._export_failed("Export", "The table could not be written",
                                     FileNotFoundError(2, "No such file or directory", "C:/x/table.xlsx"))
    assert seen[-1].endswith(" [hint table.xlsx]")


# ---------------------------------------------------------------------------------------------- file name
def test_save_as_proposes_the_project_base_name(win, app_mod, monkeypatch):
    seen = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(
        lambda _p, _t, start, _f: (seen.append(start), ("", ""))[1]))
    path = win._project_path
    win._project_path = None
    try:
        win.save_project_as()
        assert os.path.basename(seen[-1]) == f"{win.type_id}.tqf"
        monkeypatch.setattr(win, "_project_base_name", lambda: "afm_sssr")
        win.save_project_as()
        assert os.path.basename(seen[-1]) == "afm_sssr.tqf"
    finally:
        win._project_path = path


# ---------------------------------------------------------------------------------------------- double rotor
def test_double_rotor_field_winding_counts_both_rotors(win):
    w = win
    w.type_combo.set_type("double_eesm")
    try:
        w.update_geometry()
        n_f = int(w.excitation_values()["field_turns"])
        poles = 2 * int(w.params()["Zp"])
        text = w.winding_info.text()
        assert f"<b>{n_f * poles * 2}</b>" in text and "× 2 rotors" in text, text
        assert "(inner rotor)" in text and "(outer rotor)" in text
        assert "inner / outer rotor" in w.field_summary.text()
    finally:
        w.type_combo.set_type("ipmsm_v")


# --------------------------------------------------------------------------------------------- magnet temperature range
CUSTOM = {"magnet": "custom", "magnet_br": 1.2, "magnet_mu_r": 1.05, "magnet_alpha_br": -0.5, "magnet_hcj": 955.0,
          "magnet_alpha_hcj": -0.6, "magnet_knee": 0.9, "cal_br": 1.0}


@pytest.mark.parametrize("values, br, hcj", [
    (CUSTOM | {"magnet_temp": 250.0}, True, True),  # α = −0.5 %/K: B_r(250 °C) < 0; H_cJ zero at 187 °C
    (CUSTOM | {"magnet_temp": 190.0}, False, True),
    (CUSTOM | {"magnet_temp": 100.0}, False, False),
    ({"magnet": "n42", "magnet_temp": 200.0, "cal_br": 1.0, "magnet_knee": 0.9}, False, True),
    ({"magnet": "n42", "magnet_temp": 80.0, "cal_br": 1.0, "magnet_knee": 0.9}, False, False),
])
def test_magnet_temperature_outside_the_linear_range_is_named(app_mod, values, br, hcj):
    out = window_common.magnet_temperature_warnings(values)
    assert any(w.startswith("B_r(T) ≤ 0") for w in out) == br
    assert any(w.startswith("H_cJ(T) ≤ 0") for w in out) == hcj


def test_temperature_info_shows_the_warning(win, monkeypatch):
    w = win
    w.type_combo.set_type("ipmsm_v")
    monkeypatch.setattr(w, "material_values", lambda: CUSTOM | {"magnet_temp": 250.0})
    w._update_temp_info()
    assert "B_r(T) ≤ 0" in w.temp_info.text() and "H_cJ(T) ≤ 0" in w.temp_info.text()


def test_parallel_paths_can_be_edited_with_the_ring_drawn(win):
    """The list of the parallel paths replaces a number field: the ring around the edited field followed the deleted
    one, and every repaint of the row raised."""
    form = win.winding_form
    combo, row = form._widgets["parallel_paths"], form._rows["parallel_paths"]
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)  # (the number field is gone)
    assert row.editor is combo
    row.set_ring(True)
    try:
        row.grab()
        ring = row.editor.geometry()
        assert ring == combo.geometry() and ring.width() > 0
    finally:
        row.set_ring(False)
