"""Usability: number format, step bar, results kept in front."""

import itertools
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_number_fields_show_a_point_and_no_trailing_zeros(app):
    from torqueforge.gui.widgets import DoubleSpin

    QtCore.QLocale.setDefault(QtCore.QLocale(QtCore.QLocale.Language.German))  # a German system
    try:
        s = DoubleSpin()
    finally:
        QtCore.QLocale.setDefault(QtCore.QLocale.c())
    s.setDecimals(3)
    s.setRange(-1e4, 1e4)
    for value, text in ((115, "115"), (0.35, "0.35"), (12.125, "12.125"), (-2.5, "-2.5"), (0.0, "0")):
        s.setValue(value)
        assert s.text() == text
    s.setSuffix(" rpm")
    s.setValue(3000)
    assert s.text() == "3000 rpm"
    s.lineEdit().setText("0,5 rpm")  # "," is still read as the decimal separator
    s.interpretText()
    assert s.value() == pytest.approx(0.5)
    s.setValue(0.0004)  # the precision is that of the decimals, as before
    assert s.value() == pytest.approx(0.0)


def test_step_bar_names_do_not_run_into_each_other(app):
    from PySide6.QtGui import QFontMetricsF

    from torqueforge.gui.step_bar import StepBar, _widest

    bar = StepBar(["Topology", "Geometry", "Windings", "Materials", "Operating Point", "Cooling", "Analyses"],
                  ["Loss Models", "Calibration", "FEMM", "Display"])
    bar.resize(int(sum(bar._needs())) + 40, 80)  # wide enough for every name
    cells = bar._slots()
    assert all(a.right() <= b.left() + 1e-6 for a, b in itertools.pairwise(cells))
    font = bar._label_font(bold=True)
    labels = [*bar.steps, *bar.settings]
    assert all(_widest(font, label) <= c.width() for label, c in zip(labels, cells, strict=True))
    assert cells[labels.index("Calibration")].width() > cells[labels.index("FEMM")].width()
    bar.resize(300, 80)  # too narrow: in proportion, inside the bar (the names cut short with "…")
    cells = bar._slots()
    assert cells[-1].right() <= 300
    assert QFontMetricsF(font).elidedText("Calibration", QtCore.Qt.TextElideMode.ElideRight, 20) != "Calibration"
