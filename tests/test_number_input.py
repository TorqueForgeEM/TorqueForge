"""Number fields take "." and "," as the decimal separator in every locale."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtTest, QtWidgets

from torqueforge.gui.widgets import DoubleSpin


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("locale", ["de_DE", "en_US"])
@pytest.mark.parametrize("typed", ["0.5", "0,5"])
def test_both_decimal_separators(app, locale, typed):
    s = DoubleSpin()
    s.setLocale(QtCore.QLocale(locale))
    s.setRange(0.0, 100.0)
    s.setDecimals(3)
    s.setValue(1.0)
    s.lineEdit().selectAll()
    QtTest.QTest.keyClicks(s.lineEdit(), typed)
    QtTest.QTest.keyClick(s.lineEdit(), QtCore.Qt.Key.Key_Return)
    assert s.value() == pytest.approx(0.5)


def _typed(locale: str, typed: str) -> float:
    s = DoubleSpin()
    s.setLocale(QtCore.QLocale(locale))
    s.setRange(-1e7, 1e7)
    s.setDecimals(3)
    s.setKeyboardTracking(False)  # (as the parameter forms)
    s.setValue(1.0)
    s.lineEdit().selectAll()
    QtTest.QTest.keyClicks(s.lineEdit(), typed)
    QtTest.QTest.keyClick(s.lineEdit(), QtCore.Qt.Key.Key_Return)
    return s.value()


@pytest.mark.parametrize("locale", ["de_DE", "en_US"])
@pytest.mark.parametrize("typed, value", [("12,000.5", 12000.5), ("12.000,5", 12000.5), ("1,000,000", 1e6),
                                          ("1.000.000", 1e6), ("0,125", 0.125), ("1234,5", 1234.5), ("-2,5", -2.5)])
def test_thousands_separators_are_read_where_they_cannot_be_decimal(app, locale, typed, value):
    """Grouped numbers are read as such."""
    assert _typed(locale, typed) == pytest.approx(value)


@pytest.mark.parametrize("locale, typed", [("en_US", "10,000"), ("de_DE", "10.000")])
def test_an_ambiguous_separator_is_not_guessed(app, locale, typed):
    """One thousands separator of the locale with three digits behind it ("10,000" in English) may be a
    decimal separator too: the field keeps its value instead of reading 10 (or 10000)."""
    assert _typed(locale, typed) == 1.0
    from torqueforge.gui.widgets import normalize_number

    assert normalize_number(typed, "." if locale == "en_US" else ",")[1] == "ambiguous"
    assert normalize_number("1,5.3", ".")[1] == "bad"
