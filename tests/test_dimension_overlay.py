"""The dimension shown in the cross-section ends when the mouse leaves its field – also after clicking into the field."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib.backend_bases import MouseEvent
from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt


@pytest.fixture(scope="module")
def window():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.app import MainWindow

    return MainWindow()


@pytest.fixture
def field(window):
    window._set_dimension(hover="", focus="")
    assert window._dim_artists == []
    return window.stator_form._widgets["R_out"]


def send(widget, kind):
    QtWidgets.QApplication.sendEvent(widget, QtCore.QEvent(kind))


def focus(widget, kind, reason=Qt.FocusReason.MouseFocusReason):
    QtWidgets.QApplication.sendEvent(widget, QtGui.QFocusEvent(kind, reason))


def move_over_cross_section(window):
    MouseEvent("motion_notify_event", window.canvas, 50, 50)._process()


def test_hover_shows_the_dimension_and_leaving_removes_it(window, field):
    send(field, QtCore.QEvent.Type.Enter)
    assert window._dim_artists
    send(field, QtCore.QEvent.Type.Leave)
    assert window._dim_artists == []


def test_leaving_a_clicked_field_removes_the_dimension(window, field):
    send(field, QtCore.QEvent.Type.Enter)
    focus(field, QtCore.QEvent.Type.FocusIn)
    assert window._dim_artists
    send(field, QtCore.QEvent.Type.Leave)  # the field keeps the keyboard focus
    assert window._dim_artists == []


def test_moving_over_the_cross_section_removes_the_dimension(window, field):
    focus(field, QtCore.QEvent.Type.FocusIn)
    assert window._dim_artists
    move_over_cross_section(window)
    assert window._dim_artists == []


def test_typing_and_tabbing_show_the_dimension_again(window, field):
    focus(field, QtCore.QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason)  # keyboard: no mouse involved
    assert window._dim_artists
    move_over_cross_section(window)
    assert window._dim_artists == []
    key = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier, "1")
    QtWidgets.QApplication.sendEvent(field, key)  # still editing it
    assert window._dim_artists


def test_focus_the_user_did_not_ask_for_shows_nothing(window, field):
    for reason in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.OtherFocusReason):
        focus(field, QtCore.QEvent.Type.FocusIn, reason)  # window activated, first field of a page
        assert window._dim_artists == []
