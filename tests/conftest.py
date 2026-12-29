"""Test-run settings shared by all test modules."""

import os

# the main windows do not ask about unsaved changes (Close, Open, New) – a modal question would block an offscreen
# test; tests of the question set ``MainWindow.confirm_unsaved`` themselves
os.environ.setdefault("TORQUEFORGE_CONFIRM_UNSAVED", "0")


def pytest_addoption(parser):
    parser.addoption("--reference", action="store_true",
                     help="run the reference models against the baseline (FEMM, minutes; tests/reference)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--reference"):
        return
    import pytest

    skip = pytest.mark.skip(reason="reference models: run with --reference")
    for item in items:
        if "reference" in item.keywords:
            item.add_marker(skip)


def _no_modal_dialogs() -> None:
    """A message box or file dialog no test expects would wait for a click for ever: it raises instead (tests that
    expect one replace the function with ``monkeypatch``)."""
    import sys

    widgets = sys.modules.get("PySide6.QtWidgets")
    if widgets is None or getattr(widgets, "_tf_no_modal", False):
        return
    widgets._tf_no_modal = True
    for cls, names in ((widgets.QMessageBox, ("information", "warning", "critical", "question")),
                       (widgets.QFileDialog, ("getOpenFileName", "getSaveFileName", "getExistingDirectory"))):
        for name in names:
            def refuse(*args, _what=f"{cls.__name__}.{name}", **_kw):
                texts = [a for a in args if isinstance(a, str)]
                raise AssertionError(f"unexpected dialog {_what}: {' – '.join(texts)[:400]}")

            setattr(cls, name, staticmethod(refuse))


def pytest_runtest_setup(item):
    _no_modal_dialogs()
