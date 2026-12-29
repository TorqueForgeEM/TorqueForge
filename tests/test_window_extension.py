"""The extension of the main window (:mod:`torqueforge.gui.extension`): wrapping its methods, without a window class of
its own."""

from __future__ import annotations

from torqueforge.gui.extension import WindowExtension, extensible


class _Window:
    def __init__(self, extension=WindowExtension):
        self.extension, self.calls = extension(self), []

    @extensible
    def plain(self):
        self.calls.append("plain")
        return 1

    @extensible
    def opened(self, path=None, *, quiet=False):
        self.calls.append((path, quiet))

    @extensible
    def refresh(self, *args):
        self.calls.append(args)


class _Extension(WindowExtension):
    def plain(self, base):
        self.win.calls.append("before")
        return base() + 1

    def opened(self, _base, path=None):
        self.win.calls.append(f"own {path}")


def test_without_an_extension_the_methods_of_the_window_run():
    w = _Window()
    assert w.plain() == 1
    w.opened("a", quiet=True)
    w.refresh(1, 2)
    assert w.calls == ["plain", ("a", True), (1, 2)]
    assert w.extension.machine_classes == ("radial",) and not w.extension.flux3d


def test_an_extension_wraps_or_replaces_them():
    w = _Window(_Extension)
    assert w.plain() == 2
    w.opened("a")
    w.refresh(3)
    assert w.calls == ["before", "plain", "own a", (3,)]


def test_arguments_a_signal_adds_are_dropped():
    """``clicked`` passes ``checked`` to a slot that seems to take any arguments."""
    for w in (_Window(), _Window(_Extension)):
        w.plain(False)
        w.opened("a", False)
