"""Extensions of the main window: further machine classes and views without a window class of their own.

An extension holds a reference to the window (``self.win``) and its own state. The window creates it before it builds its
pages. It may wrap every method of the window marked :func:`extensible`: its method of the same name takes the
window's own as the first argument (``base``) and decides whether, when and with what it is called::

    class MyExtension(WindowExtension):
        def update_geometry(self, base):
            base()
            self.view.redraw(self.win.machine)

    window = MainWindow(MyExtension)

Without one the window shows the radial-flux machines.
"""

from __future__ import annotations

import functools
import inspect


class WindowExtension:
    """Base of the extensions (and the one of a window without any): what the window itself asks for."""

    machine_classes: tuple[str, ...] = ("radial",)  # the classes of the projects the window opens
    flux3d = False  # a machine class other than radial flux is shown

    def __init__(self, win):
        self.win = win

    def started(self) -> None:
        """The window is complete."""


def extensible(fn):
    """A method of the window that an extension may wrap (see the module text)."""
    params = list(inspect.signature(fn).parameters.values())[1:]
    varargs = any(p.kind is p.VAR_POSITIONAL for p in params)
    # Qt hands a slot only the arguments it can take, but cannot see how many those are behind a wrapper (``clicked``
    # passes ``checked``): further ones are dropped here
    n = None if varargs else sum(p.kind is p.POSITIONAL_OR_KEYWORD for p in params)

    @functools.wraps(fn)
    def call(self, *args, **kwargs):
        own = getattr(self.extension, fn.__name__, None)
        if own is None:
            return fn(self, *args[:n], **kwargs)
        return own(functools.partial(fn, self), *args[:n], **kwargs)

    return call
