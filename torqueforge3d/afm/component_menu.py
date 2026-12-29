"""*Components* button of the AFM 3D views: a menu with a tick per component (disc × part, :mod:`.components`) and per
kind (all coils, all magnets …); unticked components are hidden. The menu stays open while ticking."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QToolButton, QWidget

from .components import KINDS, Component


class _StayOpenMenu(QMenu):
    """A menu that does not close when a checkable entry is clicked (several entries in a row)."""

    def mouseReleaseEvent(self, event):
        action = self.activeAction()
        if action is not None and action.isEnabled() and action.isCheckable():
            action.trigger()
            return
        super().mouseReleaseEvent(event)


class ComponentButton(QToolButton):
    """Tool button with the component menu; ``hidden``: keys of the hidden components (kept for components that the
    current model does not have, e.g. while another topology is shown). ``changed`` after every change by the user."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None, kinds=KINDS, tooltip: str = ""):
        super().__init__(parent)
        self.kinds = tuple(kinds)  # (kind, label) of the "All of a kind" entries
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setToolTip(tooltip or "Show or hide components of the machine: every disc's iron, magnets and coils, "
                        "or all of a kind at once (e.g. all coils)")
        self._menu = _StayOpenMenu(self)
        self.setMenu(self._menu)
        self.components: list[Component] = []
        self.hidden: set[str] = set()
        self._kind_actions: dict[str, QAction] = {}
        self._actions: dict[str, QAction] = {}
        self._show_all = None
        self._rebuild()

    # ---------------------------------------------------------------- content
    def set_components(self, comps: list[Component]) -> None:
        """The components of the current model (the hidden keys stay)."""
        if [c.key for c in comps] == [c.key for c in self.components]:
            return
        self.components = list(comps)
        self._rebuild()

    def set_hidden(self, keys) -> None:
        """Hide the components ``keys`` (no ``changed``)."""
        self.hidden = {str(k) for k in (keys or ())}
        self._sync()

    def shown_hidden(self) -> set[str]:
        """The hidden keys among the current components."""
        return self.hidden & {c.key for c in self.components}

    def _rebuild(self) -> None:
        menu = self._menu
        menu.clear()
        self._kind_actions, self._actions = {}, {}
        self._show_all = menu.addAction("Show all")
        self._show_all.triggered.connect(self._on_show_all)
        kinds = [(k, lab) for k, lab in self.kinds if any(c.kind == k for c in self.components)]
        if kinds:
            menu.addSection("All of a kind")
            for k, lab in kinds:
                a = menu.addAction(lab)
                a.setCheckable(True)
                a.triggered.connect(lambda on, kind=k: self._on_kind(kind, on))
                self._kind_actions[k] = a
        if self.components:
            menu.addSection("Components")
            for c in self.components:
                a = menu.addAction(c.label)
                a.setCheckable(True)
                a.triggered.connect(lambda on, key=c.key: self._on_component(key, on))
                self._actions[c.key] = a
        self._sync()

    def _sync(self) -> None:
        for key, a in self._actions.items():
            a.setChecked(key not in self.hidden)
        for kind, a in self._kind_actions.items():
            a.setChecked(all(c.key not in self.hidden for c in self.components if c.kind == kind))
        n = len(self.shown_hidden())
        self.setText(f"Components ({n} hidden)" if n else "Components")
        if self._show_all is not None:
            self._show_all.setEnabled(n > 0)

    def paintEvent(self, event) -> None:
        """In the "View" menu: a row with its name at the left and a chevron at the right."""
        if self.objectName() != "menuRow":
            super().paintEvent(event)
            return
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QPainter

        from torqueforge.gui import look

        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        look.icon("chev").paint(p, self.width() - 16, (self.height() - 16) // 2, 16, 16)
        p.end()

    # ---------------------------------------------------------------- user
    def _set(self, keys, shown: bool) -> None:
        keys = set(keys)
        self.hidden = (self.hidden - keys) if shown else (self.hidden | keys)
        self._sync()
        self.changed.emit()

    def _on_component(self, key: str, on: bool) -> None:
        self._set({key}, on)

    def _on_kind(self, kind: str, on: bool) -> None:
        self._set({c.key for c in self.components if c.kind == kind}, on)

    def _on_show_all(self) -> None:
        self._set({c.key for c in self.components}, True)
