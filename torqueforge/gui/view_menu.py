"""The card of a 3D view: the view itself, one button "View" that opens its settings beside it, and a quiet legend row
below. With the menu open the view gets narrower, so the model moves aside instead of being covered."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from . import look


class _Panel(QScrollArea):
    """The open menu: as high as its rows, at most as high as the card (then it scrolls)."""

    WIDTH = 312

    def __init__(self, contents: QWidget):
        super().__init__()
        self.setObjectName("viewMenu")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidget(contents)
        self.setWidgetResizable(True)
        self.setFixedWidth(self.WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        contents.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        """Rows shown or hidden (a cut, the opacities): the menu gets as high as they need."""
        if event.type() == QEvent.Type.LayoutRequest and obj is self.widget():
            self.updateGeometry()
        return super().eventFilter(obj, event)

    def sizeHint(self):
        s = super().sizeHint()
        s.setHeight(self.widget().sizeHint().height() + 2)
        return s

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        s.setHeight(min(120, self.widget().sizeHint().height()))
        return s


class ViewCard(QFrame):
    """``set_view(widget)``: the 3D view; ``menu``: the layout of the menu (:meth:`line`, :meth:`row`); ``head``: the
    row of the button (further widgets at its left); ``footer``: the layout below the view."""

    menu_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None, frame: bool = True):
        super().__init__(parent)
        self.setObjectName("plotCard" if frame else "plotPart")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 12, 14, 10)
        v.setSpacing(8)
        self.head = QHBoxLayout()
        self.head.setSpacing(8)
        self.head.addStretch(1)
        self.button = look.DropButton("View")
        self.button.setObjectName("viewButton")
        self.button.setCheckable(True)
        look.set_icon(self.button, "tune")
        self.button.setToolTip("What is shown: extent, directions, opacity, cuts, components")
        self.button.toggled.connect(self._on_toggled)
        self.head.addWidget(self.button)
        v.addLayout(self.head)
        self.message = QVBoxLayout()
        v.addLayout(self.message)
        self.body = QHBoxLayout()
        self.body.setSpacing(12)
        contents = QWidget()
        contents.setObjectName("viewMenuPage")
        self.menu = QVBoxLayout(contents)
        self.menu.setContentsMargins(14, 12, 14, 12)
        self.menu.setSpacing(8)
        self.panel = _Panel(contents)
        self.panel.hide()
        self.body.addWidget(self.panel, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(self.body, 1)
        self.footer = QVBoxLayout()
        self.footer.setSpacing(4)
        v.addLayout(self.footer)

    def set_view(self, widget: QWidget) -> None:
        self.body.insertWidget(0, widget, 1)

    def line(self) -> QFrame:
        """A thin line between two parts of the menu."""
        f = look.hairline()
        self.menu.addWidget(f)
        return f

    def _on_toggled(self, on: bool) -> None:
        self.panel.setVisible(on)
        self.menu_toggled.emit(on)


class LegendRow(QLabel):
    """The parts of a model as one quiet, centred row: a small swatch and the name of each."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("small")
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.entries: dict[str, str] = {}

    def set_entries(self, entries: dict[str, str]) -> None:
        """``{name: colour}``."""
        self.entries = dict(entries)
        self.setText("&nbsp; &nbsp; ".join(f"{look.swatch_html(c)}&nbsp;&nbsp;{name.replace(' ', '&nbsp;')}"
                                     for name, c in entries.items()))


SHORT_PARTS = {"Magnet (N half)": "Magnet N", "Magnet (S half)": "Magnet S", "Rotor iron": "Rotor",
               "Stator iron": "Stator"}
ORDER = ("Stator", "Rotor", "Phase A", "Phase B", "Phase C", "Field coils", "Magnet N", "Magnet S", "Sleeve", "Housing",
         "Coolant")
UNNAMED = ("Shaft", "End caps", "Bearings")  # (seen by themselves)


def short_legend(legend: dict[str, str]) -> dict[str, str]:
    """The legend of a 3D model in few words: one entry per phase, the coolant without its channel, no entries for the
    parts that need none."""
    out: dict[str, str] = {}
    for name, color in legend.items():
        short = SHORT_PARTS.get(name, name.split(" (")[0])
        if name.startswith("Coil ") and name[5:6] in "ABC" and len(name) <= 7:
            short = f"Phase {name[5]}"
            if name.endswith(("-", "−")) and short in out:
                continue
        elif name.startswith("Phase ") and name.endswith("end windings"):
            out[name[:7]] = color
            continue
        if short in UNNAMED or (short in out and not name.endswith("+")):
            continue
        out[short] = color
    rank = {n: i for i, n in enumerate(ORDER)}
    return dict(sorted(out.items(), key=lambda e: rank.get(e[0], 5.5)))
