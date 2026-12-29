"""View "Load Profile" of the right panel: the drive cycle (or, for a duty type or an imported profile, speed and
torque over time) above, the load profile as a speed–torque map below (n_max, the torque limit of the last results,
the electrical limit). It follows every input live. Hovering over the drive-cycle list (Operating Point tab)
previews the cycle under the mouse; the cycle in use is then drawn grey behind it."""

from __future__ import annotations

from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QSplitter, QVBoxLayout, QWidget

from torqueforge.gui.plot_toolbar import PlotCard

from ..loadprofile.plots import plot_drive_cycle, plot_profile_map, plot_profile_time
from .widgets import LazyCanvas


def _canvas() -> tuple[Figure, LazyCanvas, PlotCard]:
    """A plot with its tools and title as one part of the card."""
    fig = Figure(layout="constrained")
    canvas = LazyCanvas(fig)
    return fig, canvas, PlotCard(canvas, frame=False)


class LoadProfileView(QWidget):
    """The load profile of the Operating Point tab (``set_profile``) with a preview of another drive cycle
    (``set_preview``)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 20)
        card = QFrame()
        card.setObjectName("plotCard")
        outer.addWidget(card)
        v = QVBoxLayout(card)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        self.info = QLabel()  # (shown while there is no profile: why; else the tooltip of the plots)
        self.info.setObjectName("hint")
        self.info.setWordWrap(True)
        self.info.setContentsMargins(14, 12, 14, 0)
        v.addWidget(self.info)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setObjectName("cardSplit")
        split.setHandleWidth(1)
        self.time_fig, self.time_canvas, top = _canvas()
        self.map_fig, self.map_canvas, bottom = _canvas()
        split.addWidget(top)
        split.addWidget(bottom)
        split.setSizes([380, 420])
        v.addWidget(split, 1)
        self._profile = None
        self._map_args: tuple = (None, None, None)
        self._preview = None  # (name, time [s], vehicle speed [km/h]) of the hovered drive cycle

    def set_profile(self, profile, note: str = "", n_max=None, limit=None, electrical=None) -> None:
        """The load profile in use (None: ``note`` says why) with the limits of its map."""
        self._profile, self._map_args = profile, (n_max, limit, electrical)
        self.info.setText(note if profile is None else
                          "Drive cycle and load profile of the Operating Point tab – they follow every input. Hover "
                          "over the drive-cycle list to preview another cycle (the one in use then grey behind it)."
                          if profile.vehicle_speed_kmh is not None else
                          "Load profile of the Operating Point tab – it follows every input.")
        self.info.setVisible(profile is None)
        for c in (self.time_canvas, self.map_canvas):
            c.setToolTip("" if profile is None else f"<p>{self.info.text()}</p>")
        self._draw()

    def set_preview(self, name: str, time, speed_kmh) -> None:
        self._preview = (name, time, speed_kmh)
        self._draw_time()

    def clear_preview(self) -> None:
        if self._preview is not None:
            self._preview = None
            try:
                self._draw_time()
            except RuntimeError:  # the cycle list closing while the window is closed: its toolbar is already gone
                pass

    def refresh_theme(self) -> None:
        """The theme changed: both figures with the new colours (a figure keeps the face colour it was created
        with)."""
        from matplotlib import rcParams

        for fig in (self.time_fig, self.map_fig):
            fig.set_facecolor(rcParams["figure.facecolor"])
        self._draw()

    def _draw(self) -> None:
        self._draw_time()
        self.map_fig.clear()
        if self._profile is not None:
            plot_profile_map(self.map_fig, self._profile, *self._map_args)
        self.map_canvas.draw_idle()

    def _draw_time(self) -> None:
        self.time_fig.clear()
        p = self._profile
        if p is not None:
            if p.vehicle_speed_kmh is not None:
                plot_drive_cycle(self.time_fig, p, self._preview)
            else:
                plot_profile_time(self.time_fig, p)
        self.time_canvas.draw_idle()
