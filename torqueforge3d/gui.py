"""TorqueForge with a 3D model view – the normal TorqueForge window plus a 2D/3D switch.

Started with ``TorqueForge.bat`` (or ``uv run --group 3d python -m torqueforge3d.gui``). The main window
(``torqueforge.gui.app``) is the same: :class:`Flux3dExtension` is its extension (``torqueforge.gui.extension``) and adds

* for the radial-flux machines a view "3D Model" next to the Cross-Section (as for the axial- and transverse-flux
  machines): an interactive OpenGL view of the 3D model, to look at – no 3D simulation (left mouse button: rotate,
  wheel: zoom, middle button / Ctrl + left: pan). It follows every input and Display › show stator / rotor; as in the
  3D views of the axial- and transverse-flux machines a bar above it switches between *One sector* and *Full
  machine* and hides components (*Components*: stator core, the coils of every phase, rotor core, magnets, shaft …).
  The magnets are drawn in the segments of the Materials step (magnet losses), split into their north (red) and
  south (green) half, a step-skewed rotor in its turned segments. A second bar sets the opacity of stator, coils,
  rotor and magnets and explodes the rotor (exploded view). The rotor has the length of the stator (rotor overhang
  and axial offset are not used for now).
* Export Geometry also offers STEP (the 3D model);
* the 3D view settings are stored in the project file (key ``"view3d"`` of the inputs; the original window
  ignores it).
* at the top of the Topology step the machine class: Radial Flux (the TorqueForge workflow) | Axial Flux. The steps
  stay the same: Topology shows the AFM topologies, Geometry the AFM stator / rotor forms and the Pole Slot Combination
  Matrix of the tooth-coil windings, Analyses the AFM model card; Windings, Materials, Operating Point, Calibration,
  FEMM and Display are the TorqueForge tabs as they are (:mod:`torqueforge3d.afm.gui_afm`). The right side shows the
  AFM views (Cross-Section, 3D Model, Winding, Results) and the B–H curves. The AFM inputs, view settings and the
  summary of the last results are stored under the key ``"afm"``.
* machine class Transverse Flux: the same workflow as Axial Flux (:mod:`torqueforge3d.tfm.gui_tfm`) – Topology shows
  the TFM topologies, Geometry the TFM stator / rotor forms, Analyses the TFM model card; the
  TorqueForge tabs are shared; the views are the TFM Cross-Section (with the dimensions), 3D Model and Results (with
  the 3D field). The TFM inputs are stored under the key ``"tfm"``.
"""

from __future__ import annotations

import math
import sys

import numpy as np
from PySide6.QtCore import QEvent, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from torqueforge.femm import build_model
from torqueforge.geometry import MACHINE_TYPES
from torqueforge.gui import app as tf_app
from torqueforge.gui import look, theme
from torqueforge.gui.analysis_cards import DONE, FAILED, IDLE, RUNNING
from torqueforge.gui.extension import WindowExtension
from torqueforge.gui.tables import info_table
from torqueforge.gui.widgets import ParamForm
from torqueforge.winding import parallel_path_options

from . import ROTOR, STATOR, build_model3d
from .afm.evaluation import HIDDEN_ROWS as AFM_HIDDEN_ROWS
from .afm.evaluation import MATERIAL_GROUPS as AFM_MATERIAL_GROUPS
from .afm.gui_afm import PROJECT_KEY as AFM_KEY
from .afm.gui_afm import STUDIES as AFM_STUDIES
from .afm.gui_afm import VIEW_NAMES as AFM_VIEW_NAMES
from .afm.gui_afm import AfmWorkspace, MachineClassSwitch
from .analyses3d import EXTRA_RUN_KEYS
from .evaluation3d import EXTRA_BH
from .evaluation3d import HIDDEN_ANALYSIS_ROWS as FLUX3D_HIDDEN_ANALYSIS_ROWS
from .evaluation3d import VIS_TYPE as AFM_VIS_TYPE
from .surface import CATEGORIES, components_of, explode_offsets, surface_mesh
from .tfm.gui_tfm import PROJECT_KEY as TFM_KEY
from .tfm.gui_tfm import TfmWorkspace

# Rotor overhang and axial rotor offset of the 3D model: not used for now (the rotor has the stator length). To bring
# them back, restore these inputs (with the import of Param) and the lines marked "overhang" below.
# VIEW_PARAMS = (
#     Param("rotor_overhang", "Rotor overhang per side [mm]", 0.0, minimum=-1000.0, maximum=1000.0, decimals=2,
#           help="How far the rotor (core, magnets, shaft, field winding) reaches beyond the stator at each end: "
#                "rotor length = active length + 2 × overhang. Negative: a rotor shorter than the stator."),
#     Param("rotor_offset", "Axial rotor offset [mm]", 0.0, minimum=-1000.0, maximum=1000.0, decimals=2,
#           help="Axial shift of the rotor centre against the stator centre (asymmetric overhang)."),
# )
FIELD_CMAP = "turbo"  # colour map of the |B| colouring (the 3D views of the AFM / TFM)
CATEGORY_LABELS = {"stator": "Stator", "coils": "Coils", "rotor": "Rotor", "magnets": "Magnets", "housing": "Housing",
                   "coolant": "Coolant"}
CUTS = (  # key, label, unit, tooltip, kept side (normal, inverted) – as the 3D field view of the axial-flux machines
    ("z", "Axial z", " mm", "The plane z = const (perpendicular to the axis)", ("Keep below", "Keep above")),
    ("theta", "Angle θ", " °", ("The half-plane θ = const: an r–z section (at 270° of the full machine "
                                            "a quarter is cut away)"), ("Keep below", "Keep above")),
    ("r", "Radial r", " mm", "The cylinder r = const", ("Keep inside", "Keep outside")),
)
CUT_STEPS = 1000  # slider resolution of the cuts
CUT_FACE_LIGHT = 1.0  # brightness of the cut faces relative to the surfaces
EXPLODE_TIP = ("Exploded view: the rotor leaves the stator, then its shaft, sleeve, magnets (segments) and field coils "
               "move apart")
EXPLODE_STAGED_TIP = ("Exploded view: the end caps with their bearings move out, the rotor leaves the stator (in its "
                      "housing), then the shaft, sleeve, magnets (segments) and field coils move apart")
SEGMENT_KEYS = ("magnet_seg_width", "magnet_seg_axial")  # Materials step: magnet segments (drawn in 3D)
MIN_OPACITY = 0.1
# camera presets of the 3D view: key, button, tooltip; (elevation, azimuth) [deg]; keys of the view
VIEW_PRESETS = (("iso", "Fit", ("Fit the whole machine into the view, seen from the front at an angle "
                                  "(also: double click fits, keys Home / F)")),
                ("axial", "Axial", "Look along the axis (key 2)"),
                ("side", "Side", "Look from the side, across the axis (key 3)"))
VIEW_ANGLES = {"iso": (28, -55), "axial": (90, -90), "side": (0, -90)}
VIEW_KEYS = {Qt.Key.Key_Home: "iso", Qt.Key.Key_F: "", Qt.Key.Key_1: "iso", Qt.Key.Key_2: "axial",
             Qt.Key.Key_3: "side"}
PROJECT_KEY = "view3d"  # inputs key of the 3D view settings in the project file
# axial-flux class: its components in the Calibration tab
AFM_CAL_BOXES = ("Stator lamination", "Rotor lamination", "Magnets", "Windings")
AFM_RUN_KEYS = tuple(run for _s, run, _st, _n in AFM_STUDIES)
# the further analyses of the 3D classes (torqueforge3d.analyses3d): flux maps, torque–speed, demagnetisation – their
# TorqueForge cards (the mechanics of the 3D classes are not offered for now)
FLUX3D_EXTRA_RUN_KEYS = tuple(k for k in EXTRA_RUN_KEYS if k != "run_mech")
# TFM rotations: their positions are given per 180° el. (= 3 × the TorqueForge value per 60° el., which the radial- and
# axial-flux classes keep): (TorqueForge key, label, tooltip)
POSITIONS_180 = (
    ("steps_per_60", "Positions per 180° el.",
     ("Rotor positions over half an electrical period (the other half follows from the symmetry); a multiple of 3, "
      "so that the three phases (120° el. apart) fall on solved positions.")),
    ("oc_steps_per_60", "Open-circuit positions per 180° el.",
     ("Rotor positions of the open-circuit rotation over half an electrical period; a multiple of 3. The cogging "
      "torque needs a fine resolution of its period.")),
)
EXTRA_BH_SUFFIX = " – 3D models (AFM / TFM)"


def _row_visible(form: ParamForm, key_or_editor, on: bool) -> None:
    """Show / hide one row of a form: a parameter key or the editor of an extra row."""
    if isinstance(key_or_editor, str):
        row = form._rows.get(key_or_editor)
    else:
        row = key_or_editor
        while row is not None and row.parentWidget() is not form:
            row = row.parentWidget()
    if row is not None:
        form._layout.setRowVisible(row, on)


def _gl_options(opacity: float) -> dict:
    """GL state of a mesh: opaque, or translucent without depth writes (what lies behind stays visible)."""
    from OpenGL import GL

    if opacity >= 1.0:
        return {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False, GL.GL_CULL_FACE: False, "glDepthMask": (GL.GL_TRUE,)}
    return {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: True, GL.GL_CULL_FACE: False, "glDepthMask": (GL.GL_FALSE,),
            "glBlendFuncSeparate": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)}


def _turn_xyz(tri: np.ndarray, deg: float) -> np.ndarray:
    """Points (…, 3) turned by ``deg`` [deg] about the z axis."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    out = np.array(tri, dtype=float, copy=True)
    x, y = out[..., 0].copy(), out[..., 1]
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out.astype(np.asarray(tri).dtype if np.asarray(tri).dtype.kind == "f" else float)


def _mesh_item_class(gl):
    """GLMeshItem that switches depth writes back on after painting (a translucent item turns them off, and the
    next frame can only clear the depth buffer with depth writes on)."""
    from OpenGL import GL

    class MeshItem(gl.GLMeshItem):
        def paint(self):
            try:
                super().paint()
            finally:
                GL.glDepthMask(GL.GL_TRUE)

    return MeshItem


class StepExportDialog(QDialog):
    """Options of the STEP export: the whole machine or the modelled sector, with or without the air regions."""

    def __init__(self, sector: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Export STEP")
        v = QVBoxLayout(self)
        self.full = QRadioButton("Whole machine")
        self.full.setChecked(True)
        self.sector = QRadioButton(f"Modelled sector only ({sector})")
        self.sector.setToolTip("The part of the machine that the FEM models solve, with its (anti-)periodic sides")
        v.addWidget(self.full)
        v.addWidget(self.sector)
        self.air = QCheckBox("Include the air regions (air gap, slots, end region) – a model ready for FEM")
        self.air.setToolTip("Without: only the machine parts (iron, magnets, coils). With: also every air region up "
                            "to the boundary of the model domain; all solids share their faces (conformal).")
        v.addWidget(self.air)
        hint = QLabel("Units mm. The solids are named after the regions of the 3D model (e.g. magnet/L2/0u: magnet "
                      "magnetised along +z).")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        v.addWidget(hint)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)


class FieldBar(QWidget):
    """Colour bar of the field display (colour map ``FIELD_CMAP``, 0 … vmax): upright, at the left of the model."""

    WIDTH, LENGTH = 74, 206

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.vmax, self.label = 1.0, "|B|"
        self.vmin, self.unit, self.fmt, self.note, self.cmap = 0.0, "T", ".2f", "(grey: outside the FEM mesh)", FIELD_CMAP
        self.setFixedWidth(self.WIDTH)
        self.setMinimumHeight(120)

    def set_range(self, vmax: float, label: str = "|B|", *, vmin: float = 0.0, unit: str = "T", fmt: str = ".2f",
                  note: str = "(grey: outside the FEM mesh)", cmap: str = FIELD_CMAP) -> None:
        self.vmax, self.label = float(vmax), label
        self.vmin, self.unit, self.fmt, self.note, self.cmap = float(vmin), unit, fmt, note, cmap
        self.setToolTip(" ".join(filter(None, (label, note))))
        self.update()

    def paintEvent(self, _event) -> None:
        from matplotlib import colormaps
        from PySide6.QtGui import QPainterPath

        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        n = min(self.LENGTH, self.height() - 60)
        y0 = (self.height() - n) / 2
        number = lambda v: f"{v:{self.fmt}}".rstrip("0").rstrip(".") if "." in f"{v:{self.fmt}}" else f"{v:{self.fmt}}"
        center = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
        p.setPen(QColor(t.text))
        p.drawText(QRectF(0, y0 - 38, self.WIDTH, 16), center, self.label)
        p.setPen(QColor(t.muted))
        p.drawText(QRectF(0, y0 - 22, self.WIDTH, 16), center, f"{number(self.vmax)} {self.unit}".strip())
        p.drawText(QRectF(0, y0 + n + 6, self.WIDTH, 16), center, number(self.vmin))
        grad = QLinearGradient(0, y0 + n, 0, y0)
        cmap = colormaps[self.cmap]
        for s in np.linspace(0.0, 1.0, 17):
            r, g, b, _a = cmap(s)
            grad.setColorAt(float(s), QColor.fromRgbF(r, g, b))
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.WIDTH / 2 - 6, y0, 12, n), 4, 4)
        p.fillPath(path, grad)
        p.end()


def cut_rows(rows, label: str, unit: str, tip: str, sides: tuple, steps: int, decimals: int, on: bool) -> tuple:
    """The two rows of a cut in a "View" menu: its check box and – while it is on – the slider, the value and the button
    of the side that is kept; ``(check, slider, value, button)``."""
    from PySide6.QtWidgets import QPushButton

    from torqueforge.gui.widgets import DoubleSpin

    check = QCheckBox(label)
    check.setToolTip(tip)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, steps)
    slider.setToolTip(tip)
    spin = DoubleSpin()
    spin.setDecimals(decimals)
    spin.setSuffix(unit)
    spin.setKeyboardTracking(False)
    spin.setFixedWidth(74)
    side = QPushButton(sides[0])
    side.setObjectName("small")
    side.setCheckable(True)
    side.setFixedWidth(86)
    side.setToolTip("Which side of the machine is kept at this cut")
    details = QWidget()
    row = QHBoxLayout(details)
    row.setContentsMargins(24, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(slider, 1)
    row.addWidget(spin)
    row.addWidget(side)
    check.toggled.connect(details.setVisible)
    check.setChecked(on)
    details.setVisible(on)
    rows.addWidget(check)
    rows.addWidget(details)
    return check, slider, spin, side


class View3D(QWidget):
    """Interactive 3D view of a model (pyqtgraph OpenGL) in a card, with the "View" menu (directions, opacity per
    category, cuts, exploded view; :mod:`torqueforge.gui.view_menu`) and a colour legend.

    Every moving unit of the surface mesh (:class:`torqueforge3d.surface.Unit`) is one mesh item (and one outline
    item); the exploded view only changes their translations, the opacity only their colours and GL state. A mesh with
    solids (the radial-flux machines, :attr:`SurfaceMesh.solids`) can be cut (:mod:`torqueforge3d.cut3d`): *Cut*
    opens the three cuts – axial (z), circumferential (θ, an r–z half-plane) and radial (r) – each with its own
    slider and the side it keeps; the surfaces beyond every active cut are left out and every solid shows its face on
    the cut (in its material colour or coloured by the field). The cuts belong to the assembled machine: in the
    exploded view the cut parts move apart with their faces.
    """

    field_toggled = Signal(bool)  # the |B| colouring was switched on / off
    sector_cut = 0.75  # the θ cut of one sector at first: the share of the sector kept (full circle: 270° of 360°)

    def __init__(self, parent: QWidget | None = None, frame: bool = True):
        from torqueforge.gui.view_menu import LegendRow, ViewCard

        super().__init__(parent)
        self._field = None  # (n, 3, 4) field colours per triangle corner, or None
        self._face_values = None  # field on the cut faces: callable(solid index, points (m, 3)) -> values
        self._face_cmap = None  # (colour map, lo, hi) of the field on the cut faces
        self._faces = None  # cut faces of the current cuts: unit -> list of (triangles, solid index)
        self._drawn: dict[int, tuple] = {}  # unit -> (triangles, corner colours) as drawn (cut)
        self._cuttable = False  # the mesh has solids: the cuts are offered
        self._cuts_restored = False  # the cuts come from a project: not reset by its first model
        self.rotor_angle = 0.0  # the rotor bodies turned by this angle [deg] (field views of the results)
        self._rotor_units = np.zeros(0, bool)  # unit -> it turns with the rotor
        self._outlines = True  # the outline segments drawn
        v = QVBoxLayout(self)
        v.setContentsMargins(*((20, 16, 20, 20) if frame else (0, 0, 0, 0)))
        self.card = ViewCard(frame=frame)
        v.addWidget(self.card)
        self.info = QLabel()  # what the view shows: the tooltip of the "View" button; a message instead of a model: shown
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info.setObjectName("hint")
        self.info.hide()
        self.card.message.addWidget(self.info)
        self.opacity = dict.fromkeys(CATEGORIES, 1.0)
        self.explode = 0.0
        self._build_controls()
        self.gl = None
        self._items: list = []  # (mesh item, outline item or None, unit index)
        self._mesh = None
        self._unit_box = np.zeros((0, 2, 3))  # bounding box of every unit (assembled)
        self._framed = None  # (centre, size) of the view the camera was last fitted to
        try:
            import pyqtgraph.opengl as gl

            self._glmod = gl
            self._mesh_item = _mesh_item_class(gl)
            self.gl = gl.GLViewWidget()
            self.gl.setBackgroundColor(theme.current().plot_bg)
            self.gl.installEventFilter(self)  # (double click / keys: fit and preset views)
            self.card.set_view(self.gl)
        except Exception as e:  # noqa: BLE001 – no pyqtgraph / OpenGL: say what is missing
            msg = QLabel(f"The 3D view needs pyqtgraph and PyOpenGL (uv sync --group 3d):\n{e}")
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg.setWordWrap(True)
            self.card.set_view(msg)
        self.legend = LegendRow()
        self.card.footer.addWidget(self.legend)
        self.field_bar = FieldBar()
        self.field_bar.setVisible(False)
        self.card.body.insertWidget(0, self.field_bar)

    # ---------------------------------------------------------------- controls
    def _build_controls(self) -> None:
        """The "View" menu: the directions, *Opacity* (opens a slider per category), *Cut* (the three cuts, each with its
        slider while it is on), the exploded view; the pages put the extent above and the components below."""
        from PySide6.QtWidgets import QPushButton

        from torqueforge.gui.widgets import DoubleSpin

        def indented(left: int) -> tuple[QWidget, QVBoxLayout]:
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.setContentsMargins(left, 0, 0, 0)
            lay.setSpacing(8)
            return w, lay

        menu = self.card.menu
        self.menu_top = QVBoxLayout()  # (the extent: added by the page)
        self.menu_top.setSpacing(8)
        menu.addLayout(self.menu_top)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.view_buttons: dict[str, QPushButton] = {}
        for key, text, tip in VIEW_PRESETS:  # (back to a known view after zooming / panning away)
            btn = QPushButton(text)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, k=key: self.fit_view(k))
            row.addWidget(btn, 1)
            self.view_buttons[key] = btn
        menu.addLayout(row)
        self.card.line()
        self.opacity_check = QCheckBox("Opacity")
        self.opacity_check.setToolTip("Show the opacity sliders of the stator, coils, rotor, magnets, housing and "
                                      "coolant")
        menu.addWidget(self.opacity_check)
        self.opacity_panel, rows = indented(24)
        self.opacity_check.toggled.connect(self.opacity_panel.setVisible)
        self.opacity_panel.setVisible(False)
        self.opacity_sliders: dict[str, QSlider] = {}
        self._opacity_labels: dict[str, QLabel] = {}
        for cat in CATEGORIES:
            lab = QLabel(CATEGORY_LABELS[cat])
            lab.setObjectName("hint")
            lab.setFixedWidth(62)
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(round(100 * MIN_OPACITY), 100)
            s.setValue(100)
            s.setToolTip(f"Opacity of the {CATEGORY_LABELS[cat].lower()} (10 … 100 %)")
            s.valueChanged.connect(lambda val, c=cat: self.set_opacity(c, val / 100))
            self.opacity_sliders[cat] = s
            self._opacity_labels[cat] = lab
            row = QHBoxLayout()
            row.addWidget(lab)
            row.addWidget(s, 1)
            rows.addLayout(row)
        menu.addWidget(self.opacity_panel)
        self.cut_check = QCheckBox("Cut")
        self.cut_check.setToolTip("Cut the machine in the three directions (axial, circumferential, radial): the "
                                  "parts beyond a cut are left out, every part shows its face on the cut")
        self.cut_check.toggled.connect(self._on_cut)
        self.cut_check.setVisible(False)  # (only a model with solids: the radial-flux machines)
        menu.addWidget(self.cut_check)
        # the cuts (as the 3D field view of the axial-flux machines)
        self.cut_panel, rows = indented(24)
        self.cut_checks: dict[str, QCheckBox] = {}
        self.cut_sliders: dict[str, QSlider] = {}
        self.cut_spins: dict[str, DoubleSpin] = {}
        self.invert_buttons: dict[str, QPushButton] = {}
        self._cut_ranges: dict[str, tuple[float, float]] = {k: (0.0, 1.0) for k, *_ in CUTS}
        self._cut_values: dict[str, float] = {}
        for key, label, unit, tip, sides in CUTS:
            c, s, sp, b = cut_rows(rows, label, unit, tip, sides, CUT_STEPS, 1, key == "theta")
            c.toggled.connect(lambda _on: self._apply_cut())
            s.valueChanged.connect(lambda val, k=key: self._on_cut_slider(k, val))
            s.sliderReleased.connect(self._flush_cut)
            sp.valueChanged.connect(lambda val, k=key: self.set_cut(k, val))
            b.toggled.connect(lambda on, btn=b, sd=sides: self._on_invert(btn, sd, on))
            self.cut_checks[key], self.cut_sliders[key], self.cut_spins[key] = c, s, sp
            self.invert_buttons[key] = b
        self.cut_panel.setVisible(False)
        menu.addWidget(self.cut_panel)
        row = QHBoxLayout()
        self.explode_name = QLabel("Explode")
        self.explode_name.setObjectName("hint")
        row.addWidget(self.explode_name)
        self.explode_slider = QSlider(Qt.Orientation.Horizontal)
        self.explode_slider.setRange(0, 100)
        self.explode_slider.setToolTip(EXPLODE_TIP)
        self.explode_slider.valueChanged.connect(lambda val: self.set_explode(val / 100))
        row.addWidget(self.explode_slider, 1)
        self.explode_label = QLabel("0 %")
        self.explode_label.setMinimumWidth(40)
        self.explode_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.explode_label)
        menu.addLayout(row)
        self.field_check = QCheckBox("|B|")
        self.field_check.setToolTip("Colour the surfaces by the flux density |B| of the last 3D FEM solution "
                                    "(Topology › 3D FEM)")
        self.field_check.toggled.connect(self.field_toggled)
        menu.addWidget(self.field_check)

    def add_components(self, button) -> None:
        """The *Components* menu of the page, at the end of the "View" menu."""
        self.card.line()
        button.setObjectName("menuRow")
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.card.menu.addWidget(button)

    def settings(self) -> dict:
        """Opacities, explosion and cuts (for the project file)."""
        return {"opacity": dict(self.opacity), "explode": self.explode, "cut": self.cut_check.isChecked(),
                "cuts": {k: {"on": self.cut_checks[k].isChecked(), "value": self._cut_values.get(k),
                             "invert": self.invert_buttons[k].isChecked()} for k, *_ in CUTS}}

    def apply_settings(self, values: dict) -> None:
        for cat, val in (values.get("opacity") or {}).items():
            if cat in self.opacity_sliders:
                self.opacity_sliders[cat].setValue(round(100 * min(max(float(val), MIN_OPACITY), 1.0)))
        if any(v < 1.0 for v in self.opacity.values()):  # a translucent part: the sliders stay in view
            self.opacity_check.setChecked(True)
        self.explode_slider.setValue(round(100 * min(max(float(values.get("explode", 0.0)), 0.0), 1.0)))
        cuts = values.get("cuts") or {}
        for key, *_ in CUTS:
            c = cuts.get(key) or {}
            with QSignalBlocker(self.cut_checks[key]), QSignalBlocker(self.invert_buttons[key]):
                self.cut_checks[key].setChecked(bool(c.get("on", key == "theta")))
                self.invert_buttons[key].setChecked(bool(c.get("invert", False)))
                self._label_invert(key)
            if c.get("value") is not None:
                self._cut_values[key] = float(c["value"])
            else:
                self._cut_values.pop(key, None)
        self._cuts_restored = True  # (the next model keeps these values, whatever its sector)
        with QSignalBlocker(self.cut_check):
            self.cut_check.setChecked(bool(values.get("cut", False)))
        for c in self.cut_checks.values():  # (their signals were blocked: the rows below them follow)
            row = self.cut_panel.layout()
            row.itemAt(row.indexOf(c) + 1).widget().setVisible(c.isChecked())
        self.cut_panel.setVisible(self.cut_check.isChecked() and self._cuttable)
        self._sync_cut_widgets()
        self._apply_cut()

    # ---------------------------------------------------------------- content
    def set_mesh(self, mesh, info: str, reset_camera: bool) -> None:
        from torqueforge.gui.view_menu import short_legend

        self._say(info, shown=False)
        self.legend.set_entries(short_legend(mesh.legend))
        present = {u.category for u in mesh.units}
        for cat, s in self.opacity_sliders.items():
            s.setEnabled(cat in present)
            # (housing and coolant only where there are such parts)
            on = cat in present or cat in ("stator", "coils", "rotor", "magnets")
            s.setVisible(on)
            self._opacity_labels[cat].setVisible(on)
        self._mesh = mesh
        self._field = None  # field colours belong to one mesh
        self._face_values = None
        self._faces = None
        self._drawn = {}
        self.field_bar.setVisible(False)
        self.legend.setVisible(True)
        self._rotor_units = np.array([bool(getattr(u, "rotor", False)) for u in mesh.units], bool)
        cuttable = self._cuttable = bool(getattr(mesh, "solids", None))
        self.cut_check.setVisible(cuttable)
        self.cut_panel.setVisible(cuttable and self.cut_check.isChecked())
        staged = any(any(u.last) for u in mesh.units) and cuttable
        self.explode_slider.setToolTip(EXPLODE_STAGED_TIP if staged else EXPLODE_TIP)
        if cuttable:
            self._set_cut_ranges(mesh)
        if self.gl is None:
            return
        gl = self._glmod
        for mesh_item, line_item, _u in self._items:
            self.gl.removeItem(mesh_item)
            if line_item is not None:
                self.gl.removeItem(line_item)
        self._items = []
        n_units = len(mesh.units)
        self._unit_box = np.zeros((n_units, 2, 3))
        if len(mesh.triangles):
            order = np.argsort(mesh.unit, kind="stable")
            bounds = np.searchsorted(mesh.unit[order], np.arange(n_units + 1))
            l_order = np.argsort(mesh.line_unit, kind="stable")
            l_bounds = np.searchsorted(mesh.line_unit[l_order], np.arange(n_units + 1))
            segs = mesh.lines.reshape(-1, 2, 3)
            for u, unit in enumerate(mesh.units):
                sel = order[bounds[u]:bounds[u + 1]]
                if not len(sel):
                    continue
                tri = mesh.triangles[sel]
                pts = tri.reshape(-1, 3)
                self._unit_box[u] = pts.min(axis=0), pts.max(axis=0)
                # indexed mesh data (pyqtgraph 0.14 colours only part of an unindexed mesh with face colours)
                md = gl.MeshData(vertexes=pts, faces=np.arange(len(pts)).reshape(-1, 3),
                                 faceColors=mesh.colors[sel].copy())
                item = self._mesh_item(meshdata=md, smooth=False, computeNormals=False)  # shading: precomputed
                item._base_colors = mesh.colors[sel]
                item._category = unit.category
                item._sel = sel
                item._pts = pts
                item._unit = u
                line = None
                lsel = l_order[l_bounds[u]:l_bounds[u + 1]]
                item._segs = segs[lsel] if len(lsel) else np.zeros((0, 2, 3))
                if len(lsel):
                    line = gl.GLLinePlotItem(pos=item._segs.reshape(-1, 3).astype(np.float32), mode="lines",
                                             width=1.0, antialias=True, glOptions="translucent")
                    line.setDepthValue(1)
                self._items.append((item, line, u))
            for item, line, _u in self._items:
                self._style(item, line)
                self.gl.addItem(item)
                if line is not None:
                    line.setVisible(self._outlines)
                    self.gl.addItem(line)
        self._apply_explode()
        lo, hi = self._extent()
        center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        self._framed = (center, size)  # the exploded view follows from here
        if reset_camera and len(mesh.triangles):
            self.fit_view("iso")

    def fit_view(self, view: str = "") -> None:
        """Fit the whole model into the view (zoom and pan reset); ``view``: also turn the camera to the preset
        "iso", "axial" or "side" ("": keep its direction)."""
        if self.gl is None or self._mesh is None or not len(self._mesh.triangles):
            return
        from pyqtgraph import Vector

        lo, hi = self._extent()
        center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        self._framed = (center, size)
        angles = VIEW_ANGLES.get(view)
        self.gl.opts["fov"] = 40
        if angles is None:
            self.gl.setCameraPosition(pos=Vector(*center), distance=2.1 * size)
        else:
            self.gl.setCameraPosition(pos=Vector(*center), distance=2.1 * size, elevation=angles[0],
                                      azimuth=angles[1])

    def eventFilter(self, obj, event) -> bool:
        """The 3D view: double click fits the model, Home / F fit it, 1 / 2 / 3 the iso, axial and side view."""
        if obj is self.gl:
            t = event.type()
            if t == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.fit_view()
                return True
            if t == QEvent.Type.KeyPress and not event.modifiers():
                view = VIEW_KEYS.get(event.key())
                if view is not None:
                    self.fit_view(view)
                    return True
        return super().eventFilter(obj, event)

    def _say(self, text: str, shown: bool) -> None:
        self.info.setText(text)
        self.info.setVisible(shown and bool(text))
        self.card.button.setToolTip(f"<p>{text}</p>" if text else "")

    def set_info(self, text: str) -> None:
        """What the view shows (the tooltip of its button)."""
        self._say(text, shown=False)

    def set_message(self, text: str) -> None:
        self._say(text, shown=True)

    # ---------------------------------------------------------------- opacity
    def _edge_color(self, opacity: float) -> tuple:
        base = (0.1, 0.1, 0.1, 0.35) if not theme.current().dark else (0.9, 0.9, 0.9, 0.25)
        return (*base[:3], base[3] * opacity)

    def _style(self, item, line) -> None:
        """Colours and GL state of a unit for the opacity of its category (opaque items drawn first)."""
        a = self.opacity[item._category]
        cuts = self.active_cuts()
        if cuts:  # the cut surfaces and the cut faces, colours per corner
            pts, cols = self._drawn_unit(item)
            cols = cols.reshape(-1, 4).copy()
            cols[:, 3] *= a
            md = self._glmod.MeshData(vertexes=pts.reshape(-1, 3), faces=np.arange(len(cols)).reshape(-1, 3),
                                      vertexColors=cols)
        else:
            faces = np.arange(len(item._pts)).reshape(-1, 3)
            if self._field is not None:  # colours per corner: the field
                cols = self._field[item._sel].reshape(-1, 4).copy()
                cols[:, 3] *= a
                md = self._glmod.MeshData(vertexes=item._pts, faces=faces, vertexColors=cols)
            else:
                cols = item._base_colors.copy()
                cols[:, 3] *= a
                md = self._glmod.MeshData(vertexes=item._pts, faces=faces, faceColors=cols)
        item.setMeshData(meshdata=md)
        item.setGLOptions(_gl_options(a))
        item.setDepthValue(0 if a >= 1.0 else 10)
        if line is not None:
            segs = item._segs
            if cuts:
                from .cut3d import clip_lines

                segs = clip_lines(segs, cuts)
            line.setData(pos=segs.reshape(-1, 3).astype(np.float32) if len(segs) else np.zeros((0, 3), np.float32),
                         color=self._edge_color(a))

    def set_opacity(self, cat: str, value: float) -> None:
        """Opacity (0.1 … 1) of the stator, coils, rotor, magnets, housing or coolant."""
        value = min(max(float(value), MIN_OPACITY), 1.0)
        if self.opacity.get(cat) == value:
            return
        self.opacity[cat] = value
        s = self.opacity_sliders[cat]
        with QSignalBlocker(s):
            s.setValue(round(100 * value))
        for item, line, _u in self._items:
            if item._category == cat:
                self._style(item, line)
        if self.gl is not None:
            self.gl.update()

    def set_field(self, colors: np.ndarray | None, vmax: float = 0.0, label: str = "|B|", *, face_values=None,
                  **bar) -> None:
        """Colour the current mesh by a field: ``colors`` (n, 3, 4) per triangle corner (see
        :func:`torqueforge3d.surface.field_colors`), range 0 … ``vmax`` (``bar``: the other arguments of
        :meth:`FieldBar.set_range`, e.g. ``vmin``, ``unit``, ``cmap``); ``face_values``: the field on the cut faces
        (callable(solid index, points (m, 3)) -> values); None: the material colours again."""
        if colors is not None and (self._mesh is None or len(colors) != len(self._mesh.triangles)):
            return  # computed for another mesh
        self._field = colors
        self._face_values = face_values if colors is not None else None
        self._face_cmap = (bar.get("cmap", FIELD_CMAP), float(bar.get("vmin", 0.0)), float(vmax))
        self._drawn = {}
        self.field_bar.set_range(vmax, label, **bar)
        self.field_bar.setVisible(colors is not None)
        self.legend.setVisible(colors is None)
        for item, line, _u in self._items:
            self._style(item, line)
        if self.gl is not None:
            self.gl.update()

    # ---------------------------------------------------------------- cuts
    def _set_cut_ranges(self, mesh) -> None:
        """The ranges of the cut sliders from the extent of the model; the cuts stay where they were (inside)."""
        lo, hi = mesh.extent
        r_max = float(np.hypot(mesh.triangles[..., 0], mesh.triangles[..., 1]).max()) if len(mesh.triangles) else 1.0
        th = tuple(getattr(mesh, "theta_range", (0.0, 360.0)))
        new = {"z": (float(lo[2]), float(hi[2])), "theta": (float(th[0]), float(th[1])), "r": (0.0, r_max)}
        defaults = {"z": 0.5 * (new["z"][0] + new["z"][1]),
                    "theta": th[0] + (0.75 if th[1] - th[0] >= 359.999 else self.sector_cut) * (th[1] - th[0]),
                    "r": 0.6 * r_max}
        restored, self._cuts_restored = self._cuts_restored, False
        if new["theta"] != self._cut_ranges.get("theta") and not restored:  # another sector: the θ cut from its default
            self._cut_values.pop("theta", None)
        self._cut_ranges = new
        for key, (a, b) in new.items():
            v = self._cut_values.get(key, defaults[key])
            self._cut_values[key] = min(max(v, a), b)
        self._sync_cut_widgets()

    def _sync_cut_widgets(self) -> None:
        for key, (a, b) in self._cut_ranges.items():
            v = self._cut_values.get(key, 0.5 * (a + b))
            with QSignalBlocker(self.cut_sliders[key]), QSignalBlocker(self.cut_spins[key]):
                self.cut_spins[key].setRange(a, b)
                self.cut_spins[key].setValue(v)
                self.cut_sliders[key].setValue(round(CUT_STEPS * (v - a) / max(b - a, 1e-12)))

    def active_cuts(self) -> dict:
        """key -> (value, inverted) of the cuts that cut the model (none while *Cut* is off or not offered)."""
        if not self.cut_check.isChecked() or not self._cuttable or self._mesh is None:
            return {}
        return {k: (self._cut_values.get(k, 0.0), self.invert_buttons[k].isChecked()) for k, *_ in CUTS
                if self.cut_checks[k].isChecked()}

    def set_cut(self, key: str, value: float) -> None:
        a, b = self._cut_ranges[key]
        value = min(max(float(value), a), b)
        if self._cut_values.get(key) == value:
            return
        self._cut_values[key] = value
        self._sync_cut_widgets()
        self._apply_cut()

    def _on_cut_slider(self, key: str, val: int) -> None:
        """A slider step: the value at once, the cut (~0.15 s for the faces of every solid) once the slider rests or
        is let go – dragging it does not stall the window at every step."""
        a, b = self._cut_ranges[key]
        value = min(max(a + (b - a) * val / CUT_STEPS, a), b)
        if self._cut_values.get(key) == value:
            return
        self._cut_values[key] = value
        with QSignalBlocker(self.cut_spins[key]):
            self.cut_spins[key].setValue(value)
        timer = getattr(self, "_cut_timer", None)
        if timer is None:
            timer = self._cut_timer = QTimer(self, singleShot=True, interval=150)
            timer.timeout.connect(self._apply_cut)
        timer.start()

    def _flush_cut(self) -> None:
        """The slider let go: the cut of its last value now."""
        timer = getattr(self, "_cut_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            self._apply_cut()

    def _label_invert(self, key: str) -> None:
        sides = next(sd for k, *_r, sd in CUTS if k == key)
        b = self.invert_buttons[key]
        b.setText(f"{sides[1] if b.isChecked() else sides[0]}")

    def _on_invert(self, button, sides: tuple, on: bool) -> None:
        button.setText(f"{sides[1] if on else sides[0]}")
        self._apply_cut()

    def _on_cut(self, on: bool) -> None:
        self.cut_panel.setVisible(on and self._cuttable)
        self._apply_cut()

    def _apply_cut(self) -> None:
        """Redraw every unit for the current cuts."""
        self._faces = None
        self._drawn = {}
        if self.gl is None or self._mesh is None:
            return
        for item, line, _u in self._items:
            self._style(item, line)
        self.gl.update()

    def _full_circle(self) -> bool:
        th = getattr(self._mesh, "theta_range", (0.0, 360.0))
        return th[1] - th[0] >= 359.999

    def _cut_h(self) -> float:
        lo, hi = self._mesh.extent
        return max(float(np.linalg.norm(hi - lo)) / 220.0, 0.3)

    def cut_faces(self) -> dict:
        """The faces of the solids on the active cuts: unit -> list of (triangles (m, 3, 3), solid index)."""
        if self._faces is None:
            from .cut3d import faces

            out: dict[int, list] = {}
            cuts = self.active_cuts()
            if cuts:
                solids = [self._turned_solid(s) for s in self._mesh.solids]
                for i, tri in faces(solids, cuts, self._cut_h(), self._full_circle()):
                    out.setdefault(self._mesh.solids[i].unit, []).append((tri, i))
            self._faces = out
        return self._faces

    def _drawn_unit(self, item) -> tuple[np.ndarray, np.ndarray]:
        """(triangles, corner colours (m, 3, 4)) of a unit as drawn with the cuts: its surfaces on the kept side and
        its faces on the cuts."""
        u = item._unit
        if u in self._drawn:
            return self._drawn[u]
        from .cut3d import clip
        from .surface import _shade

        cuts = self.active_cuts()
        tri = self._mesh.triangles[item._sel]
        cols = (self._field[item._sel] if self._field is not None
                else np.repeat(item._base_colors[:, None, :], 3, axis=1))
        ang = self._unit_angle(u)
        if ang:  # a turned rotor body: cut where it is drawn, kept at rest (the item turns it)
            tri = _turn_xyz(tri, ang)
        tri, cols, _i = clip(tri, cols, cuts, self._cut_h(), full_circle=self._full_circle())
        if ang:
            tri = _turn_xyz(tri, -ang)
        parts_t, parts_c = [tri], [cols]
        for ftri, si in self.cut_faces().get(u, []):
            solid = self._mesh.solids[si]
            if ang:
                ftri = _turn_xyz(ftri, -ang)
            if self._face_values is not None:
                vals = np.asarray(self._face_values(si, ftri.reshape(-1, 3)), float)
                cmap, lo, hi = self._face_cmap
                from matplotlib import colormaps

                rgba = colormaps[cmap](np.clip((np.nan_to_num(vals, nan=lo) - lo) / max(hi - lo, 1e-12), 0.0, 1.0))
                rgba[~np.isfinite(vals)] = (0.6, 0.6, 0.6, 1.0)
                fc = rgba.reshape(-1, 3, 4)
            else:
                fc = np.tile(np.asarray(solid.color, float), (len(ftri), 3, 1))
            fc = fc.copy()
            fc[..., :3] *= (CUT_FACE_LIGHT * _shade(ftri))[:, None, None]
            parts_t.append(ftri)
            parts_c.append(fc)
        out = (np.concatenate(parts_t).astype(np.float32), np.concatenate(parts_c).astype(np.float32))
        self._drawn[u] = out
        return out

    # ---------------------------------------------------------------- rotor position, outlines
    def _unit_angle(self, u: int) -> float:
        """The angle [deg] a unit is turned by: the rotor angle for the rotor's units, else 0."""
        return self.rotor_angle if self.rotor_angle and u < len(self._rotor_units) and self._rotor_units[u] else 0.0

    def _turned_solid(self, s):
        """A solid of the cuts where it is drawn (a rotor solid turned by the rotor angle)."""
        ang = self._unit_angle(s.unit)
        if not ang:
            return s
        import dataclasses

        from shapely import affinity

        return dataclasses.replace(
            s, polygon=None if s.polygon is None else affinity.rotate(s.polygon, ang, origin=(0, 0)),
            closed=None if s.closed is None else _turn_xyz(np.asarray(s.closed, float), ang))

    def set_rotor_angle(self, deg: float) -> None:
        """Turn the rotor bodies by ``deg`` about the axis (the rotor position of a field of the results); only the
        item transforms change – with a cut, the rotor bodies are cut again where they are drawn."""
        deg = float(deg or 0.0)
        if deg == self.rotor_angle:
            return
        self.rotor_angle = deg
        if self.active_cuts():
            self._faces = None
            for u in np.flatnonzero(self._rotor_units):
                self._drawn.pop(int(u), None)
            for item, line, u in self._items:
                if u < len(self._rotor_units) and self._rotor_units[u]:
                    self._style(item, line)
        self._apply_explode()

    def set_outlines(self, on: bool) -> None:
        """Draw the outlines (the borders of the bodies) or not."""
        self._outlines = bool(on)
        for _item, line, _u in self._items:
            if line is not None:
                line.setVisible(self._outlines)
        if self.gl is not None:
            self.gl.update()

    # ---------------------------------------------------------------- exploded view
    def _extent(self, t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        mesh = self._mesh
        if mesh is None or not len(self._unit_box):
            return np.zeros(3), np.zeros(3)
        off = explode_offsets(mesh.units, self.explode if t is None else t)
        used = [u for _i, _l, u in self._items] or list(range(len(mesh.units)))
        box = self._unit_box[used] + off[used][:, None, :]
        return box[:, 0].min(axis=0), box[:, 1].max(axis=0)

    def set_explode(self, t: float) -> None:
        """Explode the machine: 0 (assembled) … 1 (apart). Only the item translations change."""
        t = min(max(float(t), 0.0), 1.0)
        self.explode_label.setText(f"{round(100 * t)} %")
        if t == self.explode:
            return
        self.explode = t
        with QSignalBlocker(self.explode_slider):
            self.explode_slider.setValue(round(100 * t))
        self._apply_explode(follow=True)

    def _apply_explode(self, follow: bool = False) -> None:
        if self.gl is None or self._mesh is None:
            return
        off = explode_offsets(self._mesh.units, self.explode)
        for item, line, u in self._items:
            ang = self._unit_angle(u)
            for it in (item, line):
                if it is not None:
                    it.resetTransform()
                    if off[u].any():
                        it.translate(*off[u])
                    if ang:  # (after the explosion: its radial moves turn with it)
                        it.rotate(ang, 0, 0, 1)
        if follow and self._framed is not None:  # keep the exploded model in view (zoom and pan stay relative)
            from pyqtgraph import Vector

            lo, hi = self._extent()
            center, size = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
            c0, s0 = self._framed
            cam = self.gl.opts["center"]
            new = np.array([cam.x(), cam.y(), cam.z()]) + center - c0
            self.gl.setCameraPosition(pos=Vector(*new), distance=self.gl.opts["distance"] * size / max(s0, 1e-9))
            self._framed = (center, size)
        self.gl.update()


class Radial3dPage(QWidget):
    """The view "3D Model" of the radial-flux machines: *One sector* | *Full machine*, the *Components* menu (as the
    3D views of the axial- and transverse-flux machines) and the 3D viewer :attr:`view3d`."""

    changed = Signal()  # sector / full machine, hidden components

    def __init__(self, parent: QWidget | None = None):
        from torqueforge.gui.look import Segments

        from .afm.component_menu import ComponentButton
        from .surface import RADIAL_KINDS

        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        # the drawing of the machine, in its material colours: fields and temperatures on the 3D model are results
        # (Results › Fields › 3D, :class:`Field3dPage`)
        self.view3d = View3D()
        self.view3d.field_check.setVisible(False)
        extent = Segments((("sector", "One sector", "The smallest symmetric sector (the modelled part)"),
                           ("full", "Full machine", "All sectors around the axis (360°)")), stretch=True)
        self.sector_group = extent.group
        self.sector_group.idToggled.connect(lambda _i, on: on and self.changed.emit())
        self.view3d.menu_top.addWidget(extent)
        self.components = ComponentButton(kinds=RADIAL_KINDS, tooltip=(
            "Show or hide components of the machine: stator core, the coils of every phase, rotor core, magnets, "
            "shaft …, or all of a kind at once (e.g. all coils)"))
        self.components.changed.connect(self.changed.emit)
        self.view3d.add_components(self.components)
        v.addWidget(self.view3d, 1)
        # at first: the whole machine with a quarter cut out (θ 270° … 360°, towards the camera); one sector: uncut
        self.view3d.sector_cut = 1.0
        self.set_full(True)
        self.view3d.cut_check.setChecked(True)

    def full(self) -> bool:
        return self.sector_group.checkedId() == 1

    def set_full(self, on: bool) -> None:
        with QSignalBlocker(self.sector_group):
            self.sector_group.button(1 if on else 0).setChecked(True)

    def hidden(self) -> set[str]:
        """Keys of the hidden components (:func:`torqueforge3d.surface.component_of`)."""
        return set(self.components.hidden)

    def set_components(self, comps) -> None:
        """The components ``(key, label, kind)`` of the current model."""
        from .afm.components import Component

        self.components.set_components([Component(*c) for c in comps])


class Field3dPage(QWidget):
    """The field views of the results on the 3D model (Results › Fields › 3D): the *Components* menu and the 3D
    viewer :attr:`view3d` – the field, the extent (Section / Full Machine) and the outlines are chosen above it, as for
    the field on the cross-section."""

    changed = Signal()  # hidden components

    def __init__(self, parent: QWidget | None = None):
        from .afm.component_menu import ComponentButton
        from .surface import RADIAL_KINDS

        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.view3d = View3D(frame=False)
        self.view3d.field_check.setVisible(False)  # (always the field of the view chosen above)
        self.components = ComponentButton(kinds=RADIAL_KINDS, tooltip=(
            "Show or hide components of the machine: stator core, the coils of every phase, rotor core, magnets, "
            "shaft …, or all of a kind at once (e.g. all coils)"))
        self.components.changed.connect(self.changed.emit)
        self.view3d.add_components(self.components)
        # the "View" button stands in the row of the choices above (ResultsPanel.set_field3d); the extent and the edges
        # of the field views are at the top of its menu
        self.view_button = self.view3d.card.button
        self.view3d.card.layout().setContentsMargins(14, 6, 14, 4)
        self.full_check, self.edge_check = QCheckBox("Whole machine"), QCheckBox("Model edges")
        for c in (self.full_check, self.edge_check):
            self.view3d.menu_top.addWidget(c)
        v.addWidget(self.view3d, 1)

    def follow(self, panel) -> None:
        """The extent and the outlines of the field views of ``panel`` in the menu."""
        full, edges = panel.extent_buttons[1], panel.outline_check
        self.full_check.setToolTip(full.toolTip())
        self.edge_check.setToolTip(edges.toolTip())
        self.edge_check.setChecked(edges.isChecked())
        full.toggled.connect(self.full_check.setChecked)
        edges.toggled.connect(self.edge_check.setChecked)
        self.full_check.toggled.connect(panel.set_field_full)
        self.edge_check.toggled.connect(edges.setChecked)

    def hidden(self) -> set[str]:
        return set(self.components.hidden)

    def set_components(self, comps) -> None:
        from .afm.components import Component

        self.components.set_components([Component(*c) for c in comps])


class Flux3dExtension(WindowExtension):
    """The axial- and transverse-flux machines and the 3D views in the TorqueForge main window ``self.win``."""

    machine_classes = ("radial", "axial", "transverse")

    _camera_key = None
    _model3d = None  # ((ls, lr, offset), 3D model) of the current inputs (None: build it again)
    _machine_class = "radial"  # "radial" | "axial" | "transverse"
    _afm = None  # AfmWorkspace (built with the left panel)
    _tfm = None  # TfmWorkspace (built with the left panel)
    _afm_ready = False  # the window is complete

    def started(self) -> None:
        self.win.setWindowTitle("TorqueForge 3D – Machine Geometry Drawer")
        self._afm_ready = True
        # the messages of the AFM / TFM results: into the log under the analyses while that class is shown
        self.afm.results_view.status_changed.connect(lambda text, kind: self.axial and self.win.run_log.add(text, kind))
        self.tfm.results_view.status_changed.connect(
            lambda text, kind: self.transverse and self.win.run_log.add(text, kind))
        self.set_machine_class("radial")

    def closeEvent(self, base, event) -> None:
        if self._afm is not None:
            self._afm.close()
        if self._tfm is not None:
            self._tfm.close()
        base(event)

    # ---------------------------------------------------------------- a running AFM / TFM analysis (as FEMM)
    def _running_3d(self) -> str:
        """The machine class of a running axial- or transverse-flux analysis ("" none)."""
        for name, ws in (("axial-flux", self._afm), ("transverse-flux", self._tfm)):
            if ws is not None and ws.running:
                return name
        return ""

    def _blocked_by_run(self, action: str) -> bool:
        """An AFM / TFM analysis is running: ``action`` is refused with a message (as while FEMM runs)."""
        name = self._running_3d()
        if name:
            QMessageBox.information(self.win, "Analysis Running", f"An {name} analysis is running. Stop it (Results › "
                                    f"Stop) or wait for it before {action}.")
        return bool(name)

    def new_project(self, base) -> None:
        if not self._blocked_by_run("starting a new model"):
            base()

    def open_project(self, base, path: str | None = None) -> None:
        if not self._blocked_by_run("opening a project"):
            base(path)

    def _write_project(self, base, path: str) -> bool:
        if self._blocked_by_run("saving"):
            return False
        return base(path)

    def _confirm_close(self, base) -> bool:
        name = self._running_3d()
        if name and self.win.confirm_unsaved:
            return QMessageBox.question(
                self.win, "Close TorqueForge", f"An {name} analysis is running. Close anyway?\n\nThe analysis is stopped: "
                "its results and the changes that are not saved are lost.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
        return base()

    # ---------------------------------------------------------------- layout (extends the original)
    @property
    def afm(self) -> AfmWorkspace:
        """The axial-flux workflow (its forms, views and runs)."""
        if self._afm is None:
            self._afm = AfmWorkspace(self.win)
            self._afm.model_changed.connect(self._afm_update_tabs)
            self._afm.running_changed.connect(lambda _on: self._afm_update_tabs())
            self._afm.running_changed.connect(lambda _on: self.win._changed())  # (new results: unsaved)
            self._afm.results_view.run_requested.connect(lambda: self.win.run_big_btn.click())
            self._afm.running_changed.connect(self._on_3d_running)  # (the status of the Analyses cards)
        return self._afm

    @property
    def tfm(self) -> TfmWorkspace:
        """The transverse-flux workflow (its forms, views and runs – the interface of the AFM workspace)."""
        if self._tfm is None:
            self._tfm = TfmWorkspace(self.win)
            self._tfm.model_changed.connect(self._afm_update_tabs)
            self._tfm.running_changed.connect(lambda _on: self._afm_update_tabs())
            self._tfm.running_changed.connect(lambda _on: self.win._changed())  # (new results: unsaved)
            self._tfm.results_view.run_requested.connect(lambda: self.win.run_big_btn.click())
            self._tfm.running_changed.connect(self._on_3d_running)  # (the status of the Analyses cards)
        return self._tfm

    @property
    def axial(self) -> bool:
        return self._machine_class == "axial"

    @property
    def transverse(self) -> bool:
        return self._machine_class == "transverse"

    @property
    def flux3d(self) -> bool:
        """A machine class of the 3D models (axial or transverse flux): its workspace drives the shared tabs."""
        return self._machine_class in ("axial", "transverse")

    @property
    def ws(self):
        """The workspace of the machine class (AFM / TFM), None for radial flux."""
        if self.axial:
            return self.afm
        if self.transverse:
            return self.tfm
        return None

    def _build_right(self, base) -> QWidget:
        tabs = base()
        self._radial_cross_section = tabs.widget(0)  # the TorqueForge cross-section (2D)
        tabs.insertTab(1, self._build_view3d_tab(), "3D Model")
        tabs.currentChanged.connect(lambda _i: self._view3d_on and self._schedule_3d(rebuild=False))
        self.field3d_page = Field3dPage()  # the field views of the results on the 3D model
        self.field3d_page.changed.connect(lambda: self._redraw_field3d(rebuild=True, components_only=True))
        self.win.results_panel.set_field3d(self.field3d_page, self._draw_field3d)
        self.field3d_page.follow(self.win.results_panel)
        afm, tfm = self.afm, self.tfm
        self._afm_views = [afm.section_view, afm.view3d, afm.winding_panel, afm.results_view]
        self._tfm_views = [w for w, _name in tfm.views]
        named = list(zip(self._afm_views, AFM_VIEW_NAMES, strict=True)) + list(tfm.views)
        front = 0
        for w, name in named:  # the drawings in front, the results at the end (after B–H Curves, as radial flux)
            i = tabs.indexOf(self.win.results_panel) if name == "Results" else front
            front += name != "Results"
            tabs.insertTab(i, w, name)
            tabs.setTabVisible(i, False)
        tabs.setCurrentWidget(self._radial_cross_section)
        tabs.currentChanged.connect(lambda _i: self.ws is not None and self.ws.redraw())
        for view in (afm.section_view, tfm.section_view):
            view.canvas.mpl_connect("motion_notify_event", self._on_afm_canvas_motion)
        return tabs

    def _build_topology_tab(self, base) -> QWidget:
        w = base()
        lay = w.layout()
        self._radial_topology = [lay.itemAt(i).widget() for i in range(lay.count())
                                 if lay.itemAt(i).widget() is not None
                                 and lay.itemAt(i).widget().objectName() != "hint"]  # topology selector (hint: tooltip)
        self.class_switch = MachineClassSwitch()
        self.class_switch.changed.connect(self._on_class_switch)
        lay.insertWidget(0, self.class_switch)
        for ws in (self.afm, self.tfm):
            lay.insertWidget(lay.count() - 1, ws.topology_page)  # above the closing stretch
            ws.topology_page.setVisible(False)
            ws.topology_page.changed.connect(self._show_ws_3d)  # (emitted by the user's choice only)
        return w

    def _build_geometry_tab(self, base) -> QWidget:
        w = base()
        afm = self.afm
        self._length_box = self.win.length_form.parentWidget()
        # overhang: the axial position of the rotor in the 3D model (radial flux) below the active length – not used
        # self.view3d_form = ParamForm(VIEW_PARAMS)
        # self.view3d_form.changed.connect(lambda _key: self._schedule_3d())
        # self._length_box.layout().addWidget(self.view3d_form)
        # self.view3d_lengths = QLabel()
        # self.view3d_lengths.setObjectName("hint")
        # self.view3d_lengths.setWordWrap(True)
        # self._length_box.layout().addWidget(self.view3d_lengths)
        self._ws_pages = {}  # machine class -> (stator page, rotor page) in the stacks
        for cls, ws in (("axial", afm), ("transverse", self.tfm)):
            pages = []
            for stack, form in ((self.win.stator_stack, ws.stator_form), (self.win.rotor_stack, ws.rotor_form)):
                page = look.FitArea(form)
                stack.addWidget(page)
                pages.append(page)
                self.win._watch_dimensions(form)
            self._ws_pages[cls] = tuple(pages)
        self._afm_matrix_tab = self.win.geo_tabs.addTab(afm.winding_panel.matrix_page, "Pole/Slot Matrix")
        self.win.geo_tabs.setTabIcon(self._afm_matrix_tab, QIcon(look.picto("tab_matrix", 22)))
        self.win.geo_tabs.setTabVisible(self._afm_matrix_tab, False)
        self.win.geo_tabs.currentChanged.connect(lambda _i: afm.winding_panel.matrix_shown(
            self.win.geo_tabs.currentWidget() is afm.winding_panel.matrix_page))
        return w

    def _build_materials_tab(self, base) -> QWidget:
        w = base()
        from PySide6.QtWidgets import QComboBox

        for form in self.win.material_forms.values():  # the B–H curves only the 3D models know, at the end of the lists
            for key in ("stator_bh", "rotor_bh"):
                combo = form._widgets.get(key)
                if isinstance(combo, QComboBox):
                    for name in EXTRA_BH:
                        if combo.findData(name) < 0:
                            combo.addItem(name + EXTRA_BH_SUFFIX, name)
        return w

    def _build_windings_tab(self, base) -> QWidget:
        w = base()
        self.win.winding_form.add_extra_row(
            "afm_coil_span", "Coil span y", self.afm.winding_panel.span_combo,
            help_text="Axial-flux machines: tooth-coil winding, one coil around every tooth (y = 1, double layer: two "
                      "coil sides per slot). The slot/pole combination is chosen in Geometry › Pole Slot Combination "
                      "Matrix (concentrated windings only).")
        _row_visible(self.win.winding_form, self.afm.winding_panel.span_combo, False)
        # hovering a winding input highlights the coils of the axial-flux machine
        self.win.winding_form.hovered.connect(lambda key: self.flux3d and self.win._set_dimension(hover=key))
        self.win.winding_form.focused.connect(lambda key: self.flux3d and self.win._set_dimension(focus=key))
        return w

    def _build_analyses_tab(self, base) -> QWidget:
        w = base()
        lay = w.layout()
        self._positions_180 = {}  # TorqueForge key -> (its card form, the spin box per 180° el.)
        for _card, _run, sub, _box in self.win._analysis_cards:
            for key, label, tip in POSITIONS_180:
                if sub is not None and key in sub._rows:
                    from torqueforge.gui.widgets import IntSpin

                    spin = IntSpin()
                    spin.setRange(6, 720)
                    spin.setSingleStep(3)
                    spin.setKeyboardTracking(False)
                    spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                    spin.valueChanged.connect(lambda v, k=key: self._on_positions_180(k, v))
                    index = sub._layout.getWidgetPosition(sub._rows[key])[0]
                    sub.add_extra_row(f"{key}_180", label, spin, help_text=tip, index=index)
                    _row_visible(sub, spin, False)
                    self._positions_180[key] = (sub, spin)
        first = getattr(self.win, "_analysis_cards_first", 0)  # (under the head of the Analyses tab)
        for ws in (self.afm, self.tfm):
            lay.insertWidget(first, ws.static_card)  # the single position: the workspace's own card (TorqueForge has none)
            lay.insertWidget(first, ws.model_card)  # at the top
            ws.model_card.setVisible(False)
            ws.static_card.setVisible(False)
            self.win.card_accordion.add(ws.static_card)  # (one card open at a time, as the others)
            ws.static_card.run_requested.connect(lambda _key: self.win._start_single(
                {rk: False for _c, rk, _s, _b in self.win._analysis_cards if rk is not None}, static=True))
            ws.static_card.results_requested.connect(self.win.show_results_of)
        self.afm.solver_form.changed.connect(lambda _key: self.axial and self.win.on_analysis_changed())
        self.afm.static_form.changed.connect(lambda _key: self.axial and self.win.on_analysis_changed())
        self.tfm.solver_form.changed.connect(lambda _key: self.transverse and self.win.on_analysis_changed())
        self.tfm.static_form.changed.connect(lambda _key: self.transverse and self.win.on_analysis_changed())
        return w

    def _show_ws_3d(self, *_) -> None:
        """A topology picked on the AFM / TFM topology page (not a project loaded): the 3D model in front."""
        if self.flux3d and hasattr(self.win, "main_tabs"):
            self.win.main_tabs.setCurrentWidget(self.ws.view3d)

    def _build_view3d_tab(self) -> QWidget:
        """The view "3D Model" of the radial-flux machines (no 3D simulation here: its field colouring is the
        temperature of the thermal model, :mod:`torqueforge3d.thermal3d`)."""
        self.view3d_page = Radial3dPage()
        self.view3d = self.view3d_page.view3d
        self.view3d_page.changed.connect(lambda: self._schedule_3d(rebuild=False))
        self._timer3d = QTimer(self.win, singleShot=True, interval=150)  # coalesce rapid edits
        self._timer3d.timeout.connect(self.update_3d)
        return self.view3d_page

    @property
    def _view3d_on(self) -> bool:
        """The radial 3D model is in front (it is only built while it is shown)."""
        return hasattr(self.win, "main_tabs") and hasattr(self, "view3d_page") \
            and self.win.main_tabs.currentWidget() is self.view3d_page

    # ---------------------------------------------------------------- radial / axial flux
    def set_machine_class(self, key: str) -> None:
        """Radial flux (the TorqueForge workflow), axial flux or transverse flux: the same steps, the pages of the
        AFM / TFM workspace in Topology, Geometry and Analyses, their views on the right
        (:mod:`torqueforge3d.afm.gui_afm`, :mod:`torqueforge3d.tfm.gui_tfm`)."""
        key = key if key in ("radial", "axial", "transverse") else "radial"
        self.class_switch.set_value(key)
        self._machine_class = key
        self._apply_machine_class()
        self.afm.activate(self.axial)
        self.tfm.activate(self.transverse)
        self.win.update_femm_info()
        self.win.on_analysis_changed()
        self.win._update_loss_info()
        self.win._on_left_tab_changed(self.win.tabs.currentIndex())

    def _on_class_switch(self, key: str) -> None:
        """The machine class chosen in the Topology step. The first switch to transverse flux in an untouched session
        (new window or New, nothing changed or opened) also sets the TFM operating point and winding: the radial-flux
        defaults (3000 rpm, 10 turns) do not suit a slow direct drive."""
        pristine = not self.win.is_modified() and not self.win._project_path and not getattr(self.win, "_script_name", "")
        self.set_machine_class(key)
        if key == "transverse" and pristine and not self.__dict__.get("_tfm_defaults_done"):
            self._tfm_defaults_done = True
            self.tfm.apply_operating_defaults()
            self.tfm.refresh()
            self.win.on_analysis_changed()
        self._show_ws_3d()  # an axial- / transverse-flux machine: its 3D model in front

    @property
    def machine_class(self) -> str:
        return self._machine_class

    def _apply_machine_class(self) -> None:
        """Show the pages of the machine class in the shared steps and views."""
        axial, trans, flux3d = self.axial, self.transverse, self.flux3d
        afm, tfm = self.afm, self.tfm
        ws = self.ws
        # Topology
        for w in self._radial_topology:
            w.setVisible(not flux3d)
        afm.topology_page.setVisible(axial)
        tfm.topology_page.setVisible(trans)
        # Geometry: the AFM / TFM stator and rotor forms; the matrix of the tooth-coil windings (AFM)
        self._length_box.setVisible(not flux3d)
        self.win.scale_row.setVisible(not flux3d)
        if flux3d:
            stator_page, rotor_page = self._ws_pages[self._machine_class]
            self.win.stator_stack.setCurrentWidget(stator_page)
            self.win.rotor_stack.setCurrentWidget(rotor_page)
        else:
            self.win._show_forms_of_type()
        self.win.geo_tabs.setTabText(1, "Rotor" if flux3d else MACHINE_TYPES[self.win.type_id].rotor_tab)
        radial_matrix = self.win.geo_tabs.indexOf(self.win.winding_panel.matrix_page)
        if self.win.geo_tabs.currentIndex() in (radial_matrix, self._afm_matrix_tab):
            self.win.geo_tabs.setCurrentIndex(self._afm_matrix_tab if axial else radial_matrix if not trans else 0)
        self.win.geo_tabs.setTabVisible(radial_matrix, not flux3d)
        self.win.geo_tabs.setTabVisible(self._afm_matrix_tab, axial)
        frame_tab = self.win.geo_tabs.indexOf(self.win.frame_page)  # the thermal model: radial flux only
        if flux3d and self.win.geo_tabs.currentIndex() == frame_tab:
            self.win.geo_tabs.setCurrentIndex(0)
        self.win.geo_tabs.setTabVisible(frame_tab, not flux3d)
        # Windings: the coil span of the tooth coils (AFM); the hoop coil of the TFM has none
        _row_visible(self.win.winding_form, self.win.winding_panel.span_combo, not flux3d)
        _row_visible(self.win.winding_form, afm.winding_panel.span_combo, axial)
        # Analyses: the model card and the analyses the AFM / TFM models offer
        afm.model_card.setVisible(axial)
        afm.static_card.setVisible(axial)
        self.win.analysis_info.setVisible(False)  # (the plan: per card and in the head of the tab, as radial flux)
        tfm.model_card.setVisible(trans)
        tfm.static_card.setVisible(trans)
        run_keys = (AFM_RUN_KEYS if axial else tfm.RUN_KEYS) + FLUX3D_EXTRA_RUN_KEYS
        for card, run_key, _sub, _box in self.win._analysis_cards:
            if run_key is not None:
                card.setVisible(not flux3d or run_key in run_keys)
        self.win.rotation_loss_note.setVisible(not flux3d)
        self.win.lp_box.setVisible(not flux3d)  # the load profile: from the efficiency map of the radial-flux machines
        self.win._sync_effmap_forced()  # (the drive-cycle losses tick the efficiency map of the radial-flux machines)
        self.win._schedule_lp_view()  # the Load Profile view: radial flux only
        _row_visible(self.win.femm_form, "extent", not flux3d)
        # views
        tabs = self.win.main_tabs
        current = tabs.currentWidget()
        for w in self._afm_views:
            tabs.setTabVisible(tabs.indexOf(w), axial)
        for w in self._tfm_views:
            tabs.setTabVisible(tabs.indexOf(w), trans)
        radial_views = (self._radial_cross_section, self.view3d_page, self.win.winding_panel, self.win.results_panel)
        for w in radial_views:
            tabs.setTabVisible(tabs.indexOf(w), not flux3d)
        # the hidden views of the other classes stay in the stack: their minimum size would still set the window's
        # (e.g. the TFM results with the AFM ones, too wide for 1366×768 at 125 %) – ignored while hidden
        policies = self.__dict__.setdefault("_view_policies", {})
        for w in (*self._afm_views, *self._tfm_views, *radial_views):
            policies.setdefault(id(w), w.sizePolicy())
            shown = tabs.isTabVisible(tabs.indexOf(w))
            w.setSizePolicy(policies[id(w)] if shown else QSizePolicy(QSizePolicy.Policy.Ignored,
                                                                      QSizePolicy.Policy.Ignored))
        if not tabs.isTabVisible(tabs.indexOf(current)):
            tabs.setCurrentWidget(ws.section_view if ws is not None else self._radial_cross_section)
        self.win.run_big_btn.setEnabled(True)
        self.win._update_material_visibility()
        self.win._update_cal_visibility()

    def _show_view_of_step(self, _base, view: str | None) -> None:
        """The view that belongs to the input step – the visible one of that name (radial or axial flux); the 3D
        model of an axial-flux machine stays in front for the geometric steps."""
        if not hasattr(self, "_afm_views"):
            return
        tabs = self.win.main_tabs
        view3d = self.ws.view3d if self.flux3d else self.view3d_page
        if view is None or (view == "Cross-Section" and tabs.currentWidget() is view3d):
            return
        if self.win._keeps_results_in_front(view):
            return
        for i in range(tabs.count()):
            if tabs.tabText(i) == view and tabs.isTabVisible(i):
                self.win._update_bh_curves(view)
                tabs.setCurrentIndex(i)
                return

    def afm_inputs_changed(self) -> None:
        """The AFM / TFM workspace changed inputs the TorqueForge tabs depend on (slots, poles, programmatic
        changes)."""
        if self.flux3d:
            self.win.update_femm_info()

    def couple_currents(self, ws) -> None:
        """Before the workspace ``ws`` rebuilds its model: an edit of its geometry may have changed the conductor
        cross-section, and with it the current that follows from the current density (or the density shown)."""
        if self.ws is ws:
            self.win._apply_current_drives()

    # ---------------------------------------------------------------- the TorqueForge tabs in the axial-flux class
    def update_femm_info(self, base, *_) -> None:
        if not self.flux3d:
            base()
            angle = float(self.win.femm_form.values().get("rotor_angle", 0.0))
            if angle != getattr(self, "_rotor_angle_3d", angle):  # the 3D model shows the rotor position too
                self._schedule_3d()
            self._rotor_angle_3d = angle
            return
        exc = self.win.excitation_values() | {"type_id": AFM_VIS_TYPE, "flux3d": True}  # (no current waveform: sinusoids)
        self.win.waveform_box.setVisible(False)
        self.win.winding_form.update_visibility(exc)
        self.win.excitation_form.update_visibility(exc)
        self.win.field_form.update_visibility(exc)
        self.win.limits_form.update_visibility(exc)
        self.win.field_box.setVisible(False)
        self.win.magnet_box.setVisible(True)
        self.win.femm_form.update_visibility(self.win.femm_values() | {"type_id": AFM_VIS_TYPE})
        options = (1,)  # the TFM: one hoop coil per phase
        if self.axial:
            w = self.afm.winding_panel.layout
            options = parallel_path_options(w) if w is not None else (1,)
        self.win.winding_form.set_int_options("parallel_paths", options)
        self.win._apply_current_drives()
        self.win._update_material_visibility()
        self.ws.schedule_refresh()
        self._afm_update_tabs()

    def _afm_update_tabs(self) -> None:
        """Winding, current, FEMM and analysis texts, resistance, done marks and the run button of the AFM / TFM."""
        if not self.flux3d or not self._afm_ready:
            return
        afm = self.ws
        t = afm.tables()
        self.win.winding_info.setText(t["winding"])
        self.win.excitation_info.setText(t["currents"])
        self.win.excitation_summary.setText(t["summary"])
        self.win.excitation_summary.setVisible(False)  # (the values: "Details")
        self.win._update_limits_info()
        self.win.femm_info.setText(t["femm"])
        self.win.analysis_info.setText(t["analyses"])
        self.win.loss_info.setText(t["resistance"])
        self.win._update_done_marks()
        self.win.run_big_btn.setEnabled(afm.model is not None and not afm.running)

    def _refresh_limits_details(self, base) -> None:
        """AFM / TFM: the "Details" table of the drive limits – currents and current density at Î_max (one conductor
        of the tooth coils / hoop coils), the voltage and speed limits."""
        if not self.flux3d:
            base()
            return
        if not hasattr(self.win, "limits_details"):
            return
        exc = self.win.excitation_values()
        conn = exc.get("connection", "star")
        k_line = 3 ** 0.5 if conn == "delta" else 1.0
        i_max = float(exc.get("current_max", exc.get("current_peak", 0.0)))
        a = max(int(exc.get("parallel_paths", 1)), 1)
        a_cu = self.win._conductor_areas()["stator"]
        j_cu = i_max / a / a_cu if a_cu > 0 else math.nan
        j = (lambda v: f"{v:.2f}") if a_cu > 0 else (lambda v: "–")
        rows = [("Stator at the Current Limit Î<sub>max</sub>", [
            ("Phase (Winding) Current Î<sub>max</sub> (Peak) / per Branch", f"{i_max:g} / {i_max / a:.4g}", "A"),
            ("Phase (Winding) Current (rms)", f"{i_max / 2 ** 0.5:.4g}", "A"),
            ("Line Current (Peak / rms)" + (" = √3 · phase current" if conn == "delta" else " = phase current"),
             f"{k_line * i_max:.4g} / {k_line * i_max / 2 ** 0.5:.4g}", "A"),
            ("Current density in the conductor Ĵ<sub>Cu,max</sub> (peak / rms)", f"{j(j_cu)} / {j(j_cu / 2 ** 0.5)}",
             "A/mm²"),
        ]), ("Voltage and Speed Limits", self.win._voltage_limit_rows(conn, i_max))]
        self.win.limits_details.setText(info_table(rows))

    def _conductor_areas(self, base) -> dict:
        if self.transverse:
            from .tfm.params import coil_box

            try:  # (from the inputs as they are, not from the model, which follows an edit a moment later)
                p = self.tfm.params()
                h, w = coil_box(p)
                area = float(p["fill_factor"]) * h * w / max(int(p["turns"]), 1) if min(h, w) > 0 else 0.0
            except (KeyError, ValueError, ZeroDivisionError):
                area = 0.0
            return {"stator": area, "field": 0.0}
        if not self.axial:
            return base()
        from .afm.params import coil_width

        try:
            p = self.afm.params()
            area = float(p["fill_factor"]) * coil_width(p) * float(p["h_s"]) / max(int(p["turns"]), 1)
        except (KeyError, ValueError, ZeroDivisionError):
            area = 0.0
        return {"stator": max(area, 0.0), "field": 0.0}

    def _on_positions_180(self, key: str, value: int) -> None:
        """Positions per 180° el. (TFM): stored as the TorqueForge value per 60° el. (a third, rounded)."""
        steps = max(2, round(int(value) / 3))
        self.win.analysis_form.set_values({key: steps})
        spin = self._positions_180[key][1]
        if spin.value() != 3 * steps:
            with QSignalBlocker(spin):
                spin.setValue(3 * steps)
        self.win.on_analysis_changed(key)

    def _sync_positions_180(self, vals: dict) -> None:
        """The rows per 180° el. instead of the TorqueForge rows per 60° el. – in the transverse-flux class only."""
        for key, (sub, spin) in self._positions_180.items():
            visible = sub._params[key].visible
            own = vals | {"run_rotation": True, "run_open_circuit": True}  # (in the open card, ticked or not)
            shown = self.transverse and (visible is None or bool(visible(own)))
            if self.transverse:
                _row_visible(sub, key, False)
            _row_visible(sub, spin, shown)
            with QSignalBlocker(spin):
                spin.setValue(3 * int(vals.get(key, 4)))

    def on_analysis_changed(self, base, key: str = "") -> None:
        if not self.flux3d:
            base(key)
            if hasattr(self, "_positions_180"):
                self._sync_positions_180(self.win.analysis_form.values())
            return
        run_keys = (AFM_RUN_KEYS if self.axial else self.tfm.RUN_KEYS) + FLUX3D_EXTRA_RUN_KEYS
        vals = self.win.analysis_form.values() | {"type_id": AFM_VIS_TYPE}
        self.win.analysis_form.update_visibility(vals)
        self._sync_positions_180(vals)
        for _card, run_key, sub, box in self.win._analysis_cards:
            if sub is None:
                continue
            for k in ("rotation_span", "oc_span", *FLUX3D_HIDDEN_ANALYSIS_ROWS):  # half-period rotations; rows
                if k in sub._rows:  # that do not apply to the 3D classes
                    _row_visible(sub, k, False)
            if run_key in run_keys:
                own = vals | {run_key: True}  # (its settings also while it is unticked)
                sub.update_visibility(own)
                for k in ("rotation_span", "oc_span", *FLUX3D_HIDDEN_ANALYSIS_ROWS):
                    if k in sub._rows:
                        _row_visible(sub, k, False)
                box.setVisible(self.win.analysis_form.any_visible(sub, own))
            _card.sync_body()
        self._sync_positions_180(vals)  # (after the rows of the open cards: the TFM rows per 180° el.)
        self._update_3d_card_summaries()
        if self.axial:
            self.afm.solver_form.update_visibility(self.afm.solver_form.values())
        else:
            self.tfm._update_visibility()
        self.ws.schedule_refresh()  # (its refresh also updates the live evaluations of the Results view)
        self._afm_update_tabs()

    def _update_3d_card_summaries(self) -> None:
        """AFM / TFM: the summary line of every card in the words of the radial-flux cards ("… = N solutions") and
        the head line (the solutions of the ticked analyses not done yet)."""
        ws = self.ws
        try:
            p = ws.params()
            lines = ws.study_card_lines(p) | ws.extra_card_lines(p)
        except Exception:  # noqa: BLE001 – inputs being filled in
            lines = {}
        vals = self.win.analysis_form.values() | ws.static_form.values()
        cards = [c for c in self.win.card_accordion.cards if not c.isHidden()]
        run_of = {c.key: rk for c, rk, _s, _b in self.win._analysis_cards} | {"static": "run_static"}
        self.win._card_summary = {c.key: (lines.get(c.key, ("", 0))[0], "") for c in cards}
        if not self.win._card_run:
            for c in cards:
                c.set_summary(*self.win._card_summary[c.key])
        todo = [c.key for c in cards if vals.get(run_of.get(c.key)) and not self.win._card_done.get(c.key)]
        n = sum(lines.get(k, ("", 0))[1] for k in todo)
        if n:
            text = f"{n} solutions for the ticked"
        elif any(vals.get(run_of.get(c.key)) for c in cards):
            text = "Everything ticked is complete"
        else:
            text = "Tick analyses to run several at once, or run one with its own Run"
        self.win._head_todo = (text, "")
        self.win._show_analyses_head()

    def _update_done_marks(self, base) -> None:
        if not self.flux3d:
            base()
            return
        if not hasattr(self.win, "analysis_form"):
            return
        done = self.ws.done_studies()
        tip = ("Results for the current inputs exist – not solved again. Change an input (or a setting of this "
               "analysis) to re-run it.")
        ws = self.ws
        for study, run, _style, _n in (AFM_STUDIES if self.axial else self.tfm.STUDIES):
            if run in ws.static_form._params:  # the single position: its card (the others: by the done hooks)
                ws.static_form.set_done(run, done[study], tip if done[study] else "")
                self.win._set_card_done(ws.static_card, done[study], tip if done[study] else "")
            else:
                self.win.analysis_form.set_done(run, done[study], tip if done[study] else "")
        for run, ok in ws.done_extras().items():  # flux maps, torque–speed, demagnetisation, mechanics
            self.win.analysis_form.set_done(run, ok, tip if ok else "")

    def _update_material_visibility(self, base) -> None:
        forms = getattr(self.win, "material_forms", {})
        for form in forms.values():  # rows that only the axial-flux class hides
            for key in AFM_HIDDEN_ROWS:
                if key in form._rows and form._params[key].visible is None:
                    _row_visible(form, key, True)
        if not self.flux3d:
            base()
            return
        vals = self.win.material_values() | {"type_id": AFM_VIS_TYPE}
        groups = AFM_MATERIAL_GROUPS if self.axial else self.tfm.MATERIAL_GROUPS
        for gid, box in self.win.material_boxes.items():
            box.setVisible(gid in groups)
            if gid in forms:
                forms[gid].update_visibility(vals)
                for key in AFM_HIDDEN_ROWS:
                    if key in forms[gid]._rows:
                        _row_visible(forms[gid], key, False)
        self.win._update_loss_tab()  # (the 3D models: copper losses only)

    def _update_cal_visibility(self, base) -> None:
        if not self.flux3d:
            base()
            return
        self.win.cal_form.update_visibility(self.win.cal_form.values() | {"type_id": AFM_VIS_TYPE})
        for (box, _shown), form in zip(self.win._cal_boxes, self.win._cal_forms, strict=True):
            moved = all(k in form._hidden for k in form._params)  # (shown in the Loss Models tab)
            box.setVisible(box.title() in AFM_CAL_BOXES and not moved)

    def _update_loss_info(self, base) -> None:
        if not self.flux3d:
            base()
            return
        if not hasattr(self.win, "temp_form"):
            return
        vals = self.win.loss_values() | {"type_id": AFM_VIS_TYPE}
        self.win.loss_form.update_visibility(vals)
        _row_visible(self.win.loss_form, "cu_end_factor", False)  # the tooth coils have their own end turns
        self.win.temp_form.update_visibility(vals)
        if self._afm_ready:
            self.win.loss_info.setText(self.ws.tables()["resistance"])
        self.win._update_temp_info()
        if hasattr(self.win, "cal_form"):
            self.win._update_cal_visibility()
            self.win._update_cal_info()

    def on_loss_settings_changed(self, base, *_) -> None:
        base()
        if self.flux3d and self.ws.results:
            self.ws._show_results()  # the copper losses of the results

    def _update_temp_info(self, base) -> None:
        if not self.flux3d:
            base()
            return
        if not hasattr(self.win, "temp_info"):
            return
        from torqueforge.femm.materials import magnet_properties

        vals = self.win.material_values()
        m = magnet_properties(vals)
        self.win.temp_info.setVisible(True)
        cal = " incl. calibration" if abs(float(vals.get("cal_br", 1.0)) - 1.0) > 1e-12 else ""
        self.win.temp_info.setText(f"<b>B<sub>r</sub> = {m['br']:.3f} T</b> ({m['br_20']:.3f} T at 20 °C × "
                               f"{m['factor']:.4f}{cal}) · H<sub>c</sub> = {m['hc'] / 1e3:.0f} kA/m")

    def _show_dimension(self, base, draw: bool = True) -> None:
        if self.flux3d:
            self.ws.show_dimension(self.win._dim_hover or self.win._dim_focus, draw)
            return
        base(draw)

    def _on_afm_canvas_motion(self, _event) -> None:
        """The mouse is on the AFM drawing: no input is hovered any more."""
        if self.win._dim_hover or self.win._dim_focus:
            self.win._set_dimension(hover="")

    def run_femm(self, base) -> None:
        if self.flux3d:
            self.ws.run()
            return
        base()

    def _run_going(self, base) -> bool:
        if self.flux3d:
            return bool(self.ws.running)
        return base()

    def _start_single(self, base, ticks: dict, static: bool = False) -> None:
        """AFM / TFM: their runs read the ticks while they go on (a study after the other) – the boxes are set to the
        one analysis for the run and set back when it has ended (``static``: the single position is that one; its
        Run ticks it, as the Run of every card does)."""
        if not self.flux3d:
            base(ticks)
            return
        ws = self.ws
        if static:
            ws.static_form.set_values({"run_static": True})
        static = {k: static for k, p in ws.static_form._params.items() if p.kind == "bool" and k.startswith("run_")}
        self._ticks_back = ({k: v for k, v in self.win.analysis_form.values().items() if k in ticks},
                            {k: v for k, v in ws.static_form.values().items() if k in static})
        self.win.analysis_form.set_values(ticks)
        ws.static_form.set_values(static)
        self.win.on_analysis_changed()
        ws.run()
        if not ws.running:  # (not started: invalid inputs – said in its status)
            self._ticks_back_now()

    def _ticks_back_now(self) -> None:
        back = getattr(self, "_ticks_back", None)
        self._ticks_back = None
        if back is None:
            return
        self.win.analysis_form.set_values(back[0])
        self.ws.static_form.set_values(back[1])
        self.win.on_analysis_changed()

    def _on_3d_running(self, on: bool) -> None:
        """An AFM / TFM run starts or ends: the cards of the ticked analyses show it (the 3D solvers report no shares
        per analysis: a turning ring)."""
        if not self.flux3d:
            return
        static = self.ws.static_card
        if on:
            vals = self.win.analysis_form.values()
            parts = [p for card, run, _s, _b in self.win._analysis_cards if run and vals.get(run) and not card.isHidden()
                     for p in self.win._card_parts(card.key)]
            self.win._begin_card_run(parts, known=False)
            if self.ws.static_form.values().get("run_static") and not self.win._card_done.get("static"):
                static.set_state(RUNNING)
                static.set_summary("Solving …")
        else:
            self.win._run_failed = self.ws.run_failed
            self.win._end_card_run()
            self._ticks_back_now()
            done = self.win._card_done.get("static")
            failed = self.ws.run_failed and static.state == RUNNING
            static.set_state(DONE if done else FAILED if failed else IDLE)
            self._update_3d_card_summaries()

    def show_results_of(self, base, key: str) -> None:
        if self.flux3d:
            self.win.main_tabs.setCurrentWidget(self.ws.results_view)
            return
        base(key)

    def on_reset(self, base) -> None:
        if self.flux3d:
            self.ws.reset()
            return
        base()

    def export_figure(self, base) -> None:
        if not self.flux3d:
            base()
            return
        from PySide6.QtWidgets import QFileDialog

        prefix = "afm" if self.axial else "tfm"
        path, _ = QFileDialog.getSaveFileName(self.win, "Export Figure", f"{prefix}_{self.ws.topology_page.topology}.png",
                                              "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if path:
            self.ws.section_view.figure.savefig(path, dpi=200)

    def export_formats(self, base) -> list:
        """Radial flux: JSON, DXF and STEP; axial flux: JSON and STEP; transverse flux: JSON (no STEP yet)."""
        step = ("STEP – 3D CAD model (whole machine or sector, with or without air)", self.export_step)
        if self.transverse:
            return [("JSON – parameters and model summary", self.win.export_json)]
        if self.axial:
            return [("JSON – parameters and model summary", self.win.export_json), step]
        return [*base(), step]

    def export_json(self, base) -> None:
        if self.transverse:
            import json

            from PySide6.QtWidgets import QFileDialog, QMessageBox

            from .afm.gui_afm import _plain

            m = self.tfm.model
            if m is None:
                return
            path, _ = QFileDialog.getSaveFileName(self.win, "Export Geometry", f"tfm_{self.tfm.topology_page.topology}.json",
                                                  "JSON (*.json)")
            if path:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"params": _plain(self.tfm.params()), "model": m.summary()}, f, indent=1)
                QMessageBox.information(self.win, "Export Successful", f"Transverse-flux machine written to\n{path}")
            return
        if not self.axial:
            base()
            return
        import json

        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from .afm.gui_afm import _plain

        m = self.afm.model
        if m is None:
            return
        path, _ = QFileDialog.getSaveFileName(self.win, "Export Geometry", f"afm_{m.params['topology']}.json",
                                              "JSON (*.json)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"params": _plain(m.params), "model": _plain(m.summary())}, f, indent=1)
        QMessageBox.information(self.win, "Export Successful", f"Axial-flux machine written to\n{path}")

    def export_step(self) -> None:
        """STEP file of the current machine (radial: the 3D model, the rotor as long as the stator; axial: the
        layered model at the current rotor position)."""
        from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

        if self.transverse:
            QMessageBox.information(self.win, "Export STEP", "The STEP export of the transverse-flux machines is not "
                                                         "available yet.")
            return
        try:
            if self.axial:
                m = self.afm.model
                if m is None:
                    raise ValueError("The axial-flux machine is not valid – see the Geometry step.")
                sector, name = m.symmetry.description, f"afm_{m.params['topology']}"
            else:
                fm = build_model(self.win.type_id, self.win.params(), self.win.winding_panel.layout, self.win.excitation_values(),
                                 self.win.femm_values())
                sector, name = fm.symmetry.description, self.win.type_id
        except Exception as e:  # noqa: BLE001 – an invalid input combination is shown, not raised
            QMessageBox.warning(self.win, "Export STEP", str(e))
            return
        dlg = StepExportDialog(sector, self.win)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        full, air = dlg.full.isChecked(), dlg.air.isChecked()
        path, _ = QFileDialog.getSaveFileName(self.win, "Export STEP", f"{name}{'' if full else '_sector'}.step",
                                              "STEP (*.step *.stp)")
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if self.axial:
                from .afm import build_afm
                from .afm.cad import write_step

                write_step(build_afm(m.params, rotor_angle=m.rotor_angle, full=full), path, air=air)
            else:
                ls = float(self.win.params().get("stack_length", fm.depth_mm))
                lr, off = self._rotor_axial(ls)
                m3 = build_model3d(fm, stator_length=ls, rotor_length=lr, rotor_offset=off,
                                   end_space=None if air else 0.0)
                m3.write_step(path, air=air, full=full)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self.win, "Export STEP", f"The STEP file could not be written:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self.win, "Export Successful", f"STEP model written to\n{path}")

    def refresh_theme(self, base) -> None:
        base()
        self.afm.results_view.field3d_view.refresh_theme()
        self.tfm.results_view.field3d_view.refresh_theme()
        for ws in (self.afm, self.tfm):
            ws.results_view.refresh_theme()
        if self.flux3d:
            self.ws.refresh()

    # ---------------------------------------------------------------- 2D / 3D
    def update_geometry(self, base) -> None:
        base()
        self._schedule_3d()

    def on_material_changed(self, base, key: str = "") -> None:
        base(key)
        if key in SEGMENT_KEYS:  # only the display changes: the 3D model stays
            self._schedule_3d(rebuild=False)

    def _schedule_3d(self, rebuild: bool = True) -> None:
        if rebuild:
            self._model3d = None
        if hasattr(self, "_timer3d") and self._view3d_on:
            self._timer3d.start()

    @staticmethod
    def _rotor_axial(ls: float) -> tuple[float, float]:
        """(rotor length, axial rotor offset) [mm] of the 3D model for the stator length ``ls``: the rotor as long as
        the stator, centred (overhang: rotor overhang and offset not used for now – with the inputs back,
        ``ls + 2 * overhang`` and the offset)."""
        return ls, 0.0

    def magnet_segments(self) -> tuple[int, int]:
        """Magnet segments of the Materials step (across the width, along the stack)."""
        vals = self.win.material_values()
        return tuple(max(1, int(vals.get(k, 1) or 1)) for k in SEGMENT_KEYS)

    def update_3d(self) -> None:
        """Rebuild the 3D model from the current inputs (if they changed) and show it."""
        if not self._view3d_on:
            return
        p = self.win.params()
        ls = float(p.get("stack_length", 100.0))
        lr, off = self._rotor_axial(ls)
        segments = self.magnet_segments()
        page = self.view3d_page
        try:
            axial = (ls, lr, off)
            if self._model3d is None or self._model3d[0] != axial:
                if lr <= 0:
                    raise ValueError(f"The rotor length {lr:g} mm must be positive (overhang ≥ −{ls / 2:g} mm).")
                fm = build_model(self.win.type_id, p, self.win.winding_panel.layout, self.win.excitation_values(),
                                 self.win.femm_values())
                self._model3d = (axial, build_model3d(fm, stator_length=ls, rotor_length=lr, rotor_offset=axial[2],
                                                      end_space=0.0))
            m3 = self._model3d[1]
            parts = tuple(part for part, key in ((STATOR, "stator"), (ROTOR, "rotor"))
                          if key not in self.win.checks or self.win.checks[key].isChecked())
            full = page.full()
            extras, frame_notes = self._extras_3d(m3, full)
            from .surface import extra_components

            page.set_components(components_of(m3) + [c for c in extra_components(extras)
                                                     if c[0] not in {k for k, *_ in components_of(m3)}])
            mesh = surface_mesh(m3, sectors="all" if full else 1, parts=parts, magnet_segments=segments,
                                hidden=page.hidden(), extras=extras)
        except Exception as e:  # noqa: BLE001 – any invalid input combination is shown, not raised
            self._model3d = None
            self.view3d.set_message(f"3D model: {e}")
            return
        ax = m3.axial
        sym = m3.model2d.symmetry
        shown = "full machine" if full or sym.kind == "full" else f"modelled sector: {sym.description}"
        seg = ""
        if any(u.category == "magnets" for u in mesh.units) and segments != (1, 1):
            seg = f"Magnets in {segments[0]} × {segments[1]} segments (width × axial). "
        skew = m3.model2d.skew_offsets
        sk = f"Rotor skewed in {len(skew)} steps. " if skew else ""
        n_hidden = len(page.components.shown_hidden())
        hid = f"{n_hidden} component(s) hidden. " if n_hidden else ""
        frame = ""
        if mesh.extras:
            ew = any(e.key.startswith("coils_") for e in mesh.extras)
            fr = any(e.key in ("housing", "end_caps") for e in mesh.extras)
            frame_txt = "housing, end caps, bearings (Geometry › Thermal) and coolant (Cooling tab)"
            what = " and ".join(w for w, on in (("end windings", ew), (frame_txt, fr)) if on)
            frame = f"With {what}. " if what else ""
        frame += " ".join(frame_notes) + (" " if frame_notes else "")
        info = (f"{MACHINE_TYPES[self.win.type_id].name} – 3D model, {shown}. Active length {ax.stator_length:g} mm. "
                f"{seg}{sk}{frame}{hid}Left drag: rotate · wheel: zoom · middle drag: pan")
        key = (self.win.type_id, full)  # keep the camera while only dimensions change
        self.view3d.set_mesh(mesh, info, reset_camera=key != self._camera_key)
        self._camera_key = key

    def _extras_3d(self, m3, full: bool) -> tuple[list, list]:
        """The parts beyond the cross-section (:func:`torqueforge3d.frame3d.machine_extras`): end windings and – where
        the machine has a thermal model – housing, end caps, bearings, shaft ends, coolant (dimensions of Geometry ›
        Thermal and the Cooling tab); kept while the 3D model, the winding, the Cooling tab and the view stay the same."""
        from torqueforge.thermal.evaluate import setup_of
        from torqueforge.thermal.setup import thermal_analysis_values

        from .frame3d import machine_extras

        inp = self.win._collect_inputs()
        ana = thermal_analysis_values(inp)
        key = (id(m3), full, repr(inp.get("cooling")), inp.get("coil_span"), int(ana.get("th_slices", 4) or 4),
               repr(inp.get("winding")), repr(inp.get("stator")), repr(inp.get("rotor")))
        cached = getattr(self, "_extras_memo", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        notes = []
        try:
            ts = setup_of(inp)
        except Exception as e:  # noqa: BLE001 – no thermal model of this machine: no frame
            ts = None
            notes.append(f"No housing: {e}")
        sym = m3.model2d.symmetry
        try:
            extras, more = machine_extras(m3, self.win.winding_panel.layout, ts, sym.repeats if full else 1,
                                          int(ana.get("th_slices", 4) or 4))
        except Exception as e:  # noqa: BLE001 – the display parts must not break the 3D model
            extras, more = [], [f"End windings / housing not drawn: {e}"]
        out = (extras, notes + more)
        self._extras_memo = (key, out)
        return out

    def on_cooling_changed(self, base, *_) -> None:
        base(*_)
        self._schedule_3d(rebuild=False)  # housing, end caps, coolant, end-winding reach
        self._redraw_field3d(rebuild=True)

    # ---------------------------------------------------------------- the field views of the results in 3D
    def _results_model3d(self):
        """The 3D model of the machine of the shown results (its 2D model, stack length), cached; None: no results."""
        study = getattr(self.win.results_panel, "study", None)
        fm = getattr(study, "model", None)
        if fm is None:
            return None
        hit = getattr(self, "_field3d_model", None)
        if hit is not None and hit[0] is fm:
            return hit[1]
        ls = float(getattr(fm, "depth_mm", 0.0) or self.win.params().get("stack_length", 100.0))
        m3 = build_model3d(fm, stator_length=ls, rotor_length=ls, end_space=0.0)
        self._field3d_model = (fm, m3)
        return m3

    def _results_mesh(self):
        """(3D model, surface mesh) of the field views in 3D: the sectors of Section / Full Machine, the components
        not hidden, the end windings and frame (refined for the field)."""
        m3 = self._results_model3d()
        if m3 is None:
            return None, None
        page = self.field3d_page
        full = self.win.results_panel.field_full()
        key = (id(m3), full, tuple(sorted(page.hidden())), self.magnet_segments(),
               repr(self.win._collect_inputs().get("cooling")))
        hit = getattr(self, "_field3d_mesh", None)
        if hit is not None and hit[0] == key and hit[1] is m3:
            return m3, hit[2]
        memo = getattr(self, "_field3d_meshes", None)  # (the last meshes: a component hidden and shown again)
        if memo is None or memo[0] is not m3:
            memo = self._field3d_meshes = (m3, {})
        if key in memo[1]:
            self._field3d_mesh = (key, m3, memo[1][key])
            return m3, memo[1][key]
        extras, _notes = self._extras_3d(m3, full)
        from .surface import extra_components

        page.set_components(components_of(m3) + [c for c in extra_components(extras)
                                                 if c[0] not in {k for k, *_ in components_of(m3)}])
        mesh = surface_mesh(m3, sectors="all" if full else 1, parts=(ROTOR, STATOR),
                            magnet_segments=self.magnet_segments(), hidden=page.hidden(), refine=True, extras=extras)
        self._field3d_mesh = (key, m3, mesh)
        if len(memo[1]) >= 4:
            memo[1].pop(next(iter(memo[1])))
        memo[1][key] = mesh
        return m3, mesh

    def _redraw_field3d(self, rebuild: bool = False, components_only: bool = False) -> None:
        """Draw the last field of the results on the 3D model again (``rebuild``: the model or its parts changed;
        ``components_only``: only components hidden or shown – the meshes of the last choices stay usable)."""
        if rebuild:
            self._field3d_mesh = None
            if not components_only:
                self._field3d_meshes = None
        last = getattr(self, "_field3d_last", None)
        if last is not None and self.win.results_panel.field3d_on():
            self._draw_field3d(*last)

    def _draw_field3d(self, fd, message: str, ctx: dict) -> None:
        """The field ``fd`` of the Fields tab on the 3D model (``message``: no field). The thermal cross-section
        shows the 3D temperature field of the thermal model (:mod:`torqueforge3d.thermal3d`), every other view the
        cross-section's field along the active length (:mod:`torqueforge3d.field2d3d`)."""
        self._field3d_last = (fd, message, ctx)
        if not self.win.results_panel.field3d_on():
            return
        view = self.field3d_page.view3d
        try:
            m3, mesh = self._results_mesh()
        except Exception as e:  # noqa: BLE001 – shown, not raised
            view.set_message(f"3D model: {e}")
            return
        if mesh is None:
            view.set_message(message or "No results yet: Run Analysis.")
            return
        if view._mesh is not mesh:
            key = (self.win.type_id, ctx.get("full"))
            view.set_mesh(mesh, "", reset_camera=key != getattr(self, "_field3d_camera", None))
            self._field3d_camera = key
        view.set_outlines(bool(ctx.get("outlines", True)))
        sym = m3.model2d.symmetry
        shown = "full machine" if ctx.get("full") or sym.kind == "full" else f"modelled sector: {sym.description}"
        hint = "Left drag: rotate · wheel: zoom · middle drag: pan"
        from torqueforge.gui.results_panel import VIEW_TH

        if ctx.get("view") == VIEW_TH:
            view.set_rotor_angle(0.0)
            self._colour_temperature(view, mesh, m3.axial.stator_length, f"3D model, {shown}. {hint}")
            return
        if fd is None:
            view.set_rotor_angle(0.0)
            view.set_field(None)
            view.set_message(f"{message or 'No field for this view.'}\n{hint}")
            return
        from torqueforge.femm.model import ROTOR_GROUPS

        from .field2d3d import SectionField, colors, face_values, surface_values

        try:
            field = SectionField(fd, ROTOR_GROUPS)
            vals = surface_values(field, mesh)
        except Exception as e:  # noqa: BLE001 – shown, not raised
            view.set_field(None)
            view.set_message(f"Field on the 3D model: {e}")
            return
        turned = field.split
        view.set_rotor_angle(field.rotor_angle - float(ctx.get("slice_offset", 0.0) or 0.0) if turned else 0.0)
        lo, hi = self.win.results_panel.field3d_limits(fd)
        if not hi > lo:
            hi = lo + 1e-9
        fmt = ".2f" if max(abs(lo), abs(hi)) < 100 else ".0f"
        view.set_field(colors(mesh, vals, lo, hi, fd.cmap), hi, fd.label, vmin=lo, unit=fd.unit, fmt=fmt,
                       note="(grey: no value – e.g. end windings, housing)", cmap=fd.cmap,
                       face_values=face_values(field, mesh))
        skew = f" Skewed rotor: the field of the {ctx['slice_note']} on every segment." if ctx.get("slice_note") else ""
        view.set_info(f"{fd.title}\n3D model, {shown}: the cross-section's field along the active length.{skew} "
                      f"{hint}")

    def _colour_temperature(self, view, mesh, length: float, info: str) -> None:
        """Colour the 3D model of ``view`` by the temperature of the thermal operating point (or say why not)."""
        from torqueforge.thermal.plots import CMAP

        from .surface import field_colors
        from .thermal3d import extra_values, face_values, surface_temperatures, thermal_field_of

        th = getattr(self.win.results_panel, "thermal", None)
        try:
            field, why = thermal_field_of(th, length)
            vals = surface_temperatures(field, mesh) if field is not None else None
            temps = dict(getattr(getattr(th, "point", None), "temps", None) or {})
            xvals = extra_values(field, temps, mesh) if field is not None and mesh.extras else None
        except Exception as e:  # noqa: BLE001 – shown, not raised
            field, why, vals, xvals = None, f"Temperature field: {e}", None, None
        if vals is None or not np.isfinite(vals).any():
            view.set_field(None)
            view.set_message(f"{why or 'No temperatures on the shown parts.'}\n{info}")
            return
        both = vals if xvals is None or not len(xvals) else np.concatenate([np.ravel(vals), np.ravel(xvals)])
        lo, hi = float(np.nanmin(both)), float(np.nanmax(both))
        if hi - lo < 0.5:  # (nearly) uniform: a range of 1 K around it
            lo, hi = (lo + hi) / 2 - 0.5, (lo + hi) / 2 + 0.5
        view.set_field(field_colors(mesh, vals, hi, CMAP, vmin=lo, extra_values=xvals), hi, "Temperature",
                       vmin=lo, unit="°C", fmt=".0f", note="(grey: outside the thermal model)", cmap=CMAP,
                       face_values=face_values(field, temps, mesh))
        parts = ("the active length" if not mesh.extras else
                 "the active length from the FE cross-section, the end windings, housing, end caps, bearings, shaft "
                 "ends and coolant from the nodes of the network")
        view.set_info(f"Temperatures at the {field.label}: {lo:.0f} … {hi:.0f} °C on the shown parts "
                         f"({parts}).\n{info}")

    # ---------------------------------------------------------------- project file
    def view3d_settings(self) -> dict:
        """The settings of the 3D view (stored in the project file under ``"view3d"``)."""
        return {**self.view3d.settings(), "full": self.view3d_page.full(),
                "hidden": sorted(self.view3d_page.components.hidden)}

    def apply_view3d_settings(self, values: dict) -> None:
        """Restore :meth:`view3d_settings` (missing keys: defaults)."""
        values = dict(values or {})
        # overhang: self.view3d_form.set_values({p.key: float(values.get(p.key, p.default)) for p in VIEW_PARAMS})
        self.view3d_page.set_full(bool(values.get("full", True)))
        self.view3d_page.components.set_hidden(values.get("hidden") or ())
        self.view3d.apply_settings({"opacity": dict.fromkeys(CATEGORIES, 1.0) | dict(values.get("opacity") or {}),
                                    "explode": values.get("explode", 0.0), "cut": values.get("cut", True),
                                    "cuts": values.get("cuts") or {}})
        self._model3d = None
        self._schedule_3d()

    def _collect_inputs(self, base) -> dict:
        inputs = base()
        if hasattr(self, "view3d"):
            inputs[PROJECT_KEY] = self.view3d_settings()
        if self._afm is not None:
            inputs[AFM_KEY] = {"machine_class": self._machine_class, **self._afm.settings()}
        if self._tfm is not None:
            inputs[TFM_KEY] = self._tfm.settings()
        return inputs

    def _machine_results(self, base) -> dict:
        if not self._afm_ready:
            return base()
        return {AFM_KEY: self.afm.stored_results(), TFM_KEY: self.tfm.stored_results()}

    def _set_machine_results(self, base, results: dict) -> None:
        base({})
        if self._afm_ready:
            self.afm.restore_results(results.get(AFM_KEY))
            self.tfm.restore_results(results.get(TFM_KEY))

    def _session_state(self, base) -> tuple:
        inputs, results = base()
        if self._afm_ready:  # (a new result of an axial- or transverse-flux machine: an unsaved change)
            inputs += f" {self.afm.results_state()} {self.tfm.results_state()}"
        return inputs, results

    def _apply_inputs(self, base, inp: dict) -> None:
        base(inp)
        if hasattr(self, "view3d"):
            self.apply_view3d_settings(inp.get(PROJECT_KEY, {}))
        if self._afm_ready:
            values = dict(inp.get(AFM_KEY) or {})
            cls = values.get("machine_class", "radial")  # a new / radial project: radial flux
            self.afm.apply_settings(values)
            self.tfm.apply_settings(inp.get(TFM_KEY) or {})
            self.set_machine_class(cls)
            paths = (inp.get("winding") or {}).get("parallel_paths")
            if self.flux3d and paths is not None and paths != self.win.winding_form.values()["parallel_paths"]:
                # (lowered above to what the winding of the radial-flux machine in the project allows)
                self.win._parallel_note = ""
                self.win.winding_form.set_values({"parallel_paths": paths})
                self.win.update_femm_info()


def main_window() -> tf_app.MainWindow:
    """The main window with all machine classes."""
    return tf_app.MainWindow(Flux3dExtension)


def main() -> None:
    """Start TorqueForge with all machine classes (everything else as ``torqueforge.gui.app.main``)."""
    tf_app.main(Flux3dExtension)


if __name__ == "__main__":
    sys.exit(main())
