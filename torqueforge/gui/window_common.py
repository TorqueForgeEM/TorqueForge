"""Constants and helpers shared by the parts of the main window (``window_*.py``, ``app.py``)."""

from __future__ import annotations

import functools
import math
import os
import re
import sys
import tempfile

from PySide6.QtCore import QEvent, QObject, QPointF, QSettings, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import QFormLayout, QLabel, QScrollArea, QWidget

from .. import core
from ..femm.materials import magnet_properties
from ..femm.settings import FIELD_EXCITATION_PARAMS, STATOR_EXCITATION_PARAMS
from ..geometry import Machine, default_params, generate_machine
from ..geometry.shapes import regions
from ..project import SUFFIX as PROJECT_SUFFIX
from . import theme

# the solver parts (core.PARTS) behind an Analyses card (the torque–speed: its basis, torque_speed_source)
# (the AC winding losses: an option of the rotation, open circuit and efficiency map – their parts with the card)
CARD_PARTS = {"rotation": ("rotation", "static", "ac_rotation"), "open_circuit": ("open_circuit", "ac_open_circuit"),
              "fluxmap": ("fluxmap",), "effmap": ("effmap", "ac_map"), "load_profile": ("effmap", "ac_map"),
              "mechanics": ("mechanics",), "thermal": ("thermal", "effmap_temps"),
              "demag": ("demag", "demag_crit", "demag_map", "demag_scmap"), "simmodel": ("simmodel",)}

SECTOR, FULL = "Sector View", "Full Machine (360°)"
NO_FILE = "Machine Geometry Drawer"  # window title without a project file
# excitation inputs -> coils highlighted in the cross-section while the value is edited / hovered
_STATOR_COILS = ((("stator", "coil_left"), ("stator", "coil_right")), "Stator Winding (3-Phase)")
_FIELD_COILS = ((("rotor", "coil_left"), ("rotor", "coil_right"), ("rotor", "coil")), "Field Winding (DC)")
EXCITATION_REGIONS = {p.key: _STATOR_COILS for p in STATOR_EXCITATION_PARAMS} | {
    p.key: _FIELD_COILS for p in FIELD_EXCITATION_PARAMS}
# left (input) tab -> right (view) tab shown with it; the right tabs stay freely selectable
# the loss inputs of the material groups, shown in the Loss Models tab (the material forms keep them)
LOSS_MATERIAL_KEYS = {
    "magnets": ("magnet_sigma", "magnet_seg_width", "magnet_seg_axial"),
    "rotor_sleeve": ("sleeve_sigma",),
    "rotor_wedges": ("wedge_sigma",),
}

VIEW_FOR_TAB = {
    "Topology": "Cross-Section",
    "Geometry": "Cross-Section",
    "Windings": "Winding",
    "Materials": "Cross-Section",
    "Operating Point": "Cross-Section",
    "Loss Models": "Cross-Section",
    "Calibration": "B–H Curves",  # shows the calibrated B–H curves and the magnet line
    "Solver": "Cross-Section",
    "Analyses": "Results",
    "Display": "Cross-Section",
}


# order of the input rows: the coarse quantities first (counts, construction, radii and gaps), then the details
STATOR_ORDER = ("N_slot", "Zp", "stack_length", "skew_steps", "skew_angle", "stator_type", "R_out", "R_in", "air_gap", "air_gap_o", "slot_type",
                "slot_bottom", "B_s0", "H_s0", "H_s1", "H_s2", "tooth_width", "B_s2", "R")
_ROTOR_CHOICES = ("num_layers", "N_r_slots_per_pole", "segments", "pole_shoe_type", "halbach_layout",
                  "halbach_main", "halbach_mode", "halbach_angles", "halbach_side_angle", "magnetization")
_ROTOR_RADII = ("r_in", "r_bore", "r_iron_in", "r_iron_out", "r_out")  # (r_bore: hollow shaft)
_ROTOR_ARCS = ("alpha_pu", "alpha_m", "alpha_iron", "alpha_p", "alpha_pole_head")
# Dimensions of the stator and rotor tabs that keep their "?": their meaning is not clear from the label and the
# highlighted dimension in the drawing (the other lengths, angles and ratios show it there; their help texts
# stay in the scripting interface). Choices, counts and check boxes always keep it.
_GEOMETRY_HELP_KEYS = frozenset(("skew_angle", "r_bore", "r_fillet", "halbach_main", "halbach_side_angle",
                                 "loaf_ratio"))


def _geometry_help(p) -> bool:
    """Whether a stator / rotor input shows its "?" (see ``_GEOMETRY_HELP_KEYS``)."""
    return p.kind != "float" or p.key.removeprefix("o_") in _GEOMETRY_HELP_KEYS


def _ordered(params, order) -> list:
    """``params`` with the keys of ``order`` first (in that order), the others behind in their own order."""
    rank = {k: i for i, k in enumerate(order)}
    return sorted(params, key=lambda p: rank.get(p.key, len(order)))  # stable: e.g. the outer slots stay last


def _ordered_rotor(params) -> list:
    """Rotor rows: design choices and counts, radii, pole arcs, then the details; barrier layers kept together
    (distance, thickness, bridge, magnet of layer 1, then layer 2, …). Double rotors: inner, then outer rotor."""
    import re

    def key(ip):
        i, p = ip
        k = p.key.removeprefix("o_")
        outer = p.key.startswith("o_")
        for group, keys in enumerate((_ROTOR_CHOICES, _ROTOR_RADII, _ROTOR_ARCS)):
            if k in keys:
                return outer, group, keys.index(k), 0
        layer = re.fullmatch(r"(Distance|Dicke|Bridge|Web|Magnet|MagnetSide)_(\d)", k)
        return outer, 3, int(layer.group(2)) if layer else 0, i

    return [p for _, p in sorted(enumerate(params), key=key)]


class _ShowOnce(QObject):
    """Runs ``fn`` when ``widget`` is shown next (once; a newer one replaces it)."""

    def __init__(self, widget: QWidget, fn):
        super().__init__(widget)
        self.fn = fn
        widget.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.Show and self.fn is not None:
            obj.removeEventFilter(self)
            obj._tf_show_once = None
            fn, self.fn = self.fn, None
            self.deleteLater()
            fn()
        return False


def _on_next_show(widget: QWidget, fn) -> None:
    once = getattr(widget, "_tf_show_once", None)
    if once is not None:
        once.fn = fn  # (a second theme switch before it was shown: the newest redraw)
    else:
        widget._tf_show_once = _ShowOnce(widget, fn)


def _with_header(page: QWidget, title: str, sub: str = "") -> QWidget:
    """``page`` with its title at the top. What the page is for – its own hint (a ``QLabel#hint`` as first widget, taken
    out) or ``sub`` – is the tooltip of the title. Only the look: the widgets of the page stay the same objects."""
    lay = page.layout()
    lay.setContentsMargins(20, 14, 20, 16)
    t = QLabel(title)
    t.setObjectName("analysesTitle")
    t.setContentsMargins(0, 0, 0, 6)
    first = next((x for x in (lay.itemAt(i).widget() for i in range(min(lay.count(), 2)))
                  if isinstance(x, QLabel) and x.objectName() == "hint"), None)
    if first is not None:
        lay.removeWidget(first)
        sub = first.text()
        first.hide()
        first.setParent(page)
    t.setToolTip(f"<p>{sub}</p>" if sub else "")
    if isinstance(lay, QFormLayout):
        lay.insertRow(0, t)
    else:
        lay.insertWidget(0, t)
    return page


def scroll_area(widget: QWidget) -> QScrollArea:
    """``widget`` in a frameless area that scrolls vertically."""
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


_SIM_STAGES = {"start": "Simulation model: preparing the tables …",  # (the busy row while it is written)
               "refine": "Simulation model: refining the tables …",
               "invert": "Simulation model: inverting the flux maps …",
               "write": "Simulation model: writing the files …"}


STOP_GRACE_MS = 20_000  # Stop pressed and FEMM still busy after this: ending its processes is offered
SHELVED_NOTICE = ("Inputs changed (geometry, winding, excitation, materials or FEMM model): the results shown belong "
                  "to the earlier inputs – Reset Settings restores them, Run Simulation computes new results.")
WINDOW_GEOMETRY_KEY, WINDOW_SPLIT_KEY = "window/geometry", "window/split"  # (settings: the window as closed last)
RUN_STALE = ("Inputs changed while FEMM is running – its results will be shown greyed, as results of the inputs it "
             "was started with (Reset Settings restores them)")
RUN_SHELVED = ("Inputs changed while FEMM was running: the results of this run are shown greyed, for the inputs they "
               "were computed with – Reset Settings restores those inputs, Run Simulation computes new results.")


def _magnet_overreach(type_id: str, params: dict, view: dict, rotor: dict) -> list:
    """Parts of the drawn rotor magnets outside their own pole: the pole between its two boundaries, each moved
    towards the pole axis by half the iron web 2·w_bridge (``rotors.common.pole_region``) – the check the V / Δ rotor
    builders make (``fit_to_pole``) on the cross-section as drawn."""
    from shapely.affinity import rotate as rotate_deg

    from ..geometry.rotors.common import pole_region
    from ..geometry.shapes import union

    mags = [g for k, g in rotor.items() if "magnet" in k and g is not None and not g.is_empty]
    if not mags:
        return []
    zp = int(params["Zp"])
    pitch = math.pi / zp
    n = 2 * zp if view.get("full_machine") else max(1, int(view.get("num_poles", 1)))
    rot = math.radians(float(view.get("rotate_rotor_deg", 0.0)))
    web = 2 * float(params.get("w_bridge", 0.0) or 0.0)
    magnets = union(*mags)
    x0, y0, x1, y1 = magnets.bounds
    region = pole_region(pitch, web, max(abs(x0), abs(x1), abs(y0), abs(y1)) * 1.5 + 1.0)
    # the drawn poles: what lies outside all of them is in an iron web between two poles or beyond the drawn sector
    poles = union(*(rotate_deg(region, math.degrees((k - 0.5) * pitch + rot), origin=(0.0, 0.0))
                    for k in range(1, n + 1)))
    return [g for g in (part.difference(poles) for part in regions(magnets))
            if g.area >= 1e-3]  # [mm²] (the tolerance of fit_to_pole)


@functools.cache
def _magnets_cross_poles_by_design(type_id: str) -> bool:
    """Whether the magnets of the default rotor of ``type_id`` already lie outside their pole by
    :func:`_magnet_overreach` (spoke magnets sit on the pole boundary): then that test says nothing for this type."""
    try:
        m = generate_machine(type_id, default_params(type_id), full_machine=False, num_poles=2)
        return bool(_magnet_overreach(type_id, m.params, m.view, m.rotor))
    except Exception:  # noqa: BLE001 – no default geometry: the test is not used
        return True


def pole_boundary_overreach(m: Machine) -> list:
    """Parts of the rotor magnets of ``m`` that reach over the boundary of their pole (see :func:`_magnet_overreach`);
    empty if there are none or the rotor type has magnets on the pole boundary by design."""
    if m.rotor_para.get("imported") or m.params.get("rotor_import") is not None:
        return []
    try:
        if _magnets_cross_poles_by_design(m.type_id):
            return []
        return _magnet_overreach(m.type_id, m.params, m.view, m.rotor)
    except Exception:  # noqa: BLE001 – a geometry the test cannot handle: nothing named
        return []


def magnet_size_labels(params) -> str:
    """The rotor inputs that make the magnets of a V / Δ layer smaller or flatter (V angle, magnet width and
    thickness), named as in the form: "V Angle α_V, Magnet Width w_m or Magnet Thickness h_m"."""
    labels = [re.sub(r"\s*\[[^\]]*\]", "", p.label) for p in params
              if re.fullmatch(r"(alpha_v|w_m|h_m)(_v|\d)?", p.key)]
    return ", ".join(labels[:-1]) + f" or {labels[-1]}" if len(labels) > 1 else "".join(labels)


def magnet_temperature_warnings(values: dict, props: dict | None = None) -> list[str]:
    """Where the linear temperature coefficients of the magnet (Materials values) leave their range at the magnet
    temperature: B_r(T) ≤ 0 (the magnets are modelled without remanence) and H_cJ(T) ≤ 0 (the demagnetisation
    check finds the magnets fully demagnetised). Plain text, one line each."""
    from ..femm.settings import magnet_demag_data

    m = props or magnet_properties(values)
    d = magnet_demag_data(values)
    out = []
    if m["factor"] <= 0:
        out.append(f"B_r(T) ≤ 0: with α(B_r) = {d.alpha_br:g} %/K the remanence vanishes at {m['temp']:g} °C "
                   f"(factor {m['factor']:.3f}) – the magnets are modelled without remanence. The linear coefficient "
                   "does not hold that far: check the magnet temperature and α(B_r).")
    if d.temp >= d.hcj_zero_temp:
        out.append(f"H_cJ(T) ≤ 0: with α(H_cJ) = {d.alpha_hcj:g} %/K the coercivity reaches zero at "
                   f"{d.hcj_zero_temp:.0f} °C (magnet temperature {d.temp:g} °C) – outside the range of the "
                   "linear coefficient (the demagnetisation check would find the magnets fully demagnetised). Lower "
                   "the magnet temperature or choose a grade with a higher H_cJ.")
    return out


def _run_icon() -> QIcon:
    """Small orange "play" triangle that highlights the Analyses tab (independent of the style sheet)."""
    pm = QPixmap(14, 14)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(theme.BRAND_ORANGE))
    p.drawPolygon(QPolygonF([QPointF(2, 1), QPointF(13, 7), QPointF(2, 13)]))
    p.end()
    return QIcon(pm)


_json_clean = core.json_clean


RESOURCES = os.path.join(os.path.dirname(__file__), "resources")


def _file_stamp(path: str) -> tuple[int, int] | None:
    """(modification time, size) of a file, None if there is none."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def study_unit(study) -> str:
    """The current unit of the demagnetisation results of a study (A; A/mm² with a current-density excitation)."""
    from ..femm.demag import demag_results

    return getattr(demag_results(study)[0], "current_unit", "A") or "A"


def _settings() -> QSettings:
    """Per-user preferences (theme)."""
    return QSettings("TorqueForge", "TorqueForge")


SEC_PER_SOLUTION_KEY = "femm/sec_per_solution"  # time of one FEMM solution on this computer, learnt from the runs
MAPS_BUSY = "efficiency maps being computed …"  # (in the status line until the maps of a run are done)
SEC_PER_SOLUTION_START = 1.3  # [s] before the first run
DRAW_SECONDS_KEY = "femm/draw_seconds"  # time to start FEMM and draw the model, learnt from the runs (rings only)


def _stored_draw_seconds() -> float:
    try:
        value = float(_settings().value(DRAW_SECONDS_KEY, 1.0))
    except (TypeError, ValueError):
        return 1.0
    return min(60.0, max(0.1, value)) if math.isfinite(value) else 1.0


def solver_words(own: bool, n: int) -> tuple[str, str]:
    """What a run consists of and what it runs on, for the texts: (" on 20 FEMM instances", "FEMM solutions")."""
    what = "threads" if own else "FEMM instances"
    return f" on {n} {what}" if n > 1 else "", "field solutions" if own else "FEMM solutions"


def _stored_sec_per_solution(own: bool = False) -> float:
    """The time of one solution per instance learnt by the last run (of any session), else the start value."""
    start = SEC_PER_SOLUTION_START / 8 if own else SEC_PER_SOLUTION_START
    try:
        value = float(_settings().value(SEC_PER_SOLUTION_KEY + ("_own" if own else ""), start))
    except (TypeError, ValueError):
        return start
    return min(30.0, max(0.05, value)) if math.isfinite(value) else start


def app_icon() -> QIcon:
    """TorqueForge logo (multi-size .ico on Windows, PNG elsewhere)."""
    name = "torqueforge.ico" if sys.platform == "win32" else "torqueforge.png"
    return QIcon(os.path.join(RESOURCES, name))


def _project_patterns() -> str:
    """File dialog pattern of project files."""
    return f"*{PROJECT_SUFFIX}"


DISCLAIMER = os.path.join(RESOURCES, "DISCLAIMER.txt")
DISCLAIMER_DE = os.path.join(RESOURCES, "DISCLAIMER_DE.txt")
DISCLAIMER_KEY = "disclaimer/accepted"  # setting: SHA-256 of the text accepted with "Yes, don't show again"


LICENSE_CONTACT = "info@torqueforge.de / https://torqueforge.de"  # (as the "Contact:" line of the disclaimer: packaging/product.py)
LICENSE_SALES = "licence@torqueforge.de"  # purchase of licenses
SCRIPTING_NOT_IN_DEMO = ("Model scripts (Python, MATLAB) are not available in the TorqueForge demo – projects (.tqf) "
                         f"are. Full licenses are not available yet; if you are interested, write to {LICENSE_SALES}.")


ERROR_LOG = os.path.join(tempfile.gettempdir(), "TorqueForge_errors.log")


def log_exception(exc: BaseException) -> str:
    """Append the traceback of ``exc`` to :data:`ERROR_LOG` (and stderr); the path, "" if it cannot be written."""
    import datetime
    import traceback

    text = "".join(traceback.format_exception(exc))
    sys.stderr.write(text)
    try:
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"--- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{text}\n")
    except OSError:
        return ""
    return ERROR_LOG
