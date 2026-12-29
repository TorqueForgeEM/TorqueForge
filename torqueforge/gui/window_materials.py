"""The input pages Topology, Geometry, Materials, Calibration, Frame, Cooling and Loss Models."""

from __future__ import annotations

import os

import matplotlib
from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import core
from ..core import LAMINATION_PARTS
from ..femm import default_values
from ..femm.materials import (
    bh_curve,
    calibrated_curve,
    grade_key,
    lamination,
    laminations,
    magnet_key,
    magnet_line,
)
from ..femm.settings import CALIBRATION_GROUPS, FRICTION_PARAMS, IRON_MODEL_PARAMS, MATERIAL_GROUPS
from ..geometry import MACHINE_TYPES
from ..geometry.catalog import (
    SKEW_PARAMS,
    STATOR_DOUBLE_PARAMS,
    STATOR_OUTER_PARAMS,
    STATOR_PARAMS,
    Param,
    skew_magnet_segments,
)
from ..materials import magnets, soft_materials, wedges
from . import look
from .extension import extensible
from .friction_panel import FrictionCurveEditor, friction_text
from .widgets import FlowLayout, HoverWatcher, IntSpin, MultiForm, ParamForm, mirror_rows
from .window_common import (
    LOSS_MATERIAL_KEYS,
    STATOR_ORDER,
    VIEW_FOR_TAB,
    _geometry_help,
    _ordered,
    _ordered_rotor,
)


class ComponentPages:
    """The input pages Topology, Geometry, Materials, Calibration, Frame, Cooling and Loss Models. A part of ``MainWindow``."""

    @extensible
    def _build_topology_tab(self) -> QWidget:
        """First step: stator/rotor arrangement, rotor family and rotor design."""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(16)
        hint = QLabel("Choose the machine: how stator and rotor are arranged, the rotor family and its exact design. "
                      "Switching the arrangement keeps the rotor design. A new rotor design keeps the stator you "
                      "configured and starts from its defaults, scaled to fit your air gap (next step) – or from its last "
                      "dimensions while the stator is the same; a new arrangement keeps pole pairs, slots, active "
                      "length and skew.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        v.addWidget(self.type_combo)
        v.addWidget(self._build_import_box())
        v.addStretch(1)
        return w

    def _build_import_box(self) -> QWidget:
        """Rotor and / or stator from a DXF drawing instead of the parametric design."""
        box = QWidget()
        bv = QVBoxLayout(box)
        bv.setContentsMargins(0, 0, 0, 0)
        self.dxf_info = QLabel()
        self.dxf_info.setWordWrap(True)
        self.dxf_info.setObjectName("small")
        self.dxf_info.hide()  # (shown with an import)
        bv.addWidget(self.dxf_info)
        row = QHBoxLayout()
        self.dxf_buttons = {}
        for key, text, tip, slot in (
                ("import", "Import DXF…", ("Rotor, stator or both from a DXF drawing: mark the regions by points, "
                                           "symmetry and pole axis are detected"), lambda: self.import_dxf()),
                ("edit", "Edit Import…", "Open the imported drawing again with its points", lambda: self.import_dxf(
                    edit=True)),
                ("rotor", "Parametric Rotor", "Remove the imported rotor: back to the parametric rotor design",
                 lambda: self.remove_dxf("rotor")),
                ("stator", "Parametric Stator", "Remove the imported stator: back to the parametric stator",
                 lambda: self.remove_dxf("stator"))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
            self.dxf_buttons[key] = b
        look.set_icon(self.dxf_buttons["import"], "open")
        row.addStretch(1)
        bv.addLayout(row)
        return box

    @extensible
    def _build_geometry_tab(self) -> QWidget:
        """Stator and rotor parameters as sub-tabs, plus the geometry actions."""
        w = QWidget()
        v = QVBoxLayout(w)
        v.setSpacing(6)
        # active length: one value for stator and rotor, above both sub-tabs (stored in the stator forms)
        length_box = QWidget()
        lv = QVBoxLayout(length_box)
        lv.setContentsMargins(0, 0, 0, 4)
        lv.setSpacing(0)
        self.length_form = ParamForm([Param(
            "stack_length", "Active Length L_Fe [mm]", 100.0, minimum=0.1, maximum=1e4,
            help="Axial active length of the machine: the lamination stack length, <b>the same for stator and "
                 "rotor</b> (the 2D model has one depth for both). It is the depth of the FEMM model – torque, flux "
                 "linkage, induced voltage, losses and resistance scale with it.")])
        self.length_form.changed.connect(self._on_stack_length_changed)
        self._watch_dimensions(self.length_form)
        lv.addWidget(self.length_form)
        # rotor step skew (every rotor type; stored with the stator like the active length)
        self.skew_form = ParamForm(SKEW_PARAMS)
        self.skew_form.changed.connect(self._on_skew_changed)
        lv.addWidget(self.skew_form)
        self.skew_info = QLabel()
        self.skew_info.setObjectName("small")
        self.skew_info.setWordWrap(True)
        self.skew_info.hide()
        lv.addWidget(self.skew_info)
        v.addWidget(length_box)
        self.geo_tabs = look.CurrentTabs()
        self.geo_tabs.setObjectName("wideTabs")
        self.geo_tabs.setIconSize(QSize(22, 22))
        # one stator form per arrangement: inner runner, outer runner, double rotor (slots on both sides)
        self.stator_stack = look.CurrentStack()
        self.stator_forms: dict[str, ParamForm] = {}
        for arr, params in (("inner", STATOR_PARAMS), ("outer", STATOR_OUTER_PARAMS), ("double", STATOR_DOUBLE_PARAMS)):
            form = ParamForm(params, order=lambda ps: _ordered(ps, STATOR_ORDER), show_help=_geometry_help)
            form.changed.connect(self.on_stator_changed)
            form.drive_requested.connect(self._on_drive_requested)
            self._watch_dimensions(form)
            form.hide_rows(("stack_length", "Zp", *(q.key for q in SKEW_PARAMS)))  # active-length box / rotor tab
            self.stator_forms[arr] = form
            self.stator_stack.addWidget(look.FitArea(form))
        stator_page = QWidget()
        sv = QVBoxLayout(stator_page)
        sv.setContentsMargins(0, 10, 0, 0)
        sv.setSpacing(4)
        self.scale_check = QCheckBox("Scale whole machine with")
        symbol = look.RowLabel("Stator Outer Radius R_out")
        symbol.set_name("")
        self.scale_row = QWidget()  # (hidden as a whole: imported stator, 3D machines)
        scale_row = QHBoxLayout(self.scale_row)
        scale_row.setContentsMargins(0, 0, 0, 0)
        scale_row.setSpacing(0)
        scale_row.addWidget(self.scale_check)
        scale_row.addWidget(symbol, 1)
        self.scale_check.setToolTip(
            "When R_out changes, every length of stator and rotor (radii, slots, magnets, barriers, air gap, …) is "
            "scaled by the same factor; angles, ratios and counts stay. Untick to change R_out alone.")
        sv.addWidget(self.scale_row)
        sv.addWidget(self.stator_stack, 1)
        self.stator_import_label = QLabel()  # instead of the stator inputs when the stator is imported
        self.stator_import_label.setWordWrap(True)
        self.stator_import_label.setObjectName("infoBox")
        self.stator_import_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        sv.addWidget(self.stator_import_label, 1)
        self.geo_tabs.addTab(stator_page, QIcon(look.picto("tab_stator", 22)), "Stator")

        # rotor tab: the pole pairs as first row of every rotor form (stored in the stator forms, the winding
        # follows them), then the design
        rotor_page = QWidget()
        rv = QVBoxLayout(rotor_page)
        rv.setContentsMargins(0, 8, 0, 0)
        rv.setSpacing(0)
        self.rotor_stack = look.CurrentStack()
        self.rotor_forms: dict[str, ParamForm] = {}
        self.pole_spins: dict[str, IntSpin] = {}
        for mt in MACHINE_TYPES.values():
            form = ParamForm(mt.rotor_params, order=_ordered_rotor, show_help=_geometry_help)
            form.changed.connect(self.on_rotor_changed)
            form.drive_requested.connect(self._on_drive_requested)
            self._watch_dimensions(form)
            spin = IntSpin()
            spin.setRange(1, 40)
            spin.setKeyboardTracking(False)
            spin.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            spin.setMinimumWidth(110)
            spin.valueChanged.connect(self._on_pole_pairs_changed)
            form.add_extra_row("Zp", "Pole Pairs Z_p", spin, help_text=(
                "Pole pairs of the rotor (2·Z_p poles; a double-rotor machine: both rotors). The stator winding is "
                "laid out for this pole count – see Pole/Slot Matrix."))
            self.pole_spins[mt.id] = spin
            self.rotor_forms[mt.id] = form
            self.rotor_stack.addWidget(look.FitArea(form))
        rv.addWidget(self.rotor_stack, 1)
        self.rotor_import_label = QLabel()  # instead of the rotor inputs when the rotor is imported
        self.rotor_import_label.setWordWrap(True)
        self.rotor_import_label.setObjectName("infoBox")
        self.rotor_import_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        rv.addWidget(self.rotor_import_label, 1)
        self.geo_tabs.addTab(rotor_page, QIcon(look.picto("tab_rotor", 22)), "Rotor")
        self.geo_tabs.addTab(self.winding_panel.matrix_page, QIcon(look.picto("tab_matrix", 22)), "Pole/Slot Matrix")
        self.frame_page = look.FitArea(self._build_frame_tab())
        self.geo_tabs.addTab(self.frame_page, QIcon(look.picto("tab_thermal", 22)), "Thermal")
        self.geo_tabs.currentChanged.connect(
            lambda _i: self.winding_panel.matrix_shown(self.geo_tabs.currentWidget() is self.winding_panel.matrix_page))
        self.geo_tabs.currentChanged.connect(self._on_geo_tab_changed)  # Thermal: the axial section
        v.addWidget(self.geo_tabs)

        buttons = FlowLayout()  # the cross-section follows every edit by itself (wraps on a narrow panel)
        b = QPushButton("Reset Defaults")
        b.clicked.connect(self.on_reset)
        buttons.addWidget(b)
        buttons.setContentsMargins(0, 6, 0, 0)
        v.addLayout(buttons)  # (Export Geometry: next to the Cross-Section / 3D Model tabs)
        v.addStretch(1)

        def share(_i: int = 0) -> None:  # the matrix takes the height of the panel, the inputs as much as they need
            matrix = self.geo_tabs.currentWidget() is not None and self.geo_tabs.currentWidget().property("fills")
            v.setStretchFactor(self.geo_tabs, 1 if matrix else 0)
            v.setStretch(v.count() - 1, 0 if matrix else 1)
            b.setVisible(not matrix)

        self.geo_tabs.currentChanged.connect(share)
        return w

    @extensible
    def _build_materials_tab(self) -> QWidget:
        """One box per machine component; hovering or editing it highlights the component."""
        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel("All components of stator and rotor. Hover over a component or edit its material to "
                      "highlight it in the cross-section.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        self.material_forms: dict[str, ParamForm] = {}
        self.material_boxes: dict[str, QGroupBox] = {}
        signs = {"stator_lamination": "stator", "stator_winding": "winding", "slot_opening": "wedge", "air_gap": "gap",
                 "rotor_lamination": "rotor", "magnets": "magnet", "shaft": "shaft", "rotor_sleeve": "sleeve",
                 "rotor_winding": "rotor_winding", "field_winding": "rotor_winding", "rotor_wedges": "wedge"}
        self.lamination_info: dict[str, QLabel] = {}
        self._material_hover = HoverWatcher(self, lambda gid: self._set_dimension(hover=f"group:{gid}" if gid else ""))
        part = None
        for g in MATERIAL_GROUPS:
            if g.part != part:
                part = g.part
                if any(q.part == part and q.params for q in MATERIAL_GROUPS):
                    head = QLabel(part)
                    head.setObjectName("groupHead")
                    v.addWidget(head)
            # (what a component is for: the tooltip of its head)
            box, bv = look.group(g.title.replace("&", "&&"), signs.get(g.id, "gear"), g.info)
            if g.params:
                form = ParamForm(g.params)
                form.set_values(default_values(g.params))
                form.changed.connect(self.on_material_changed)
                # leaving a row inside the box falls back to the whole component
                form.hovered.connect(lambda key, gid=g.id, b=box: self._set_dimension(
                    hover=key or (f"group:{gid}" if b.underMouse() else "")))
                form.focused.connect(lambda key: self._set_dimension(focus=key))
                self.material_forms[g.id] = form
                bv.addWidget(form)
            if g.id in ("stator_lamination", "rotor_lamination"):
                part_key = g.id.split("_")[0]
                lam = QLabel()
                lam.setWordWrap(True)
                lam.setObjectName("small")
                self.lamination_info[part_key] = lam
                bv.addWidget(lam)
            if g.id in ("stator_lamination", "rotor_lamination", "magnets"):
                kind = "magnet" if g.id == "magnets" else "steel"
                box.add_action(look.small_button(
                    "B–H", "B–H curves of the materials in use; hover over the material list to preview others",
                    lambda _=False, k=kind: self.show_bh(k)))
                box.add_action(look.small_button(
                    "Data Sheet", "Data sheet (PDF) of the selected material: properties, source of the data, "
                    + ("demagnetisation curves over temperature" if kind == "magnet" else
                       "B–H curve, typical losses and the fitted loss models"),
                    lambda _=False, pk=("magnet" if kind == "magnet" else part_key): self.open_datasheet(pk)))
            if g.id == "rotor_wedges":
                box.add_action(look.small_button(
                    "Data Sheet", "Data sheet (PDF) of the selected wedge material: properties and source of the data",
                    lambda _=False: self.open_datasheet("wedge")))
            self._material_hover.watch(box, g.id)
            self.material_boxes[g.id] = box
            v.addWidget(box)
            box.set_empty(not g.params)  # (nothing to choose, e.g. the air gap: no card)
        v.addStretch(1)
        # hovering over a material list previews its curve in the B–H window
        for gid, key, kind in (("stator_lamination", "stator_steel", "steel"), ("stator_lamination", "stator_bh", "steel"),
                               ("rotor_lamination", "rotor_steel", "steel"), ("rotor_lamination", "rotor_bh", "steel"),
                               ("magnets", "magnet", "magnet")):
            combo = self.material_forms[gid]._widgets[key]
            combo.highlighted.connect(lambda i, c=combo, k=key, kd=kind: self._preview_bh(kd, k, c.itemData(i)))
            combo.popup_hidden.connect(lambda: self.bh_panel.clear_preview() if hasattr(self, "bh_panel") else None)
        v.setSpacing(12)
        self._update_lamination_info()
        return w

    # ---------------------------------------------------------------- B–H curves
    def _current_bh(self, kind: str) -> list:
        """Curves in use ``(label, H, B, role, group)``: role "used", or with a calibration factor ≠ 1 the data-sheet
        "reference" and the "calibrated" curve the FEMM model gets; group = colour (stator / rotor / magnet)."""
        vals = self.material_values()
        if kind == "magnet":
            h, b, label = magnet_line(vals)
            k_br = float(vals.get("cal_br", 1.0))
            if abs(k_br - 1.0) < 1e-12:
                return [(label, h, b, "used", "magnet")]
            h0, b0, label0 = magnet_line(vals | {"cal_br": 1.0})
            return [(f"{label0} – reference", h0, b0, "reference", "magnet"),
                    (f"calibrated, B_r × {k_br:g}: {label}", h, b, "calibrated", "magnet")]
        out = []
        for part in LAMINATION_PARTS:
            bh, mu_r, _ = lamination(vals, part)
            grade = grade_key(vals.get(f"{part}_steel"))
            name = soft_materials()[bh].name if bh in soft_materials() else bh
            src = f"linear μr = {mu_r:g}" if bh is None else (name if bh == grade else f"{grade}, B–H of {name}")
            h, b = bh_curve(bh, mu_r)
            k_h = float(vals.get(f"cal_bh_{part}", 1.0))
            if k_h != 1.0 and len(h):  # the curve the FEMM model gets (Calibration tab)
                out.append((f"{part.capitalize()}: {src} – reference", h, b, "reference", part))
                out.append((f"{part.capitalize()}: calibrated, H × {k_h:g}", *calibrated_curve(h, b, k_h),
                            "calibrated", part))  # (the curve FEMM gets: k_H on the polarisation only)
            else:
                out.append((f"{part.capitalize()}: {src}", h, b, "used", part))
        return out

    def open_datasheet(self, part: str) -> None:
        """Open the data sheet (PDF) of the lamination of ``part`` (custom: of the material with its B–H curve) or,
        with ``part`` "magnet", of the magnet grade, with "wedge" of the rotor wedge material."""
        vals = self.material_values()
        if part == "magnet":
            m = magnets().get(magnet_key(vals.get("magnet")))
        elif part == "wedge":
            m = wedges().get(vals.get("wedge_material"))
        else:
            bh = lamination(vals, part)[0]
            m = soft_materials().get(bh) if bh else None
        if m is None:
            QMessageBox.information(self, "Data Sheet", "Own data (linear μr / custom material) have no data sheet.")
            return
        if not os.path.isfile(m.datasheet):
            QMessageBox.warning(self, "Data Sheet", f"The data sheet of {m.name} is missing:\n{m.datasheet}\n\n"
                                "Run 'python -m tools.matdb.build' to create the data sheets.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(m.datasheet))

    def show_bh(self, kind: str) -> None:
        """Show the B–H view (right panel) for the laminations or the magnets."""
        self.bh_panel.set_kind(kind)
        self.bh_panel.set_current(kind, self._current_bh(kind))
        self.main_tabs.setCurrentWidget(self.bh_panel)

    def _preview_bh(self, kind: str, key: str, value) -> None:
        """Curve of the list entry under the mouse (while the B–H view is shown)."""
        panel = getattr(self, "bh_panel", None)
        if panel is None or self.main_tabs.currentWidget() is not panel or value is None:
            return
        if panel.kind != kind:  # hovering over the magnet list shows the magnets, and vice versa
            panel.set_kind(kind)
            panel.set_current(kind, self._current_bh(kind))
        vals = self.material_values()
        if kind == "magnet":
            h, b, label = magnet_line(vals, value)
            panel.set_preview(label, h, b)
            return
        part = key.split("_")[0]
        name = lambda k: soft_materials()[k].name if k in soft_materials() else k
        if key.endswith("_bh"):
            bh, mu_r, label = value, None, name(value)
        elif value == "linear":
            bh, mu_r, label = None, float(vals.get(f"{part}_mu_r", 4000.0)), "linear μr"
        elif value == "custom":
            bh = lamination(vals | {f"{part}_steel": "custom"}, part)[0]
            mu_r, label = None, f"custom: {name(bh)}"
        else:
            bh, mu_r, label = laminations()[grade_key(value)].bh, None, name(value)
        panel.set_preview(f"{part.capitalize()} → {label}", *bh_curve(bh, mu_r))

    def _update_lamination_info(self) -> None:
        for lab in self.lamination_info.values():  # (no grade text under the lamination choice – the data sheet has it)
            lab.setText("")
            lab.setVisible(False)
        if hasattr(self, "bh_panel"):
            for kind in ("steel", "magnet"):
                self.bh_panel.set_current(kind, self._current_bh(kind))

    def material_values(self) -> dict:
        """Materials tab, with the calibration factors and the magnet temperature (they act on the materials)."""
        out = {}
        for form in self.material_forms.values():
            out |= form.values()
        if hasattr(self, "cal_form"):
            out |= self.cal_form.values()
        if hasattr(self, "loss_model_form"):
            out |= self.loss_model_values()
        if hasattr(self, "temp_form"):
            out["magnet_temp"] = self.temp_form.values()["magnet_temp"]
        if "magnet_seg_axial" in out and hasattr(self, "stator_forms"):  # skewed rotor: cut at the skew steps
            out["magnet_seg_axial"] = skew_magnet_segments(self.stator_form.values(), out["magnet_seg_axial"])
        return out

    def _build_calibration_tab(self) -> QWidget:
        """Factors on the material data, to match the model to measurements."""
        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel("Calibration factors on the material data, e.g. to match the model to measurements. "
                      "1 = the data of the Materials tab as they are. Saturation (B–H) and remanence factors enter the "
                      "FEMM model – a change needs a new run. Loss (iron, magnet) and resistance factors are evaluated "
                      "live from the results.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        forms, self._cal_boxes = [], []
        v.setSpacing(0)
        for title, params, shown in CALIBRATION_GROUPS:
            box, bv = look.group(title, section=True)
            box.setTitleHidden()  # (few factors: one list, the names say the part)
            form = ParamForm(params, names={"cal_bh_stator": "Stator B–H factor", "cal_bh_rotor": "Rotor B–H factor",
                                            "cal_fe_stator": "Stator factor", "cal_fe_rotor": "Rotor factor"})
            form.set_values(default_values(params))
            bv.addWidget(form)
            forms.append(form)
            self._cal_boxes.append((box, shown))
            v.addWidget(box)
        self._cal_forms = forms
        self.cal_form = MultiForm(forms, self)
        self.cal_form.changed.connect(self.on_calibration_changed)
        self.cal_info = QLabel()
        self.cal_info.setWordWrap(True)
        self.cal_info.setObjectName("hint")
        self.cal_info.setContentsMargins(0, 14, 0, 0)
        v.addWidget(self.cal_info)
        v.addStretch(1)
        return w

    def _build_frame_tab(self) -> QWidget:
        """Geometry › Thermal: the dimensions of the thermal model beyond the cross-section – housing, end caps (and
        their radial rings), bearings. Stored with the Cooling tab (project section "cooling"); its forms join the
        cooling form (:meth:`_build_cooling_tab`)."""
        from ..thermal.params import FRAME_GROUPS

        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        hint = QLabel("Dimensions of the thermal model (Analyses › Thermal) and of the 3D model beyond the cross-"
                      "section. 0 = automatic: the bearing from the shaft diameter d (D = 1.8·d, B = 0.3·d, at least "
                      "10 mm). Materials, coolants and heat transfer: Cooling tab.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        hint.setParent(w)
        hint.hide()
        self.frame_forms = []
        for title, params in FRAME_GROUPS:
            box, bv = look.group({"Housing and end caps": "Housing"}.get(title, title), "", hint.text(), section=True,
                                 first=not self.frame_forms)
            form = ParamForm(params)
            form.set_values(default_values(params))
            form.hovered.connect(lambda key: self._set_frame_highlight(hover=key))
            form.focused.connect(lambda key: self._set_frame_highlight(focus=key))
            bv.addWidget(form)
            self.frame_forms.append(form)
            v.addWidget(box)
        v.addStretch(1)
        return w

    def _build_cooling_tab(self) -> QWidget:
        """Inputs of the thermal model: cooling, housing, coolants, insulation, contacts, end space, mechanical losses,
        temperature limits. Every value is live (evaluated with the results) – only the conductivities and contacts
        of the cross-section belong to the FE cross-section of the Thermal card."""
        from ..thermal.params import COOLING_GROUPS

        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel("The thermal model (Analyses › Thermal) computes the temperatures from the losses with these "
                      "inputs. Defaults: literature values (VDI-Wärmeatlas, Staton/Boglietti) "
                      "– replace them with measured data where you have them. Housing thickness and "
                      "overhang, end caps and bearings: Geometry › Thermal.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        forms = []
        v.setSpacing(12)
        looks = {"Cooling": ("Cooling Types", "cool"), "Water jacket": ("Water Jacket", "jacket"),
                 "Housing": ("Housing", "housing"), "Oil spray": ("Oil Spray", "oil"),
                 "Shaft cooling": ("Shaft Cooling", "shaft"),
                 "Winding and insulation": ("Winding and Insulation", "winding"),
                 "Laminations and contacts": ("Laminations and Contacts", "contact"),
                 "Air gap and end space": ("Air Gap and End Space", "gap"),
                 "Mechanical losses": ("Mechanical Losses", "mech"),
                 "Temperature limits": ("Temperature Limits", "temp")}
        for title, params in COOLING_GROUPS:
            box, bv = look.group(*looks.get(title, (title, "gear")))
            form = ParamForm(params)
            form.set_values(default_values(params))
            bv.addWidget(form)
            forms.append(form)
            v.addWidget(box)
        self.cool_form = MultiForm(forms + self.frame_forms, self)
        self.cool_form.changed.connect(self.on_cooling_changed)
        self.cool_form.update_visibility(self.cool_form.values())
        v.addStretch(1)
        return w

    # ---------------------------------------------------------------- Geometry › Thermal: the axial section
    def frame_view_active(self) -> bool:
        """The Thermal sub-tab of the Geometry tab is in front: the drawing shows the axial section."""
        return hasattr(self, "frame_page") and self.geo_tabs.currentWidget() is self.frame_page

    def _on_geo_tab_changed(self, _index: int = 0) -> None:
        """Into the Thermal sub-tab: the axial section; out of it: the cross-section again (only redrawn – the machine
        and the 3D model stay)."""
        if not hasattr(self, "canvas"):
            return
        showing = getattr(self, "_frame_drawn", False)
        if self.frame_view_active():
            self._frame_drawn = True
            self.draw_frame_section()
        elif showing:
            self._frame_drawn = False
            if self.machine is not None:
                self._plot_cross_section(self.machine)
            else:
                self.schedule_update()

    def _set_frame_highlight(self, *, hover: str | None = None, focus: str | None = None) -> None:
        """The hovered (else the edited) field of the Thermal tab: its dimension is drawn emphasised."""
        if hover is not None:
            self._frame_hover = hover
            if not hover:
                self._frame_focus = ""
        if focus is not None:
            self._frame_focus = focus
        key = getattr(self, "_frame_hover", "") or getattr(self, "_frame_focus", "")
        if self.frame_view_active() and key != getattr(self, "_frame_shown", None):
            self.draw_frame_section()

    def draw_frame_section(self) -> None:
        """Draw the axial section (housing, end caps, bearings, shaft) into the cross-section axes."""
        from ..thermal.frame_section import plot_frame_section
        from ..thermal.setup import thermal_setup

        key = getattr(self, "_frame_hover", "") or getattr(self, "_frame_focus", "")
        self._frame_shown = key
        self._frame_drawn = True
        inp = self._collect_inputs()
        sig = repr({k: inp.get(k) for k in ("type_id", "stator", "rotor", "coil_span", "winding", "resistance",
                                            "excitation", "field", "materials", "femm", "cooling")})
        try:
            cached = getattr(self, "_frame_ts", None)
            ts = cached[1] if cached and cached[0] == sig else thermal_setup(inp)
            self._frame_ts = (sig, ts)
            plot_frame_section(self.ax, ts, colors=self.colors.colors, highlight=key)
        except Exception as e:  # noqa: BLE001 – a machine without a thermal model, invalid inputs: said in the view
            self._frame_ts = None
            self.ax.clear()
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.ax.text(0.5, 0.5, f"No axial section of the thermal model:\n{e}", ha="center", va="center",
                         wrap=True, transform=self.ax.transAxes, color=matplotlib.rcParams["text.color"])
        self._dim_artists = []  # (cleared with the axes)
        self._dim_epoch += 1
        self.canvas.draw_idle()

    @extensible
    def on_cooling_changed(self, *_) -> None:
        if self.frame_view_active():
            self.draw_frame_section()
        self.cool_form.update_visibility(self.cool_form.values() | {"type_id": self.type_id})
        if hasattr(self, "results_panel"):
            self.update_femm_info()  # the FE cross-section: stale when a conductivity of it changed
            self.on_loss_settings_changed()

    @extensible
    def _update_cal_visibility(self) -> None:
        self.cal_form.update_visibility(self.cal_form.values() | {"type_id": self.type_id})
        for (box, shown), form in zip(self._cal_boxes, self._cal_forms, strict=True):  # e.g. magnets for PM machines
            moved = all(k in form._hidden for k in form._params)  # (all its factors shown in the Loss Models tab)
            box.setVisible((shown is None or shown(self.type_id)) and not moved)

    # ---------------------------------------------------------------- Loss Models tab
    def _build_loss_models_tab(self) -> QWidget:
        """Every input of the loss models in one place: the iron-loss evaluation and the loss data of the
        laminations, the copper and AC winding losses, magnet, sleeve and wedge losses with their calibration
        factors. The rows of the material and calibration inputs stay owned by their forms (project files); they are
        only shown here (:func:`widgets.mirror_rows`)."""
        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel("All inputs that decide how the losses are computed. Lamination grades, the magnet, sleeve and "
                      "wedge materials are chosen in the Materials tab; their loss data and the loss calibration "
                      "factors are edited here.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        self._loss_boxes: list[tuple[QGroupBox, str | None]] = []  # (box, material group it belongs to)

        def cal_mirror(keys):
            forms = [mirror_rows(f, keys) for f in self._cal_forms]
            return [f for f in forms if f is not None]

        def group(title: str, note: str, gid: str | None) -> QVBoxLayout:
            box, bv = look.group(title, "", note, section=True, first=not self._loss_boxes)
            self._loss_boxes.append((box, gid))
            v.addWidget(box)
            return bv

        # iron losses: the evaluation, then per lamination its loss data and build factor
        bv = group("Iron Losses", "Bertotti model (hysteresis, classical eddy current, excess) of the stator and the "
                   "rotor lamination. Evaluated live for the single operating point; the efficiency map stores its "
                   "loss integrals with the evaluation and the exponent α – a change needs a new map run.", None)
        self.loss_model_form = ParamForm(IRON_MODEL_PARAMS)
        self.loss_model_form.set_values(default_values(IRON_MODEL_PARAMS))
        self.loss_model_form.update_visibility(self.loss_model_form.values())
        self.loss_model_form.changed.connect(self.on_loss_model_changed)
        bv.addWidget(self.loss_model_form)
        self.iron_loss_info: dict[str, QLabel] = {}
        for part in LAMINATION_PARTS:
            keys = [f"{part}_{k}" for k in ("loss_model", "thickness", "conductivity", "density", "p_ref", "b_ref",
                                            "f_ref", "alpha", "k_e")]
            names = {f"{part}_loss_model": f"{part.capitalize()} loss model"}
            form0 = None
            for form in [mirror_rows(self.material_forms[f"{part}_lamination"], keys, names),
                         *cal_mirror([f"cal_fe_{part}"])]:
                if form is not None:
                    bv.addWidget(form)
                    form0 = form if form0 is None else form0
            info = QLabel(w)  # (the data of the steel: tooltip of its loss model)
            info.hide()
            info._form = form0
            self.iron_loss_info[part] = info
        # copper: the resistance and the AC winding losses (built with the Windings tab), with their factors
        for box, keys in ((self._resistance_box, ("cal_rs", "cal_rf")), (self._ac_box, ("cal_ac",))):
            for form in cal_mirror(keys):
                box.layout().addWidget(form)
            v.addWidget(box)
            self._loss_boxes.append((box, None))
        for gid, title, note, cal in (
                ("magnets", "Magnet Losses", ("Eddy currents in the magnets (resistance limited, 2D with end "
                                              "correction); segmentation across the width and along the stack."),
                 "cal_pm"),
                ("rotor_sleeve", "Sleeve Losses", ("Eddy currents in the rotor sleeve (one closed ring). The "
                                                   "conductivity is that of the sleeve material (own data: "
                                                   "Materials tab)."), "cal_sl"),
                ("rotor_wedges", "Wedge Losses", "Eddy currents in metallic rotor wedges and pole separators.",
                 "cal_wd")):
            bv = group(title, note, gid)
            for form in [mirror_rows(self.material_forms[gid], LOSS_MATERIAL_KEYS[gid]) if gid in
                         self.material_forms else None, *cal_mirror([cal])]:
                if form is not None:
                    bv.addWidget(form)
        # mechanical losses: a loss over the speed, off by default
        bv = group("Mechanical Losses", "Bearing friction and windage, P(n) over the speed – added live to the total "
                   "losses of the single operating point and of the efficiency map (no new run). Off by default.", None)
        self._fw_box = bv.parentWidget()
        self._fw_table: list[list[float]] = []  # the loss curve (speed [rpm], loss [W])
        self.friction_form = ParamForm(FRICTION_PARAMS)
        self.friction_form.set_values(default_values(FRICTION_PARAMS))
        self.friction_form.update_visibility(self.friction_form.values())
        self.friction_form.changed.connect(self.on_friction_changed)
        self.fw_curve_button = QPushButton("Edit Loss Curve…")
        self.fw_curve_button.setToolTip("The table of speed and loss; it starts with the estimate from the geometry.")
        self.fw_curve_button.clicked.connect(self.edit_friction_curve)
        self.friction_form.add_extra_row("fw_curve", "Loss curve", self.fw_curve_button, index=1)
        bv.addWidget(self.friction_form)
        self.friction_info = QLabel()
        self.friction_info.setWordWrap(True)
        self.friction_info.setObjectName("small")
        bv.addWidget(self.friction_info)
        show = QPushButton("Show Mechanical Losses")
        show.setToolTip("The mechanical losses over the speed in the right panel: the estimate by its parts or the "
                        "loss curve, and the drag torque (while they are off: a preview of the estimate)")
        show.clicked.connect(self.show_friction)
        row = QHBoxLayout()
        row.addWidget(show)
        row.addStretch(1)
        bv.addLayout(row)
        note = QLabel("Not modelled: inverter losses and PWM harmonics, stray-load losses – the efficiency is "
                      "overestimated, most at high speed.")
        note.setWordWrap(True)
        note.setObjectName("small")
        v.addWidget(note)
        v.addStretch(1)
        return w

    def loss_model_values(self) -> dict:
        """The inputs of the Loss Models tab (section "losses"): iron-loss evaluation, mechanical losses and their loss
        curve ``fw_table``."""
        out = self.loss_model_form.values()
        if hasattr(self, "friction_form"):
            out |= self.friction_form.values() | {"fw_table": [list(r) for r in self._fw_table]}
        return out

    def _friction_inputs(self) -> dict:
        """What the mechanical-loss estimate takes from the geometry (:func:`core.friction_geometry`)."""
        return {"type_id": self.type_id, "stator": self.stator_form.values(), "rotor": self.rotor_form.values(),
                **({"dxf": dict(self._dxf_data)} if getattr(self, "_dxf_data", None) else {})}

    def friction_model(self, values: dict | None = None):
        """The mechanical-loss model of the current inputs (``femm.friction.FrictionModel``)."""
        return core.friction_of(self._friction_inputs(), self.material_values() if values is None else values)

    def show_friction(self) -> None:
        """Show the mechanical losses over the speed (right panel)."""
        self._fw_view_requested = True
        self._update_friction_view()
        self.main_tabs.setCurrentWidget(self.fw_view)

    def _update_friction_view(self) -> None:
        """The view of the mechanical losses: shown while they are on (or asked for), drawn when visible."""
        view = getattr(self, "fw_view", None)
        if view is None or not hasattr(self, "friction_form"):
            return
        on = self.friction_form.values()["fw_model"] != "off"
        index = self.main_tabs.indexOf(view)
        self.main_tabs.setTabVisible(index, on or getattr(self, "_fw_view_requested", False))
        if not self.main_tabs.isTabVisible(index):
            return
        try:
            a = self.analysis_values()
            est = core.friction_of(self._friction_inputs(), self.material_values() | {"fw_model": "estimate"})
            view.set_data(self.friction_model(), est, float(a["n_max"]), float(a.get("speed_rpm", 0.0)))
        except Exception as e:  # noqa: BLE001 – an incomplete geometry: the panel says it
            view.info.show_error(f"{e}")

    def _update_friction_info(self) -> None:
        if not hasattr(self, "friction_form"):
            return
        self._update_friction_view()
        method = self.friction_form.values()["fw_model"]
        self.friction_form.set_extra_visible("fw_curve", method == "table")
        try:
            text = friction_text(self.friction_model(), float(self.analysis_values()["n_max"]))
        except Exception as e:  # noqa: BLE001 – an incomplete geometry: the inputs say it
            text = f"{e}"
        self.friction_info.setText(text)

    def on_friction_changed(self, *_) -> None:
        """Mechanical losses: live for the single operating point and the efficiency map."""
        self.friction_form.update_visibility(self.friction_form.values())
        if self.friction_form.values()["fw_model"] == "table" and not self._fw_table:  # start with the estimate
            est = core.friction_of(self._friction_inputs(), self.material_values() | {"fw_model": "estimate"})
            if est.active:
                self._fw_table = est.curve(float(self.analysis_values()["n_max"]), 11)
        self._update_friction_info()
        self.update_femm_info()
        self.on_loss_settings_changed()

    def edit_friction_curve(self) -> None:
        """The loss curve of the mechanical losses in its editor."""
        est = core.friction_of(self._friction_inputs(), self.material_values() | {"fw_model": "estimate"})
        dlg = FrictionCurveEditor([list(r) for r in self._fw_table], est, float(self.analysis_values()["n_max"]),
                                  self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._fw_table = dlg.rows()
        self._update_friction_info()
        self.update_femm_info()
        self.on_loss_settings_changed()

    def on_loss_model_changed(self, *_) -> None:
        """The iron-loss evaluation: live for the single operating point, the efficiency map is re-run."""
        self.loss_model_form.update_visibility(self.loss_model_form.values())
        self.update_femm_info()
        self.on_loss_settings_changed()

    def _update_loss_tab(self) -> None:
        """Boxes of the Loss Models tab for the components the machine has; the loss data of the laminations."""
        if not hasattr(self, "_loss_boxes"):
            return
        sleeve = hasattr(self, "rotor_form") and bool(self.rotor_form.values().get("sleeve"))
        vals = self.material_values() | {"type_id": self.type_id, "sleeve": sleeve}
        flux3d = self.extension.flux3d  # (TorqueForge 3D, axial / transverse flux: copper only)
        groups = {g.id: g for g in MATERIAL_GROUPS}
        for box, gid in self._loss_boxes:
            g = groups.get(gid)
            shown = g is None or ((g.types is None or self.type_id in g.types) and (g.shown is None or g.shown(vals)))
            if flux3d:
                shown = box is self._resistance_box
            box.setVisible(shown)
        for part, lab in getattr(self, "iron_loss_info", {}).items():
            try:
                lab.setText(self._lamination_text(part))
            except Exception:  # noqa: BLE001 – an incomplete own material: the inputs say it
                lab.setText("")
            if lab._form is not None:
                lab._form.setToolTip(f"<p>{lab.text()}</p>" if lab.text() else "")
        self._update_friction_info()

    def on_calibration_changed(self, *_) -> None:
        self._update_cal_visibility()
        self._update_cal_info()
        self._update_lamination_info()  # B–H view with the calibrated curves
        self.update_femm_info()  # magnetic factors: results discarded if they changed
        self.on_loss_settings_changed()

    def _update_cal_info(self) -> None:
        if not hasattr(self, "cal_info"):
            return
        c = self.cal_form.values()
        vis = c | {"type_id": self.type_id}
        active = [f"{title}: {p.label} = {float(c[p.key]):g}" for title, params, shown in CALIBRATION_GROUPS
                  if shown is None or shown(self.type_id) for p in params
                  if abs(float(c[p.key]) - 1.0) > 1e-12 and (p.visible is None or p.visible(vis))]
        self.cal_info.setText("No calibration active – all factors 1." if not active else
                              "<b>Active:</b><br>" + "<br>".join(active))

    def _instances(self) -> int:
        """Parallel FEMM processes: 0 = automatic, else the number set manually (FEMM tab)."""
        st = self.femm_form.values()
        return int(st["instances"]) if st.get("instances_mode") == "manual" else 0

    def femm_values(self) -> dict:
        """FEMM settings including the materials (Materials tab) and the stack length (Stator)."""
        return (self.femm_form.values() | self.material_values()
                | {"stack_length": float(self.stator_form.values().get("stack_length", 100.0))})

    def loss_values(self) -> dict:
        """Loss settings including the lamination loss data and conductors (Materials tab)."""
        return self.loss_form.values() | self.temp_form.values() | self.material_values()

    @extensible
    def _update_material_visibility(self) -> None:
        sleeve = hasattr(self, "rotor_form") and bool(self.rotor_form.values().get("sleeve"))
        vals = self.material_values() | {"type_id": self.type_id, "sleeve": sleeve}
        for g in MATERIAL_GROUPS:  # e.g. the rotor sleeve only when the rotor has one
            self.material_boxes[g.id].setVisible((g.types is None or self.type_id in g.types)
                                                 and (g.shown is None or g.shown(vals)))
            if g.id in self.material_forms:
                self.material_forms[g.id].update_visibility(vals)
        self._update_loss_tab()

    @extensible
    def on_material_changed(self, key: str = "") -> None:
        gid = next((g for g, form in self.material_forms.items() if key and key in form._params), None)
        if gid is not None:  # a grade brings its stacking factor and mechanical data, a custom one starts from the last
            self._edit(f"materials.{gid}", key)
        if key == "magnet_seg_axial":  # a skewed rotor: a multiple of the skew steps
            self._sync_magnet_segments()
        self._update_material_visibility()
        self._update_lamination_info()
        self._set_dimension(focus=key)  # keep the changed component highlighted
        self.update_femm_info()
        self.on_loss_settings_changed()


    def _keeps_results_in_front(self, view: str | None) -> bool:
        """The results are on show: a look at another step does not take them away – its view is one click
        on the tabs on the right."""
        return view != "Results" and self.main_tabs.tabText(self.main_tabs.currentIndex()) == "Results"

    def show_view_of_edit(self, view: str | None = None) -> None:
        """An input was changed while the results are on show: the view that belongs to it comes to the front –
        ``view``, else that of the input step shown (:data:`VIEW_FOR_TAB`). Any other view stays in front (the 3D
        model shows the change too). The steps without a view of their own keep the results: Analyses, Display and
        the Loss Models, whose inputs are evaluated live in the results."""
        tabs = getattr(self, "main_tabs", None)
        if tabs is None or tabs.tabText(tabs.currentIndex()) != "Results":
            return
        step = self.tabs.tabText(self.tabs.currentIndex())
        if view is None and step in ("Analyses", "Display", "Loss Models"):
            return
        shown = {tabs.tabText(i): i for i in range(tabs.count()) if tabs.isTabVisible(i)}
        names = (view, None if step == "Loss Models" else VIEW_FOR_TAB.get(step), "Cross-Section")
        i = next((shown[n] for n in names if n in shown), None)
        if i is not None:
            self._update_bh_curves(tabs.tabText(i))
            tabs.setCurrentIndex(i)

    def _update_bh_curves(self, view: str) -> None:
        """Before the view "B–H Curves" is shown: the current curves (calibration, magnet temperature)."""
        if view == "B–H Curves":
            for kind in ("steel", "magnet"):
                self.bh_panel.set_current(kind, self._current_bh(kind))

    def _on_left_tab_changed(self, index: int) -> None:
        """Show the view that belongs to the input tab (e.g. the winding layout next to the excitation)."""
        if not hasattr(self, "main_tabs"):
            return
        if self.tabs.tabText(index) == "Loss Models":  # (the estimate follows the geometry and the maximum speed)
            self._update_friction_info()
        self._show_view_of_step(VIEW_FOR_TAB.get(self.tabs.tabText(index)))

    @extensible
    def _show_view_of_step(self, view: str | None) -> None:
        if self._keeps_results_in_front(view):
            return
        names = [self.main_tabs.tabText(i) for i in range(self.main_tabs.count())]
        if view in names:
            self._update_bh_curves(view)
            self.main_tabs.setCurrentIndex(names.index(view))
