"""The input pages Windings, Operating Point (excitation, limits, load profile) and Solver."""

from __future__ import annotations

import math
import os
from html import escape as html_escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import core
from ..engine.checks import electrical_limit, load_profile_warnings, operating_point_warnings
from ..femm import FEMM_PARAMS, WINDING_PARAMS, default_values
from ..femm.model import FIELD_WOUND_TYPES
from ..femm.settings import (
    AC_PARAMS,
    COIL_TEMP_PARAMS,
    FIELD_EXCITATION_PARAMS,
    LIMIT_KEYS,
    OPERATING_PARAMS,
    RESISTANCE_PARAMS,
    STATOR_EXCITATION_PARAMS,
)
from ..waveform import KEYS as WAVEFORM_KEYS
from ..waveform import CurrentWaveform
from ..winding import CONNECTIONS, phase_voltage_limit
from . import look, theme
from . import window_common as common
from .extension import extensible
from .tables import info_table
from .waveform_panel import WaveformBox, WaveformEditor
from .widgets import MultiForm, ParamForm


class OperatingPages:
    """The input pages Windings, Operating Point (excitation, limits, load profile) and Solver. A part of ``MainWindow``."""

    @extensible
    def _build_windings_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        hint = QLabel("How the stator (and field) winding is built: coil span, turns per coil, parallel paths and copper "
                      "fill. The slot layout and the conductors in a slot (Slot Fill) are shown in the Winding view, "
                      "the slot/pole combination is chosen in Geometry › Pole/Slot Matrix.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        v.addWidget(hint)
        self.winding_form = ParamForm(WINDING_PARAMS)
        self.winding_form.add_extra_row(
            "coil_span", "Coil Span y", self.winding_panel.span_combo,
            help_text="Coil span in slots of the stator coils, with the fundamental winding factor k<sub>w1</sub> "
                      "(best first). The slot layout and the harmonics are shown in the Winding view; y = 1 is a "
                      "concentrated (tooth-coil) winding.")
        self.winding_form.set_values(default_values(WINDING_PARAMS))
        self.winding_form.set_int_options("parallel_paths", (1,))  # the possible ones: set with the winding
        self.winding_form.changed.connect(lambda key: key == "parallel_paths" and setattr(self, "_parallel_note", ""))
        # the conductors (round wire / hairpins): drawn in the Slot Fill view, resolved by the AC winding losses
        self.winding_form.changed.connect(lambda key: key == "conductor_shape" and self.winding_panel.set_conductor_shape(
            self.winding_form.values()["conductor_shape"]))
        self.winding_panel.shape_requested.connect(self._pick_conductor_shape)
        self.winding_form.changed.connect(self.update_femm_info)
        self.winding_form.changed.connect(lambda key: key == "conductor_shape" and self.on_ac_changed(key))
        self.winding_form.changed.connect(lambda key: key == "connection" and self._refresh_derived())
        self.winding_form.changed.connect(lambda key: key == "connection" and hasattr(self, "lp_info")
                                          and self._update_load_profile_info())
        v.addWidget(self.winding_form)
        self.winding_info = QLabel()
        self.winding_info.setWordWrap(True)
        self.winding_info.setContentsMargins(0, 0, 0, 0)
        v.addSpacing(6)
        v.addWidget(look.hairline())
        v.addWidget(self.winding_info)
        box, bv = look.group("Phase Resistance", "", "Used for the copper losses of the efficiency map and the voltage "
                             "drop of the torque–speed curve; the coil temperatures are set in the Operating Point tab.",
                             section=True)
        self.loss_form = ParamForm(RESISTANCE_PARAMS)
        self.loss_form.set_values(default_values(RESISTANCE_PARAMS))
        self.loss_form.changed.connect(self.on_loss_settings_changed)
        bv.addWidget(self.loss_form)
        self.loss_info = look.HeadValue()
        bv.addWidget(self.loss_info)
        box.add_action(self.loss_info.value)
        self._resistance_box = box  # (shown in the Loss Models tab)
        # the AC winding losses: one setting for every analysis (rotation, open circuit, efficiency map), stored with
        # the winding
        box, bv = look.group("AC Winding Losses", section=True)
        note = QLabel("Skin, proximity and circulating currents in the stator conductors, added to the DC copper "
                      "losses of every analysis that runs: rotation (Single OP), open circuit and efficiency map "
                      "(with the torque–speed losses and the drive cycle).")
        box.note = note.text()
        self.ac_form = ParamForm(AC_PARAMS)
        self.ac_form.set_values(default_values(AC_PARAMS))
        self.ac_form.update_visibility(self.ac_form.values())
        self.ac_form.changed.connect(self.on_ac_changed)
        bv.addWidget(self.ac_form)
        self._ac_box = box  # (shown in the Loss Models tab)
        v.addStretch(1)
        return w

    def _pick_conductor_shape(self, shape: str) -> None:
        """Round wire / hairpin picked in the Slot Fill view: as in the Windings tab."""
        if self.winding_form.values()["conductor_shape"] != shape:
            self.winding_form.set_values({"conductor_shape": shape})
            self.winding_form.changed.emit("conductor_shape")

    def on_ac_changed(self, key: str = "") -> None:
        """An AC setting (Windings tab): its rows, then the analyses as for a changed analysis setting (plan, done
        marks, card summaries)."""
        self.ac_form.update_visibility(self.ac_form.values())
        if hasattr(self, "analysis_form"):
            self.on_analysis_changed(key)

    def winding_values(self) -> dict:
        """The winding section: the Windings form with the AC winding losses."""
        return self.winding_form.values() | self.ac_form.values()

    def excitation_values(self) -> dict:
        """Winding and excitation values (turns & phase current: the only excitation the GUI offers) with the drive
        limits Î_max, I_f,max."""
        winding = {k: v for k, v in self.winding_form.values().items() if k != "conductor_shape"}  # (as core's: not FEMM)
        data = self._waveform_data  # the tables of the current waveform (as core.excitation_values)
        wave = {"waveform_table": tuple(tuple(float(x) for x in r) for r in data.get("table") or ()),
                "waveform_harmonics": tuple(tuple(float(x) for x in r) for r in data.get("harmonics") or ())}
        return (winding | self.excitation_form.values() | self._limits("excitation") | wave
                | self.field_form.values() | self._limits("field"))  # (the order of the input sections)

    def current_waveform(self) -> CurrentWaveform:
        """The current waveform of the single operating point (Operating Point tab)."""
        try:
            return CurrentWaveform.from_values(self.excitation_values())
        except ValueError:
            return CurrentWaveform()

    def _update_waveform(self) -> None:
        """Summary and preview of the current waveform under the excitation form."""
        if not hasattr(self, "waveform_box"):
            return
        if self.extension.flux3d:  # (TorqueForge 3D, axial / transverse flux: sinusoidal currents only)
            self.waveform_box.setVisible(False)
            return
        exc = self.excitation_values()
        self.waveform_box.show_waveform(self.current_waveform(), float(exc.get("current_peak", 0.0)),
                                        exc.get("connection", "star") == "star")

    def _edit_waveform(self) -> None:
        """The table editor of a custom waveform / of the harmonics: the edited table replaces the stored one."""
        exc = self.excitation_values()
        dlg = WaveformEditor(exc, self._waveform_data, float(exc.get("current_peak", 0.0)),
                             exc.get("connection", "star") == "star", self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._waveform_data = {k: v for k, v in ({**self._waveform_data, **dlg.data()}).items() if v}
        self.on_excitation_changed("waveform_table")

    def _limits(self, section: str) -> dict:
        """The drive limits of the input section "excitation" (Î_max) or "field" (I_f,max)."""
        keys = {"excitation": ("current_max", "current_max_drive", "J_cu_max"),
                "field": ("field_current_max", "field_current_max_drive", "J_f_cu_max", "field_current_min")}[section]
        vals = self.limits_form.values()
        return {k: vals[k] for k in keys if k in vals}

    def on_excitation_changed(self, key: str = "") -> None:
        """Phase current and current density in the conductor are coupled: only the driving one is editable, the
        other follows in ``update_femm_info`` (``_apply_current_drives``)."""
        if key == "current_waveform":  # (a table / harmonics without data: a template to start from)
            self._edit("excitation", key)
        self.update_femm_info()
        self._update_op_warning()
        if hasattr(self, "lp_info"):  # Î: the electrical limit of the load profile
            self._update_load_profile_info()
        if key in WAVEFORM_KEYS or key in ("current_peak", "J_cu", "connection", ""):
            self._update_waveform()
        if key in WAVEFORM_KEYS and hasattr(self, "analysis_form"):  # the rotation span / solutions (symmetries)
            self.on_analysis_changed(key)

    def _apply_current_drives(self) -> None:
        """Current and current density (stator, field winding): the driving one stays, the other follows from the
        conductor cross-section – also when turns, parallel paths or fill factor change. The following one is shown
        greyed; a click makes it driving."""
        areas, vals = self._conductor_areas(), self.excitation_values()
        area_of = {"excitation": int(vals["parallel_paths"]) * areas["stator"],  # copper of all parallel turns
                   "field": areas["field"]}
        core.couple_currents({"excitation": vals, "field": vals}, area_of)
        for _, drive, current, density in core.CURRENT_CHAINS:  # (the operating point and the drive limits)
            form, by_density = self._current_form(current), vals.get(drive) == "density"
            follows = current if by_density else density
            form.set_values({follows: vals[follows]})
            form.set_derived(current, by_density, "Follows from the current density and the conductor cross-section. "
                                                  "Click to make the current the driving input – the current density "
                                                  "then follows.")
            form.set_derived(density, not by_density, "Follows from the current and the conductor cross-section. Click "
                                                      "to make the current density the driving input: it then stays "
                                                      "fixed (also when the turns change) and the current follows.")

    def _current_form(self, key: str):
        """The form of a current, its density or its driver: the drive limits or the single operating point."""
        if key in LIMIT_KEYS:
            return self.limits_form
        return self.field_form if key.startswith(("field_", "J_f")) else self.excitation_form

    def _on_current_drive_requested(self, key: str) -> None:
        """A greyed current / current density was clicked: after confirmation it becomes the driving input."""
        for _, drive, current, density in core.CURRENT_CHAINS:
            if key not in (current, density):
                continue
            what, other = (("the current density", "the current") if key == density
                           else ("the current", "the current density"))
            answer = QMessageBox.question(
                self, "Driving Input",
                f"Make {what} the driving input?\n\nIt can then be edited and stays fixed when the winding changes; "
                f"{other} follows from it and is shown greyed.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Yes:
                self._current_form(drive).set_values({drive: "density" if key == density else "current"})
                self.update_femm_info()
            return

    def _set_gamma_from_sweep(self, gamma: float) -> None:
        """"Set γ to operating point" (current angle sweep): the MTPA angle becomes the current angle γ; the
        Operating Point tab is opened."""
        self.excitation_form.set_values({"angle_ref": "dq", "current_angle": gamma})  # (always from the q-axis)
        self.excitation_form.update_visibility(self.excitation_values())
        self.on_excitation_changed("current_angle")
        names = [self.tabs.tabText(i) for i in range(self.tabs.count())]
        self.tabs.setCurrentIndex(names.index("Operating Point"))

    def _update_limits_info(self, *_) -> None:
        """The note under the drive limits: the field current range of the maps of a field-wound machine with a
        minimum field current (hidden otherwise – Î_max, Ĵ_Cu,max, Û and S are in the "Details" table)."""
        if not hasattr(self, "limits_info") or not hasattr(self, "speed_form"):
            return
        exc = self.excitation_values()
        text = ""
        lo, f_max = self._field_lo(), float(exc.get("field_current_max", 0.0))
        if self.type_id in FIELD_WOUND_TYPES and lo:  # the field current range of the maps
            text += (f"The maps span i<sub>f</sub> = I<sub>f,min</sub> … I<sub>f,max</sub> = {lo * f_max:g} … "
                     f"{f_max:g} A" + (" (a negative field current weakens aiding magnets – needs a 4-quadrant field "
                                       "converter)." if lo < 0 else " (a minimum excitation kept up)."))
        self.limits_info.setText(text)
        self.limits_info.setVisible(bool(text))
        self._refresh_limits_details()  # (U_dc, n_max: the voltage and speed rows)
        self._update_op_warning()

    @extensible
    def _refresh_limits_details(self) -> None:
        """The "Details" table of the drive limits again, with the winding values of the last excitation update and
        the current U_dc / n_max."""
        args = self.__dict__.get("_limits_args")
        if args is not None:
            self._set_limits_details(*args)

    def _voltage_limit_rows(self, conn: str, i_max: float) -> list:
        """Rows "Voltage and Speed Limits" of the drive-limit details: U_dc, Û per phase, line voltage, S, n_max."""
        op = self.speed_form.values()
        u_dc = float(op.get("u_dc", 0.0))
        u_ph = phase_voltage_limit(u_dc, conn)
        u_line = u_ph * (3 ** 0.5 if conn == "star" else 1.0)
        return [
            ("DC-link voltage U<sub>dc</sub>", f"{u_dc:g}", "V"),
            (f"Voltage limit per phase Û ({dict(CONNECTIONS)[conn]})", f"{u_ph:.4g}", "V peak"),
            ("Line voltage limit (Peak / rms)", f"{u_line:.4g} / {u_line / 2 ** 0.5:.4g}", "V"),
            ("Apparent power S = 3/2·Û·Î<sub>max</sub>", f"{1.5 * u_ph * i_max / 1e3:.4g}", "kVA"),
            ("Maximum speed n<sub>max</sub>", f"{float(op.get('n_max', 0.0)):g}", "rpm"),
        ]

    def _set_limits_details(self, e, exc, a, a_cu, conn, k_line, k_cu, fes, a_fs) -> None:
        """The "Details" table of the drive limits: currents, current densities and ampere-turns at Î_max, the voltage
        limit and apparent power from U_dc, and for a field winding the values at I_f,max (and I_f,min if set)."""
        if not hasattr(self, "limits_details"):
            return
        i_max = float(exc.get("current_max", e["current_peak"]))
        j_cu = i_max / a / a_cu if a_cu > 0 else math.nan
        j_coil = j_cu * k_cu  # (homogenised over the coil side)
        rows = [("Stator at the Current Limit Î<sub>max</sub>", [
            ("Phase (Winding) Current Î<sub>max</sub> (Peak) / per Branch", f"{i_max:g} / {i_max / a:.4g}", "A"),
            ("Phase (Winding) Current (rms)", f"{i_max / 2 ** 0.5:.4g}", "A"),
            ("Line Current (Peak / rms)" + (" = √3 · phase current" if conn == "delta" else " = phase current"),
             f"{k_line * i_max:.4g} / {k_line * i_max / 2 ** 0.5:.4g}", "A"),
            ("Current density in the conductor Ĵ<sub>Cu,max</sub> (peak / rms)", f"{j_cu:.2f} / {j_cu / 2 ** 0.5:.2f}",
             "A/mm²"),
            ("Coil-Side Current Density Ĵ<sub>max</sub> (Homogenised, Peak)", f"{j_coil:.2f}", "A/mm²"),
            ("Ampere-Turns per Coil Side (Peak)", f"{j_coil * e['coil_side_area_mm2']:.0f}", "A"),
        ]), ("Voltage and Speed Limits", self._voltage_limit_rows(conn, i_max))]
        if fes and a_fs:
            f_max = float(exc.get("field_current_max", 0.0))
            f_min = self._field_lo() * f_max
            n_f = int(exc["field_turns"])
            r_f = self._copper().get("R_f")
            field = []
            for label, i_f in (("I<sub>f,max</sub>", f_max), *((("I<sub>f,min</sub>", f_min),) if f_min else ())):
                field += [(f"Field current {label}", f"{i_f:g}", "A"),
                          *((f"Current density in the field conductor J<sub>f,Cu</sub> at {label}"
                             + (f" ({'outer' if i else 'inner'} rotor)" if len(a_fs) > 1 else ""),
                             f"{i_f / a_f:.2f}" if a_f > 0 else "–", "A/mm²") for i, a_f in a_fs),
                          (f"Ampere-Turns per Pole at {label}", f"{n_f * i_f:.0f}", "A")]
                if r_f is not None and math.isfinite(r_f):
                    field += [(f"Field voltage U<sub>f</sub> = R<sub>f</sub>·I<sub>f</sub> at {label}",
                               f"{r_f * i_f:.4g}", "V"),
                              (f"Field power P<sub>f</sub> at {label}", f"{r_f * i_f ** 2:.4g}", "W")]
            rows.append(("Field Winding at the Field Current Limits", field))
        self.limits_details.setText(info_table(rows))

    def _update_op_warning(self, *_) -> None:
        """The findings about the single operating point (``engine.checks``) under its inputs."""
        if not hasattr(self, "op_warn") or not hasattr(self, "speed_form"):
            return
        msgs = operating_point_warnings(self._form_inputs(), self._conductor_areas()["field"])
        self.op_warn.setText("\n".join(msgs))
        self.op_warn.setVisible(bool(msgs))

    @extensible
    def _conductor_areas(self) -> dict:
        """Copper cross-section of one turn [mm²] (:func:`torqueforge.core.conductor_areas`)."""
        try:
            geom = self._femm_geom()
        except (KeyError, ValueError, ZeroDivisionError):  # invalid geometry: shown elsewhere
            return {"stator": 0.0, "field": 0.0}
        return core.conductor_areas(self.type_id, geom, self.excitation_values(), self.winding_panel.layout)

    def _build_excitation_tab(self) -> QWidget:
        """Operating Point: the drive limits (Î_max, I_f,max, U_dc, n_max – used by the maps, the torque–speed envelope,
        the efficiency map, the demagnetisation check), the single operating point (speed, currents, current angle –
        rotation, single position, open circuit) with a one-line summary per winding and the full table behind
        "Details", the drive temperatures and the load profile."""
        w = QWidget()
        v = QVBoxLayout(w)

        def form_of(params, slot=None):
            form = ParamForm(params)
            form.set_values(default_values(params))
            if slot is not None:
                form.changed.connect(slot)
            return form

        def box(title: str, form, details: bool = True, parent_layout=None, sign: str = ""):
            if title:
                gb, bv = look.group(title, sign)
            else:
                gb = QWidget()
                bv = QVBoxLayout(gb)
                bv.setContentsMargins(0, 0, 0, 0)
                bv.setSpacing(2)
            bv.addWidget(form)
            target = v if parent_layout is None else parent_layout
            if not details:
                target.addWidget(gb)
                return gb, None, None
            summary = QLabel()  # one-line summary: only an error is shown here, the values are in "Details"
            summary.setWordWrap(True)
            summary.setObjectName("small")
            summary.setVisible(False)
            bv.addWidget(summary)
            info = QLabel()
            info.setWordWrap(True)
            info.setContentsMargins(2, 2, 2, 2)
            info.setVisible(False)
            toggle = look.Disclosure("Details", info)
            bv.addWidget(toggle)
            bv.addWidget(info)
            target.addWidget(gb)
            return gb, summary, info

        def heading(text: str, layout) -> QLabel:
            lab = QLabel(text)
            lab.setObjectName("groupHead")
            layout.addWidget(lab)
            return lab

        op = {p.key: p for p in OPERATING_PARAMS}
        exc_limit = tuple(p for p in STATOR_EXCITATION_PARAMS if p.key in LIMIT_KEYS)
        fld_limit = tuple(p for p in FIELD_EXCITATION_PARAMS if p.key in LIMIT_KEYS)

        # drive limits: what the inverter and the exciter can deliver, the highest speed
        v.setSpacing(12)
        limits, lv = look.group("Drive Limits", "limit")
        # (what the limits are for: the "?" of Î_max – no intro text in the box)
        self.limits_form = form_of((*exc_limit, *fld_limit), self.on_excitation_changed)
        # the field converter of a HESM sets the field current range of the maps: plan, labels and solution counts
        self.limits_form.changed.connect(  # the field current range of the maps: plan, presets, solution counts
            lambda key: key in ("field_current_min", "field_current_max") and self.on_analysis_changed(key))
        limit_speed = form_of((op["u_dc"], op["n_max"]), self.on_analysis_changed)
        limit_speed.changed.connect(self._update_limits_info)  # (Û and S follow U_dc)
        lv.addWidget(self.limits_form)
        lv.addWidget(limit_speed)
        self.limits_info = QLabel()
        self.limits_info.setWordWrap(True)
        self.limits_info.setObjectName("small")
        lv.addWidget(self.limits_info)
        # "Details": the table of the drive limits (currents, current densities and voltages at Î_max / I_f,max)
        self.limits_details = QLabel()
        self.limits_details.setWordWrap(True)
        self.limits_details.setContentsMargins(2, 2, 2, 2)
        self.limits_details.setVisible(False)
        lim_toggle = look.Disclosure("Details", self.limits_details)
        self.limits_details_toggle = lim_toggle
        lv.addWidget(lim_toggle)
        lv.addWidget(self.limits_details)
        v.addWidget(limits)

        # the single operating point: rotation, single position, open circuit
        single, sv = look.group("Single Operating Point", "point")
        # (what the single operating point is for: the "?" of the speed – no intro text in the box)
        op_speed = form_of((op["speed_rpm"],), self.on_analysis_changed)
        sv.addWidget(op_speed)
        self.speed_form = MultiForm([op_speed, limit_speed], self)  # (one form for the operating section)
        self.speed_form.changed.connect(lambda _k: self._update_friction_view())  # (its operating point, n_max)
        self.excitation_form = form_of(tuple(p for p in STATOR_EXCITATION_PARAMS if p.key not in LIMIT_KEYS),
                                       self.on_excitation_changed)
        _, self.excitation_summary, self.excitation_info = box("", self.excitation_form, parent_layout=sv)
        # the current waveform of the single operating point: summary, preview and the table editor
        self.waveform_box = WaveformBox()
        self.waveform_box.edit_requested.connect(self._edit_waveform)
        self.waveform_box.setVisible(False)
        sv.addWidget(self.waveform_box)
        self.field_box = QWidget()
        fv = QVBoxLayout(self.field_box)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(2)
        heading("Field Winding", fv)
        self.field_form = form_of(tuple(p for p in FIELD_EXCITATION_PARAMS if p.key not in LIMIT_KEYS),
                                  self.on_excitation_changed)
        _, self.field_summary, self.field_info = box("", self.field_form, parent_layout=fv)
        sv.addWidget(self.field_box)
        self.op_warn = QLabel()  # the single operating point outside the drive limits
        self.op_warn.setWordWrap(True)
        theme.set_kind(self.op_warn, "warn")
        self.op_warn.setVisible(False)
        sv.addWidget(self.op_warn)
        op_speed.changed.connect(self._update_op_warning)
        for form in (self.excitation_form, self.field_form, self.limits_form):  # (a greyed current / density)
            form.drive_requested.connect(self._on_current_drive_requested)
        v.addWidget(single)

        # the temperatures of the windings and the magnets (resistances, losses, magnet remanence)
        temps_box, tv = look.group("Temperatures", "temp")
        self.temp_form = form_of(COIL_TEMP_PARAMS, self.on_temperature_changed)
        tv.addWidget(self.temp_form)
        self.magnet_box = QWidget()  # the remanence at the magnet temperature (PM machines)
        mv = QVBoxLayout(self.magnet_box)
        mv.setContentsMargins(0, 0, 0, 0)
        self.temp_info = QLabel()
        self.temp_info.setWordWrap(True)
        self.temp_info.setObjectName("small")
        self.temp_info.hide()
        mv.addWidget(self.temp_info)
        tv.addWidget(self.magnet_box)
        v.addWidget(temps_box)

        self._build_load_profile_box(v, form_of, box)

        for form in (self.excitation_form, self.field_form, self.limits_form):  # highlight the coils edited
            self._watch_dimensions(form)
        v.addStretch(1)
        return w

    def _build_femm_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.femm_form = ParamForm(FEMM_PARAMS)
        self.femm_form.set_values(default_values(FEMM_PARAMS))
        self.femm_form.changed.connect(self.update_femm_info)
        v.addWidget(self.femm_form)
        self.femm_info = QLabel()
        self.femm_info.setWordWrap(True)
        self.femm_info.setObjectName("infoBox")
        self.femm_info.setContentsMargins(0, 0, 0, 0)
        v.addSpacing(6)
        v.addWidget(look.hairline())
        v.addWidget(self.femm_info)
        v.addStretch(1)
        return w

    # ---------------------------------------------------------------- load profile (Operating Point tab)
    def _build_load_profile_box(self, v, form_of, box) -> None:
        """Load profile: drive cycle + vehicle model, duty type or an imported profile; import / export."""
        from ..loadprofile import LOAD_PROFILE_PARAMS

        self._load_data: dict = {}  # imported drive cycle / load profile (plain data, stored in the project)
        self.lp_form = form_of(LOAD_PROFILE_PARAMS, self.on_load_profile_changed)
        self.lp_box, _, _ = box("Load Profile", self.lp_form, details=False, sign="cycle")
        lay = self.lp_box.layout()
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 2)
        self.lp_buttons = {}
        for i, (key, text, tip, slot) in enumerate((
                ("import_cycle", "Import Cycle…", ("A drive cycle from a CSV file: time [s], vehicle speed [km/h] "
                  "(a header with mph or m/s is converted)"), self.import_drive_cycle),
                ("export_cycle", "Export Cycle…", "The drive cycle shown (standard or imported) as CSV",
                 self.export_drive_cycle),
                ("import_profile", "Import Profile…", ("A load profile from a CSV file: time [s], speed [rpm], torque "
                  "[Nm]"), self.import_load_profile),
                ("export_profile", "Export Load Profile…", "The load profile of the machine (time, speed, torque) as CSV",
                 self.export_load_profile),
                ("show_profile", "Show Load Profile", ("The view Load Profile: the drive cycle (or speed and torque "
                  "over time) and the load profile as a speed–torque map with n_max and the torque and electrical "
                  "limits – it follows every input"),
                  self.show_load_profile))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            grid.addWidget(b, i // 2, i % 2)
            self.lp_buttons[key] = b
        lay.addLayout(grid)
        # the profile runs faster than the machine may: a warning of its own (also in the Show Load Profile map)
        self.lp_warn = QLabel()
        self.lp_warn.setWordWrap(True)
        theme.set_kind(self.lp_warn, "warn")
        self.lp_warn.setVisible(False)
        lay.addWidget(self.lp_warn)
        self.lp_info = QLabel()
        self.lp_info.setWordWrap(True)
        self.lp_info.setObjectName("small")
        self.lp_info.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.lp_info)
        # hovering over the drive-cycle list previews the cycle in the Load Profile view (the one in use grey)
        cycles = self.lp_form._widgets["lp_cycle"]
        cycles.highlighted.connect(lambda i, c=cycles: self._preview_cycle(c.itemData(i)))
        cycles.popup_hidden.connect(lambda: self.lp_view.clear_preview() if hasattr(self, "lp_view") else None)
        self._sync_load_profile_ui()

    def _sync_load_profile_ui(self) -> None:
        vals = self.lp_form.values()
        self.lp_form.update_visibility(vals)
        on, src = bool(vals.get("lp_on")), vals.get("lp_source", "cycle")
        for key, shown in (("import_cycle", on and src == "cycle"), ("export_cycle", on and src == "cycle"),
                           ("import_profile", on and src == "import"), ("export_profile", on),
                           ("show_profile", on)):
            self.lp_buttons[key].setVisible(shown)
        self.lp_info.setVisible(on)
        if not on:
            self.lp_warn.setVisible(False)
        self._schedule_lp_view()

    def load_profile(self):
        """The load profile of the inputs: ``(LoadProfile | None, note)``."""
        return self.session.derived.load_profile(self._form_inputs())

    def on_load_profile_changed(self, key: str = "") -> None:
        self._sync_load_profile_ui()
        self._update_load_profile_info()
        self._sync_cycle_losses_note()
        self._refresh_derived()

    def _update_load_profile_info(self) -> None:
        self.lp_warn.setVisible(False)
        if not self.lp_form.values().get("lp_on"):
            self.lp_info.setText("")
            return
        prof, note = self.load_profile()
        err = theme.current().status["error"][1]
        if prof is None:
            self.lp_info.setText(f"<span style='color:{err}'>{html_escape(note)}</span>")
            return
        lines = [html_escape(n) for n in prof.notes]
        lines.append(f"Machine: n = {prof.speed_rpm.min():.0f} … {prof.speed_rpm.max():.0f} rpm, T = {prof.torque.min():.1f} … "
                     f"{prof.torque.max():.1f} Nm, T<sub>rms</sub> = {prof.rms_torque():.1f} Nm, "
                     f"{len(prof.time)} points ({prof.duration:.0f} s)")
        s_max, t_cur = self._electrical_limit()
        if s_max > 0:
            from ..loadprofile import electrical_check

            cap = f"torque at Î_max {t_cur:.1f} Nm, then " if t_cur is not None else ""
            lines.append(f"Electrical limit: {cap}S = 3/2·Û·Î_max = {s_max / 1e3:.3g} kVA; the profile needs up to "
                         f"{electrical_check(prof, s_max, t_cur)['p_peak'] / 1e3:.3g} kW")
        warn = load_profile_warnings(self._form_inputs(), prof,
                                     getattr(getattr(self, "results_panel", None), "torque_speed", None))
        self.lp_warn.setText("\n".join(warn))
        self.lp_warn.setVisible(bool(warn))
        lines.append("Losses along it: Analyses › Drive-cycle losses.")
        self.lp_info.setText("<br>".join(lines))
        self._schedule_lp_view()

    def _lp_view_shown(self) -> bool:
        return hasattr(self, "lp_view") and self.main_tabs.currentWidget() is self.lp_view

    def _schedule_lp_view(self) -> None:
        """The Load Profile view: its tab (left of Results) as soon as the load profile (Operating Point) is ticked –
        whether or not the drive-cycle losses are analysed; redrawn (shortly) while it is shown."""
        if not hasattr(self, "lp_view") or not hasattr(self, "lp_form"):
            return
        on = bool(self.lp_form.values().get("lp_on")) and not self.extension.flux3d
        if "show_profile" in getattr(self, "lp_buttons", {}):
            self.lp_buttons["show_profile"].setEnabled(on)
        tabs = self.main_tabs
        if tabs.isTabVisible(tabs.indexOf(self.lp_view)) != on:
            if not on and tabs.currentWidget() is self.lp_view:
                tabs.setCurrentWidget(self.results_panel if self.results_panel.study is not None
                                      else tabs.widget(0))
            tabs.setTabVisible(tabs.indexOf(self.lp_view), on)
        if on and self._lp_view_shown():
            self._lp_view_timer.start()

    def _update_lp_view(self) -> None:
        if not self._lp_view_shown():
            return
        prof, note = self.load_profile()
        n_max = float(self.speed_form.values().get("n_max", 0.0)) or None
        # the torque limit: that of the efficiency map (the reference the drive-cycle losses are evaluated with),
        # else the torque–speed estimate
        limit = None
        maps = getattr(self.results_panel, "effmaps", None) or {}
        em = getattr(getattr(self.results_panel, "profile_result", None), "motor_map", None)
        em = em if em is not None else next((maps[k] for k in ("me", *maps) if k in maps), None)
        if em is not None:
            limit = (em.speed_rpm, em.envelope)
        ts = getattr(self.results_panel, "torque_speed", None)
        if limit is None and ts is not None:
            limit = (ts.speed_rpm, ts.torque)
        s_max, t_cur = self._electrical_limit()
        self.lp_view.set_profile(prof, note, n_max, limit, (s_max, t_cur) if s_max > 0 else None)

    def _preview_cycle(self, key) -> None:
        """The drive cycle under the mouse in the cycle list (while the Load Profile view is shown)."""
        if not self._lp_view_shown() or key is None:
            return
        from ..loadprofile import CYCLES, DriveCycle, read_cycle

        vals = self.lp_form.values()
        try:
            if key == "custom":
                data = self._load_data.get("cycle")
                if not data:
                    return
                cyc = DriveCycle.from_dict(data)
            else:
                cyc = read_cycle(key)
            cyc = cyc.resampled(float(vals.get("lp_dt", 1.0)), max(1, int(vals.get("lp_repeat", 1))))
        except Exception:  # noqa: BLE001 – no preview of a cycle that cannot be read
            return
        self.lp_view.set_preview(CYCLES.get(key, cyc.name), cyc.time, cyc.speed_kmh)

    def _electrical_limit(self) -> tuple[float, float | None]:
        """The electrical limit of the machine (``engine.checks``) with the torque–speed result shown."""
        return electrical_limit(self._form_inputs(),
                                getattr(getattr(self, "results_panel", None), "torque_speed", None))

    def show_load_profile(self) -> None:
        """To the view Load Profile (drive cycle and the speed–torque map)."""
        self._schedule_lp_view()
        if self.main_tabs.isTabVisible(self.main_tabs.indexOf(self.lp_view)):
            self.main_tabs.setCurrentWidget(self.lp_view)

    def _lp_dir(self) -> str:
        return str(common._settings().value("load_profile_dir", ""))

    def import_drive_cycle(self) -> None:
        from ..loadprofile import read_cycle

        path, _ = QFileDialog.getOpenFileName(self, "Import Drive Cycle", self._lp_dir(),
                                              "Drive cycle (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            cyc = read_cycle(path)
        except Exception as e:  # noqa: BLE001 – a file that cannot be read is reported
            QMessageBox.warning(self, "Import Drive Cycle", str(e))
            return
        common._settings().setValue("load_profile_dir", os.path.dirname(path))
        self._load_data["cycle"] = cyc.to_dict() | {"path": path}
        self.lp_form.set_values({"lp_on": True, "lp_source": "cycle", "lp_cycle": "custom"})
        self.on_load_profile_changed("lp_cycle")

    def export_drive_cycle(self) -> None:
        from ..loadprofile import DriveCycle, read_cycle, write_cycle

        vals = self.lp_form.values()
        try:
            cyc = (DriveCycle.from_dict(self._load_data["cycle"]) if vals.get("lp_cycle") == "custom"
                   else read_cycle(vals.get("lp_cycle", "nedc")))
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Export Drive Cycle", f"No drive cycle to export: {e}")
            return
        name = vals.get("lp_cycle", "cycle") if vals.get("lp_cycle") != "custom" else "drive_cycle"
        path, _ = QFileDialog.getSaveFileName(self, "Export Drive Cycle", os.path.join(self._lp_dir(), f"{name}.csv"),
                                              "CSV (*.csv)")
        if path:
            try:
                write_cycle(path, cyc)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Export Drive Cycle", f"The file could not be written:\n{e}")
                return
            common._settings().setValue("load_profile_dir", os.path.dirname(path))

    def import_load_profile(self) -> None:
        from ..loadprofile import read_profile

        path, _ = QFileDialog.getOpenFileName(self, "Import Load Profile", self._lp_dir(),
                                              "Load profile (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            prof = read_profile(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Import Load Profile", str(e))
            return
        common._settings().setValue("load_profile_dir", os.path.dirname(path))
        self._load_data["profile"] = prof.to_dict() | {"path": path}
        self.lp_form.set_values({"lp_on": True, "lp_source": "import"})
        self.on_load_profile_changed("lp_source")

    def export_load_profile(self) -> None:
        from ..loadprofile import write_profile

        prof, note = self.load_profile()
        if prof is None:
            QMessageBox.warning(self, "Export Load Profile", note or "No load profile.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Load Profile",
                                              os.path.join(self._lp_dir(), "load_profile.csv"), "CSV (*.csv)")
        if path:
            try:
                write_profile(path, prof)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Export Load Profile", f"The file could not be written:\n{e}")
                return
            common._settings().setValue("load_profile_dir", os.path.dirname(path))
