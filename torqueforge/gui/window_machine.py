"""Machine type, imported parts and the couplings of the geometry forms."""

from __future__ import annotations

import math
import os

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from .. import core
from ..geometry import MACHINE_TYPES, generate_machine
from ..geometry.catalog import (
    gap_chains,
    skew_magnet_segments,
    skew_offsets,
    skew_segment_step,
    topology_path,
)
from ..geometry.shapes import mround
from . import window_common as common
from .widgets import ParamForm
from .window_common import FULL, SECTOR

PATHS = "parallel_paths: "  # start of the engine's note about a lowered number of parallel branches


class MachineInputs:
    """Machine type, imported parts and the couplings of the geometry forms. A part of ``MainWindow``."""

    # ---------------------------------------------------------------- state
    @property
    def type_id(self) -> str:
        return self.type_combo.currentData()

    @property
    def rotor_form(self) -> ParamForm:
        return self.rotor_forms[self.type_id]

    @property
    def arrangement(self) -> str:
        """"inner" (inner runner), "outer" (outer runner) or "double" (double rotor)."""
        return MACHINE_TYPES[self.type_id].arrangement

    @property
    def stator_form(self) -> ParamForm:
        return self.stator_forms[self.arrangement]

    def params(self) -> dict:
        p = {**self.stator_form.values(), **self.rotor_form.values()}
        for part in ("stator", "rotor"):  # an imported part replaces the parametric one
            imp = self.imported(part)
            if imp is not None:
                p |= imp.geometry_overrides()
        return p

    def imported(self, part: str):
        """The rotor / stator imported from a DXF drawing (``torqueforge.dxf_import``), None if parametric."""
        return core.imported({"dxf": self._dxf_data}, part)

    # ---------------------------------------------------------------- DXF import
    def import_dxf(self, edit: bool = False) -> None:
        """Import DXF…: the drawing, the dialog to mark the regions, then the machine with the imported part(s)."""
        from .dxf_dialog import DxfImportDialog

        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", "Stop the running analysis before importing a drawing.")
            return
        old = [d for d in (self._dxf_data.get("rotor"), self._dxf_data.get("stator")) if d]
        path = old[0].get("source", "") if edit and old else ""
        if not path or not os.path.isfile(path):
            start = path or str(common._settings().value("dxf_dir", os.path.expanduser("~")))
            path, _ = QFileDialog.getOpenFileName(self, "Import DXF", start, "DXF drawing (*.dxf);;All files (*)")
            if not path:
                return
        common._settings().setValue("dxf_dir", os.path.dirname(path))
        # (a saved project names the drawing without its folder)
        same = [d for d in old if (src := os.path.normcase(d.get("source", "")))
                and os.path.normcase(path if os.path.dirname(src) else os.path.basename(path)) == src]
        points = [p for d in same for p in d.get("points", [])]
        from ..dxf_import import RegionPoint

        part = ("both" if len(same) == 2 else same[0]["kind"]) if same else "both"
        dlg = DxfImportDialog(path, self, part=part, points=[RegionPoint.from_dict(p) for p in points],
                              settings=same[0].get("settings") if same else None,
                              layers=same[0].get("layers") if same else None,
                              tolerance=float(same[0].get("tolerance") or 1e-3) if same else 1e-3)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.result is None:
            return
        if not self._ask_discard("Import DXF", "importing a drawing", "There are results for the current machine."
                                 "\n\nThe imported geometry discards them.\n\nImport anyway?"):
            return
        from ..dxf_import import from_dict

        result = dict(dlg.result)
        for p in ("rotor", "stator"):  # what the import was made from: for "Edit Import…"
            if result.get(p) is not None:
                made = {"settings": dlg.settings(), "layers": dlg.layer_names()}
                if dlg.tolerance != 1e-3:
                    made["tolerance"] = dlg.tolerance
                result[p] = from_dict(result[p].to_dict() | made)
        try:
            inp = core.apply_import(self._collect_inputs(), result)
            generate_machine(inp["type_id"], core.params(inp))  # builds before it is applied: no half import
            self._apply_inputs(inp)
        except Exception as e:  # noqa: BLE001 – the drawing does not fit: reported
            QMessageBox.warning(self, "Import DXF", f"The drawing could not be imported:\n{e}")
            return
        self.show_view_of_edit("Cross-Section")
        what = " and ".join(p for p in ("rotor", "stator") if result.get(p) is not None)
        geometry = self.status.text()
        self._set_status(f"{geometry} – {what} imported from {os.path.basename(path)}",
                         "ok" if getattr(self, "_status_kind", "") == "ok" else "warn")

    def remove_dxf(self, part: str) -> None:
        """Back to the parametric rotor / stator."""
        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", "Stop the running analysis first.")
            return
        if not self._ask_discard("Parametric " + part.capitalize(), "changing the geometry",
                                 f"The imported {part} is replaced by the parametric {part}; the results are "
                                 "discarded.\n\nContinue?"):
            return
        self._apply_inputs(core.remove_import(self._collect_inputs(), part))
        self.show_view_of_edit("Cross-Section")
        geometry = self.status.text()
        self._set_status(f"{geometry} – parametric {part} again" if geometry else f"Parametric {part} again",
                         "ok" if getattr(self, "_status_kind", "") == "ok" else "warn")

    def _sync_import_ui(self) -> None:
        """Imported parts: their inputs replaced by a summary, the import box of the Topology step."""
        rot, sta = self.imported("rotor"), self.imported("stator")
        self.rotor_stack.setVisible(rot is None)
        self.rotor_import_label.setVisible(rot is not None)
        self.stator_stack.setVisible(sta is None)
        self.scale_row.setVisible(sta is None)
        self.stator_import_label.setVisible(sta is not None)
        lines = []
        if rot is not None:
            det = rot.data.get("detected", {})
            roles = sorted({r for r, _, _ in rot.pieces if r != "air"})
            text = (f"<b>Rotor imported</b> from {os.path.basename(rot.source)}: {2 * rot.zp} poles"
                    f"{'' if rot.data.get('antiperiodic', True) else ' (consequent pole)'}, "
                    f"{'outside' if rot.outer else 'inside'} the stator, radius at the air gap {rot.r_gap:.3f} mm; "
                    f"regions: {', '.join(roles)}. The d-axis of pole 1 lies at half a pole pitch "
                    f"(found at {det.get('axis_deg', 0.0):.3f}° in the drawing).")
            self.rotor_import_label.setText(text + "<br><br>The rotor inputs do not apply – change the rotor in the "
                                                   "drawing and import it again (Topology › Edit Import…), or go back "
                                                   "to the parametric rotor there.")
            lines.append(text)
        if sta is not None:
            sp = sta.slot_params
            text = (f"<b>Stator imported</b> from {os.path.basename(sta.source)}: {sta.n_slot} slots open "
                    f"{'outwards' if sta.side == 'outer' else 'at the bore'}, radius at the air gap "
                    f"{sta.r_gap:.3f} mm, slot depth {sp['slot_depth']:.2f} mm, coil side {sta.coil_side_area():.1f} "
                    f"mm².")
            self.stator_import_label.setText(text + "<br><br>The stator inputs do not apply – the air gap follows "
                                                    "from the rotor radius (Rotor tab).")
            lines.append(text)
        self.dxf_info.setText("<br>".join(lines))
        self.dxf_info.setVisible(bool(lines))
        self.dxf_buttons["edit"].setVisible(bool(lines))
        self.dxf_buttons["rotor"].setVisible(rot is not None)
        self.dxf_buttons["stator"].setVisible(sta is not None)

    # ---------------------------------------------------------------- driving / derived dimensions
    def _show_gap_drives(self) -> None:
        """Grey the derived dimension of each air-gap chain (read-only; a click makes it driving)."""
        p = self.params()
        for c in gap_chains(self.type_id, p):
            gap_derived = p.get(c["drive"], "air_gap") == "rotor"
            gap_label = self.stator_form._params[c["gap"]].label.split(" [")[0]
            rotor_param = self.rotor_form._params.get(c["rotor"])
            rotor_label = rotor_param.label.split(" [")[0] if rotor_param is not None else c["rotor"]
            self.stator_form.set_derived(
                c["gap"], gap_derived, f"Derived from the stator and the rotor radius ({rotor_label}). Click to make "
                                       "the air gap the driving dimension – the rotor radius then follows.")
            if c["rotor"] in self.rotor_form._params:
                self.rotor_form.set_derived(
                    c["rotor"], not gap_derived, f"Derived: follows from the stator radius and the fixed air gap "
                                                 f"({gap_label}). Click to make it the driving dimension – the air gap "
                                                 "then follows.")

    def _on_drive_requested(self, key: str) -> None:
        """A derived field was clicked: after confirmation it becomes the driving dimension of its chain."""
        for c in gap_chains(self.type_id, self.params()):
            if key not in (c["gap"], c["rotor"]):
                continue
            to_gap = key == c["gap"]
            what, other = (("the air gap", "the rotor radius at the gap") if to_gap
                           else ("the rotor radius at the gap", "the air gap"))
            answer = QMessageBox.question(
                self, "Driving Dimension",
                f"Make {what} the driving dimension?\n\nIt can then be edited; {other} follows from it and is "
                "shown greyed.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Yes:
                self.stator_form.set_values({c["drive"]: "air_gap" if to_gap else "rotor"})
                self._edit("stator", c["drive"])
                self.schedule_update()
            return

    def is_full(self) -> bool:
        return self.view_mode.currentText() == FULL

    def load_defaults(self) -> None:
        """Default stator and rotor of the current type; sector view with one pole."""
        inp = {"type_id": self.type_id}
        core.geometry_defaults(inp)
        self._show_geometry(inp)
        self._show_one_pole()

    def _show_one_pole(self) -> None:
        with QSignalBlocker(self.view_mode), QSignalBlocker(self.num_poles):
            self.view_mode.setCurrentText(SECTOR)
            self.num_poles.setRange(1, 2 * self.stator_form.values()["Zp"])
            self.num_poles.setValue(1)
        self._sync_full_toggle()
        self._sync_view_controls()

    # ---------------------------------------------------------------- the session's inputs and the forms
    def _edit(self, section: str, *keys: str, scale: bool = False) -> None:
        """The user changed ``keys`` of ``section`` in the forms: the session takes the inputs with everything that
        follows from the change (:class:`torqueforge.engine.editing.Editor`), the forms show them."""
        inp, now = self._form_inputs(), self.session.inputs
        edited = {}
        if now["type_id"] == inp["type_id"]:
            vals, old = core.section_values(inp, section), core.section_values(now, section)
            edited = {k: vals[k] for k in keys if k in old and vals.get(k) != old[k]}
            vals.update({k: old[k] for k in edited})
        editor = self.session.editor
        notes = editor.replace(inp)
        try:
            notes += editor.edit(section, edited, scale=scale)
        except ValueError as e:  # refused: the forms go back to the inputs before
            notes.append(f"not changed: {e}")
        self._show_edited(self.session.inputs)
        self._parallel_note = next((n.removeprefix(PATHS) for n in notes if n.startswith(PATHS)), self._parallel_note)
        self._fit_note = "; ".join(n.removeprefix(PATHS) for n in notes) or self._fit_note

    def _show_edited(self, inp: dict) -> None:
        """The inputs an edit can change besides the edited one, into the forms."""
        self._show_geometry(inp)
        forms = [(self.winding_form, inp["winding"]), (self.excitation_form, inp["excitation"]),
                 (self.field_form, inp["field"]), (self.limits_form, inp["excitation"] | inp["field"])]
        forms += [(form, inp["materials"].get(gid, {})) for gid, form in self.material_forms.items()]
        for form, vals in forms:
            _show(form, vals)
        self._waveform_data = {k: [list(r) for r in v] for k, v in (inp.get("waveform_data") or {}).items()}

    def _show_geometry(self, inp: dict) -> None:
        """Stator and rotor of ``inp`` in the forms of its type."""
        _show(self.stator_form, inp["stator"])
        _show(self.rotor_form, inp["rotor"])
        p = self.params()
        self.stator_form.update_visibility(p)
        self.rotor_form.update_visibility(p)
        self._show_gap_drives()
        with QSignalBlocker(self.winding_panel):  # (the coil span follows a new combination: winding.follow_coil_span)
            self.winding_panel.set_config(p["N_slot"], 2 * p["Zp"])
        if "stator_type" in inp["stator"]:
            self.type_combo.set_stator_type(inp["stator"]["stator_type"])

    def _sync_view_controls(self) -> None:
        """Pole/slot spinners: full view shows everything; sector view matches slots to poles."""
        p = self.stator_form.values()
        zp, ns = p["Zp"], p["N_slot"]
        full = self.is_full()
        with QSignalBlocker(self.num_poles), QSignalBlocker(self.num_slots):
            self.num_poles.setRange(1, 2 * zp)
            self.num_slots.setRange(1, ns)
            if full:
                self.num_poles.setValue(2 * zp)
                self.num_slots.setValue(ns)
            else:
                self.num_slots.setValue(max(1, mround(self.num_poles.value() * ns / (2 * zp))))
            self.num_poles.setEnabled(not full)
            self.num_slots.setEnabled(not full)

    # ---------------------------------------------------------------- events
    def on_type_changed(self) -> None:
        old, new = self._shown_type, self.type_id
        if new == old:
            return
        self.type_combo.set_type(old, silent=True)
        inp = self._form_inputs()  # (the forms of the type shown so far)
        self.type_combo.set_type(new, silent=True)
        editor = self.session.editor
        editor.replace(inp)
        drop = editor.dropped_imports(new)
        if drop and (self._femm_worker is not None or QMessageBox.question(
                self, "Imported Geometry", f"The imported {' and '.join(drop)} {'is' if len(drop) == 1 else 'are'} "
                f"replaced by the parametric design of {topology_path(new)}.\n\nChange the topology?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes) \
                or not self._confirm_discard_results():
            self.type_combo.set_type(old, silent=True)  # stay with the current topology
            return
        self._fit_note = "; ".join(editor.change_type(new))
        inp = self.session.inputs
        self._dxf_data = dict(inp.get("dxf") or {})
        self._sync_import_ui()
        self._show_type()
        self._show_edited(inp)
        self._show_one_pole()
        self.show_view_of_edit("Cross-Section")
        self.update_geometry()

    def _show_type(self) -> None:
        """The forms of the selected machine type in front."""
        if self._shown_type != self.type_id:  # another topology: an overlap warning names only inputs changed after it
            self._last_geometry_key = (None, "")
        self._shown_type = self.type_id
        self._show_forms_of_type()
        self.geo_tabs.setTabText(1, MACHINE_TYPES[self.type_id].rotor_tab)
        self._on_left_tab_changed(self.tabs.currentIndex())  # the new cross-section next to the inputs
        self.geo_tabs.setCurrentIndex(1)

    def _show_forms_of_type(self) -> None:
        """Stator and rotor form of the selected machine type."""
        self.rotor_stack.setCurrentIndex(list(MACHINE_TYPES).index(self.type_id))
        self.stator_stack.setCurrentIndex(("inner", "outer", "double").index(self.arrangement))

    def _confirm_discard_results(self) -> bool:
        """Ask before a topology change throws away results (or interrupts a running FEMM study)."""
        return self._ask_discard(
            "Change machine topology?", "changing the machine topology",
            f"There are results for the current machine ({topology_path(self._shown_type)}).\n\nSwitching to "
            f"{topology_path(self.type_id)} loads its default rotor design and discards these results.\n\n"
            "Change the topology anyway?")

    def _ask_discard(self, title: str, action: str, question: str, always: bool = False) -> bool:
        """Before an input change that throws the results away: not while FEMM runs (``action`` names it), ask
        ``question`` if there are results (``always``: also without), then forget the results. True: go ahead."""
        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", f"Stop the running analysis before {action}.")
            return False
        if self._stored is None and not always:
            return True
        answer = QMessageBox.question(self, title, question,
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return False
        if self._stored is None:
            return True
        self._set_stored(None, {})
        self.session.close()  # (the FEMM window of the last run)
        return True

    def _on_stator_type_selected(self, key: str) -> None:
        """Topology › stator construction of a double-rotor machine (stored in the stator form)."""
        if "stator_type" not in self.stator_form._params:
            return
        old = self.stator_form.values()["stator_type"]
        if key != old and not self._ask_discard(
                "Change stator construction?", "changing the stator construction",
                "There are results for the current stator.\n\nA new stator construction discards these results."
                "\n\nChange the stator construction anyway?"):
            self.type_combo.set_stator_type(old)  # the buttons back on the stator in use
            return
        self.stator_form.set_values({"stator_type": key})
        self.on_stator_changed("stator_type")

    def _on_pole_pairs_changed(self, zp: int) -> None:
        """Rotor tab › pole pairs: stored in the stator form (slot/pole combination, winding)."""
        self.stator_form.set_values({"Zp": zp})
        self.on_stator_changed("Zp")

    def _on_skew_changed(self, key: str = "") -> None:
        """Skew inputs of the active-length box: the value of every stator form; the axial magnet segments follow."""
        vals = self.skew_form.values()
        for form in self.stator_forms.values():
            form.set_values(vals)
        self.skew_form.update_visibility(vals)
        if self._sync_magnet_segments():
            self.on_material_changed("magnet_seg_axial")
        self._update_skew_info()
        self.on_stator_changed(key or "skew_steps")

    def _sync_magnet_segments(self) -> bool:
        """Axial magnet segments of a skewed rotor: a multiple of the skew steps, at least their number – the spin
        box steps in multiples, an entered value is rounded to the nearest one. True if the value changed."""
        mags = self.material_forms.get("magnets") if hasattr(self, "material_forms") else None
        w = mags._widgets.get("magnet_seg_axial") if mags is not None else None
        if w is None or not hasattr(self, "stator_forms"):
            return False
        vals = self.stator_form.values()
        n = skew_segment_step(vals)
        old = int(w.value())
        seg = skew_magnet_segments(vals, old)
        w.blockSignals(True)
        w.setMinimum(n)
        w.setSingleStep(n)
        w.setValue(seg)
        w.blockSignals(False)
        w.setToolTip(f"Skewed rotor: a multiple of the {n} skew steps (the magnets are cut at the steps)"
                     if n > 1 else "")
        return seg != old

    def _show_skew_info(self, text: str) -> None:
        self.skew_info.setText(text)
        self.skew_info.setVisible(bool(text))

    def _update_skew_info(self) -> None:
        vals = self.skew_form.values() | {"N_slot": self.stator_form.values()["N_slot"],
                                          "Zp": self.stator_form.values()["Zp"]}
        offs = skew_offsets(vals)
        if not offs:
            self._show_skew_info("")
            return
        from ..femm.skew import skew_warning
        q, p2 = int(vals["N_slot"]), 2 * int(vals["Zp"])
        cog = 360.0 / math.lcm(q, p2)
        self._show_skew_info(
            f"Segments at {', '.join(f'{o:+.2f}°' for o in offs)} mech. – θ_sk = {vals['skew_angle']:g}° = "
            f"{vals['skew_angle'] / (360.0 / q):.3g} slot pitches = {vals['skew_angle'] / cog:.3g} cogging periods. "
            f"Every analysis solves {len(offs)} slices; the magnets are cut into the segments."
            + (f"\n{warn}" if (warn := skew_warning(q, p2, offs)) else ""))

    def _on_stack_length_changed(self, _key: str = "") -> None:
        """Active-length box: the value of every stator form (it stays when the arrangement changes)."""
        length = self.length_form.values()["stack_length"]
        for form in self.stator_forms.values():
            form.set_values({"stack_length": length})
        self.on_stator_changed("stack_length")

    def on_stator_changed(self, key: str) -> None:
        self._last_geometry_key = (self.stator_form, key)  # (named by an overlap warning)
        self._edit("stator", *dict.fromkeys(("N_slot", "Zp", key)),
                   scale=key == "R_out" and self.scale_check.isChecked())
        if key == "Zp":
            zp = self.params()["Zp"]
            with QSignalBlocker(self.num_poles):
                self.num_poles.setRange(1, 2 * zp)
                self.num_poles.setValue(2 * zp if self.is_full() else 1)
        if key in ("Zp", "N_slot"):
            self._sync_view_controls()
        self.show_view_of_edit("Cross-Section")
        self.schedule_update()

    def on_rotor_changed(self, key: str) -> None:
        self._last_geometry_key = (self.rotor_form, key)  # (named by an overlap warning)
        self._edit("rotor", key)
        if key == "sleeve":  # the sleeve's material group
            self._update_material_visibility()
        self.show_view_of_edit("Cross-Section")
        self.schedule_update()


def _show(form: ParamForm, values: dict) -> None:
    """Write the values that differ into ``form`` (without its ``changed``)."""
    form.set_values({k: values[k] for k, v in form.values().items() if k in values and values[k] != v})
