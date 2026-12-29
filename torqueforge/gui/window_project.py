"""Project files, model scripts, new / open / save and the geometry exports."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from typing import ClassVar

from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from .. import core, edition
from ..geometry import MACHINE_TYPES
from ..geometry.catalog import topology_path
from ..project import SUFFIX as PROJECT_SUFFIX
from ..project import load as load_project_file
from ..project import save as save_project_file
from ..scripting import MATLAB_SUFFIX, PYTHON_SUFFIX, SCRIPT_SUFFIXES, load_script_model, write_script
from . import window_common as common
from .extension import extensible
from .widgets import BusyDialog, ParamForm, path_length_hint, run_busy
from .window_common import (
    FULL,
    LICENSE_CONTACT,
    SCRIPTING_NOT_IN_DEMO,
    SECTOR,
    _file_stamp,
    _json_clean,
    _project_patterns,
)


class ProjectFiles:
    """Project files, model scripts, new / open / save and the geometry exports. A part of ``MainWindow``."""

    # ---------------------------------------------------------------- export
    @extensible
    def export_figure(self) -> None:
        if self.machine is None:  # (the figure would show an error, not a machine)
            QMessageBox.information(self, "Export Figure", "There is no valid geometry to export: "
                                    + (self._geometry_error or "draw the machine first."))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", f"{self.type_id}.png", "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)"
        )
        if path:
            try:
                self.figure.savefig(path, dpi=200)
            except Exception as e:  # noqa: BLE001
                QMessageBox.warning(self, "Export Figure", f"The figure could not be written:\n{e}")
                return
            self._set_status(f"Figure of the {self.machine.name} cross-section written to {path}", "ok")

    # ---------------------------------------------------------------- project files (.tqf)
    @extensible
    def _collect_inputs(self) -> dict:
        """Everything that defines the session: topology, geometry, winding, excitation, materials, settings
        of FEMM and the analyses, display options – plain data (stored as JSON in the project file)."""
        inp = self._form_inputs()
        if self._results_study() is not None and self._results_sig == self._result_signature():
            inp["done"] = dict(self._done)  # analyses whose results are stored
        return inp

    def _form_inputs(self) -> dict:
        """The inputs of the forms (:meth:`_collect_inputs` without the analyses that have results)."""
        w = self.winding_panel.layout
        return copy.deepcopy(self._extra_sections) | {  # (first: a subclass or these inputs replace them)
            "type_id": self.type_id,
            "stator": self.stator_form.values(),
            "rotor": self.rotor_form.values(),
            "coil_span": w.coil_span if w is not None else None,
            "winding": self.winding_values(),
            "resistance": self.loss_form.values(),
            "excitation": self.excitation_form.values() | self._limits("excitation"),
            "field": self.field_form.values() | self._limits("field"),
            "temperature": self.temp_form.values(),
            "materials": {gid: form.values() for gid, form in self.material_forms.items()},
            "femm": self.femm_form.values(),
            "analyses": self.analysis_form.values(),
            "operating": self.speed_form.values(),
            "calibration": self.cal_form.values(),
            "losses": self.loss_model_values(),
            "cooling": self.cool_form.values(),
            "display": {"effmap_user": self._effmap_forced,  # (the own tick while the drive-cycle losses force it)
                        "view_mode": self.view_mode.currentText(), "num_poles": self.num_poles.value(),
                        "num_slots": self.num_slots.value(), "colors": dict(self.colors.colors),
                        "checks": {k: cb.isChecked() for k, cb in self.checks.items()},
                        "rotor_periodic": bool(self.rotor_motion.currentData()),
                        "scale_with_r_out": self.scale_check.isChecked(),
                        # the chosen graphs, the load-profile plots and their "Show load profile" ticks
                        "results_view": self.results_panel.view_state()},
            "done": {},
            "load_profile": self.lp_form.values(),
        } | ({"dxf": dict(self._dxf_data)} if self._dxf_data else {}) \
          | ({"load_data": dict(self._load_data)} if self._load_data else {}) \
          | ({"waveform_data": copy.deepcopy(self._waveform_data)} if self._waveform_data else {})

    @extensible
    def _apply_inputs(self, inp: dict) -> None:
        """Restore a session from ``_collect_inputs`` data (unknown keys inside the sections are ignored, missing ones
        keep their defaults – projects of other versions open as far as possible; unknown top-level sections are
        saved again unchanged)."""
        type_id = inp.get("type_id")
        if type_id not in MACHINE_TYPES:
            raise ValueError(f"Unknown machine type '{type_id}' in the project.")
        self.results_panel.clear()
        self.session.clear_results()
        self._fit_note = "; ".join(self.session.editor.replace(inp))
        inp = self.session.inputs  # complete: every section with every value
        self._extra_sections = core.extra_sections(inp)
        self._done, self._view_key = {}, None
        self._outdated_shown, self._frozen, self._current_view = False, False, None
        self._grey_parts, self._grey_derived, self._shown_parts, self._seen_key = [], [], (), None
        self._dxf_data = dict(inp.get("dxf") or {})  # imported rotor / stator
        self.type_combo.set_type(type_id, silent=True)
        self._show_type()
        self._show_one_pole()
        self._show_edited(inp)
        p = self.params()
        self.winding_panel.set_config(p["N_slot"], 2 * p["Zp"], inp["coil_span"])
        self._effmap_forced = None  # the efficiency map as the project has it (the drive-cycle losses tick it again)
        self._effmap_check().setEnabled(True)
        for form, key in ((self.loss_form, "resistance"), (self.temp_form, "temperature"), (self.femm_form, "femm"),
                          (self.analysis_form, "analyses"), (self.ac_form, "winding"), (self.speed_form, "operating"),
                          (self.lp_form, "load_profile"), (self.cal_form, "calibration"),
                          (self.loss_model_form, "losses"), (self.friction_form, "losses"),
                          (self.cool_form, "cooling")):
            form.set_values(inp[key])
        for form in (self.ac_form, self.loss_model_form, self.friction_form):
            form.update_visibility(form.values())
        user = inp["display"].get("effmap_user")
        if user is not None and self.analysis_form.values().get("run_cycle_losses"):  # the efficiency map is forced:
            self._effmap_forced = bool(user)  # the own tick of the saved session comes back when they are off
            self._effmap_check().setEnabled(False)
            self._effmap_check().setToolTip("Ticked by the drive-cycle losses: they come from the efficiency map.")
        self._load_data = dict(inp.get("load_data") or {})
        self._update_waveform()
        self._sync_load_profile_ui()
        self._update_load_profile_info()
        self._fw_table = [[float(a), float(b)] for a, b, *_ in (inp["losses"].get("fw_table") or [])]
        self._update_friction_info()
        d = inp["display"]
        self.results_panel.set_view_state(d.get("results_view"))  # (before the stored results are shown)
        self.winding_panel.set_conductor_shape(inp["winding"]["conductor_shape"])
        with QSignalBlocker(self.view_mode), QSignalBlocker(self.num_poles), QSignalBlocker(self.num_slots):
            if d.get("view_mode") in (SECTOR, FULL):
                self.view_mode.setCurrentText(d["view_mode"])
            self._sync_view_controls()
            if not self.is_full():
                self.num_poles.setValue(int(d.get("num_poles", 1)))
                self._sync_view_controls()
                if d.get("num_slots"):
                    self.num_slots.setValue(int(d["num_slots"]))
        if d.get("colors"):
            self.colors.load(d["colors"])
        for k, on in d.get("checks", {}).items():
            if k in self.checks:
                self.checks[k].setChecked(bool(on))
        self.scale_check.setChecked(bool(d.get("scale_with_r_out", False)))
        self.rotor_motion.setCurrentIndex(0 if d.get("rotor_periodic", True) else 1)
        self._sync_full_toggle()
        self._update_material_visibility()
        self._sync_import_ui()
        self._last_geometry_key = (None, "")  # (an overlap warning names only inputs changed after this)
        self.update_geometry()
        self.update_femm_info()
        self.on_analysis_changed()
        self._update_load_profile_info()  # with the final geometry and materials (the rotor inertia: λ)

    def _opens_machine_class(self, kind: str) -> bool:
        """Whether this window shows a project of machine class ``kind`` ("radial", "axial", "transverse"): the 2D
        window the radial-flux machines only; the TorqueForge 3D window (``extension.machine_classes``) all of them."""
        return kind in self.extension.machine_classes

    TAB_HELP: ClassVar[dict[str, str]] = {"Topology": "handbuch/040_geo.html", "Geometry": "handbuch/040_geo.html",
                "Windings": "handbuch/050_wdg.html", "Materials": "handbuch/060_exc.html#sec-lam",
                "Operating Point": "handbuch/060_exc.html", "Analyses": "handbuch/200_plan.html",
                "Loss Models": "handbuch/060_exc.html#sec-lossmodels",
                "Calibration": "handbuch/060_exc.html#sec-cal", "Solver": "handbuch/070_femm.html",
                "Display": "handbuch/030_gui.html"}

    def show_documentation(self, target: str = "", param: str = "") -> None:
        from torqueforge.gui.help_viewer import show_help

        show_help(target, param)

    def context_help(self) -> None:
        """F1: the entry of the input under the mouse (else the one in focus), else the chapter of the open tab."""
        for w in (QApplication.widgetAt(QCursor.pos()), QApplication.focusWidget()):
            obj = w
            while obj is not None:
                form = obj.parentWidget()
                while form is not None and not isinstance(form, ParamForm):
                    form = form.parentWidget()
                if form is None:
                    break
                key = form._watch.get(obj)
                if key:
                    from torqueforge.gui.help_viewer import param_target

                    if param_target(key):
                        self.show_documentation(param=key)
                        return
                obj = obj.parentWidget()
        self.show_documentation(self.TAB_HELP.get(self.tabs.tabText(self.tabs.currentIndex()), ""))

    def show_about(self) -> None:
        """Program version, edition, the license texts shipped with the program and the contact."""
        from .about import show_about

        show_about(self, LICENSE_CONTACT)

    def _project_base_name(self) -> str:
        """File name (without suffix) Save as… proposes for a project without a file: the machine type (a window
        that shows other machine classes names its own, e.g. the axial-flux machine of TorqueForge 3D)."""
        return self.type_id

    def save_project(self) -> bool:
        if not self._project_path:
            return self.save_project_as()
        if self._project_type not in (None, self.type_id):  # a variant made by a topology change: not silently
            old, new = MACHINE_TYPES[self._project_type], MACHINE_TYPES[self.type_id]  # over the original
            choice = self._ask_overwrite(
                "Save Project", f"{os.path.basename(self._project_path)} holds the {old.name} "
                f"({topology_path(old.id)}); the model is now the {new.name} ({topology_path(new.id)}).\n\nSave the "
                f"{new.name} as a new project, or overwrite the {old.name} project?")
            if choice != "overwrite":
                return choice == "save_as" and self.save_project_as()
        return self._write_project(self._project_path)

    def _ask_overwrite(self, title: str, text: str) -> str:
        """Ask whether a project file is overwritten: "save_as" (the default), "overwrite" or "cancel"."""
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        save_as = box.addButton("Save As…", QMessageBox.ButtonRole.AcceptRole)
        overwrite = box.addButton("Overwrite", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save_as)
        box.setEscapeButton(cancel)
        box.exec()
        return {id(save_as): "save_as", id(overwrite): "overwrite"}.get(id(box.clickedButton()), "cancel")

    def save_project_as(self) -> bool:
        """Save under a new name: as a project (.tqf, inputs and results) or as a model script of the scripting API
        (.py Python, .m MATLAB – inputs only, the script rebuilds the model)."""
        start = self._project_path or os.path.join(str(common._settings().value("project_dir", os.path.expanduser("~"))),
                                                   f"{self._project_base_name()}{PROJECT_SUFFIX}")
        filters = {f"TorqueForge project (*{PROJECT_SUFFIX})": PROJECT_SUFFIX}
        if not edition.is_demo():  # (no scripting in the demo)
            filters |= {f"Python model script (*{PYTHON_SUFFIX})": PYTHON_SUFFIX,
                        f"MATLAB model script (*{MATLAB_SUFFIX})": MATLAB_SUFFIX}
        path, chosen = QFileDialog.getSaveFileName(self, "Save as", start, ";;".join(filters))
        if not path:
            return False
        suffix = next((s for s in (PROJECT_SUFFIX, *SCRIPT_SUFFIXES) if path.lower().endswith(s)), None)
        if suffix is None:
            suffix = filters.get(chosen, PROJECT_SUFFIX)
            path += suffix
        if suffix in SCRIPT_SUFFIXES:
            return self._write_script(path)
        return self._write_project(path)

    def _write_script(self, path: str) -> bool:
        """The session as a model script (.py / .m); the project file of the session stays as it is."""
        if edition.is_demo():
            QMessageBox.information(self, "Save as Script", SCRIPTING_NOT_IN_DEMO)
            return False
        try:
            write_script(path, self._collect_inputs())
        except Exception as e:  # noqa: BLE001 – report, keep the session
            QMessageBox.critical(self, "Save as Script", f"The script could not be written:\n{e}"
                                 + path_length_hint(path, e))
            return False
        common._settings().setValue("project_dir", os.path.dirname(path))
        kind = "MATLAB" if path.lower().endswith(MATLAB_SUFFIX) else "Python"
        self._set_status(f"{kind} model script saved: {os.path.basename(path)} (inputs – the script rebuilds the "
                         "model; results stay in the project file)", "ok")
        return True

    @extensible
    def _write_project(self, path: str) -> bool:
        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", "Wait for the running analysis (or stop it) before saving.")
            return False
        same = self._project_path is not None and os.path.normcase(os.path.abspath(path)) == os.path.normcase(
            os.path.abspath(self._project_path))
        stamp = _file_stamp(path)
        if same and self._project_stamp is not None and stamp is not None and stamp != self._project_stamp:
            # written by another window or program since this one opened / saved it: not overwritten unasked
            choice = self._ask_overwrite(
                "Save Project", f"{os.path.basename(path)} was changed on disk after this window opened or saved it "
                "(e.g. by another TorqueForge window).\n\nOverwrite it? Those changes are then lost.")
            if choice != "overwrite":
                return choice == "save_as" and self.save_project_as()
        inputs = self._collect_inputs()
        study = self._results_study() if inputs["done"] else None
        derived = self.session.derived.snapshot(study) if study is not None else None
        if study is not None:  # (Reset Settings after opening it again)
            inputs["result_inputs"] = self.session.result_inputs
        stored = dataclasses.replace(study, derived=derived) if study is not None else None

        machine_results = self._machine_results()

        def write():
            try:
                save_project_file(path, inputs, stored, machine_results)
            except TypeError:  # (a derived result that cannot be stored: left out – computed again on opening)
                if stored is None or stored.derived is None:
                    raise
                save_project_file(path, inputs, dataclasses.replace(stored, derived=None), machine_results)

        try:
            run_busy(self, f"Saving {os.path.basename(path)} …", write)
        except Exception as e:  # noqa: BLE001 – report, keep the session
            QMessageBox.critical(self, "Save Project", f"The project could not be saved:\n{e}\n\nThe file on disk "
                                 "is unchanged. Use Save as… to save it under another name or in another folder."
                                 + path_length_hint(path, e))
            return False
        self._set_project_path(path)
        self._mark_clean()
        self._set_status(f"Project saved: {os.path.basename(path)}" + (" (with results)" if study or any(machine_results.values()) else ""), "ok")
        return True

    @extensible
    def new_project(self) -> None:
        """Start over: the default machine with every input at its default value, no results, no project file."""
        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", "Stop the running analysis before starting a new model.")
            return
        if not self._ask_save_changes("starting a new model"):  # (asked only when there are unsaved changes)
            return
        self.session.close()  # (the FEMM window of the last run)
        self._forget_session()
        self._apply_inputs(core.default_inputs(self._default_type))
        self.colors.reset()
        self._project_path, self._project_type, self._project_stamp, self._script_name = None, None, None, ""
        self._reset_sim_folder()
        self.tabs.setCurrentIndex(0)
        self._mark_clean()
        self._set_status("New model with the default settings", "ok")

    @extensible
    def _machine_results(self) -> dict:
        """The results of the axial- and transverse-flux machines for the project file
        (:attr:`torqueforge.project.Project.machine_results`): this window keeps those of the project opened."""
        return self.session.machine_results

    @extensible
    def _set_machine_results(self, results: dict) -> None:
        """Take over :meth:`_machine_results` ({}: forget them)."""
        self.session.machine_results = results

    def _forget_session(self) -> None:
        """Another session comes: the results of the other machine classes, the designs and pole counts remembered for
        going back belong to the old one."""
        self._set_machine_results({})
        self.session.editor.forget()
        self.type_combo.reset_memory()

    def _restore_session(self, inputs: dict, stored, results_sig, result_inputs, machine_results: dict) -> None:
        """Back to the inputs and results (``stored``: study and done of every stored part) before a project that
        failed to open."""
        try:
            self._apply_inputs(inputs)
        except Exception:  # noqa: BLE001,S110 – the inputs of this session applied before
            pass
        self._set_machine_results(machine_results)
        if stored is not None and results_sig is not None and self._result_signature() == results_sig:
            self._set_stored(*stored, result_inputs=result_inputs)

    @extensible
    def open_project(self, path: str | None = None) -> None:
        if self._femm_worker is not None:
            QMessageBox.information(self, "FEMM is Running", "Stop the running analysis before opening a project.")
            return
        if not path:
            start = str(common._settings().value("project_dir", os.path.expanduser("~")))
            filters = (f"TorqueForge project ({_project_patterns()});;All files (*)" if edition.is_demo() else
                       f"TorqueForge project or model script ({_project_patterns()} *{PYTHON_SUFFIX});;TorqueForge "
                       f"project ({_project_patterns()});;Python model script (*{PYTHON_SUFFIX});;All files (*)")
            path, _ = QFileDialog.getOpenFileName(self, "Open Project", start, filters)
            if not path:
                return
        if path.lower().endswith(PYTHON_SUFFIX):
            self.open_script(path)
            return
        try:  # an axial- / transverse-flux machine of TorqueForge 3D: not shown as the radial machine stored with it
            kind = core.machine_class(load_project_file(path, with_results=False).inputs)
        except Exception:  # noqa: BLE001 – unreadable: reported below
            kind = "radial"
        if not self._opens_machine_class(kind):
            article = "an" if kind == "axial" else "a"
            QMessageBox.information(
                self, "Open Project", f"{os.path.basename(path)} holds {article} {kind}-flux machine, which this window "
                "cannot show. Open it in TorqueForge 3D (TorqueForge.bat).\n\nThe project file is not changed.")
            return
        if not self._ask_save_changes("opening a project"):  # (asked only when there are unsaved changes)
            return
        before = (self._collect_inputs(), self._stored, self._results_sig, self.session.result_inputs,
                  self._machine_results())
        busy = BusyDialog(self, f"Opening {os.path.basename(path)} …")
        try:
            notes = self._open_project_file(path, before, busy)
        finally:
            busy.close()
        if notes:
            QMessageBox.warning(self, "Open Project", "\n".join(notes))

    def _open_project_file(self, path: str, before, busy) -> list[str]:
        """Read the project ``path`` (in a thread, with the busy animation ``busy``) and apply it: the notes to
        show (an error is shown here and gives no notes)."""
        try:
            project = run_busy(self, "", lambda: load_project_file(path), dialog=busy)
            busy.set_text("Restoring the model and the results …")
            self._forget_session()
            self._apply_inputs(project.inputs)
            self._set_machine_results(project.machine_results)
        except Exception as e:  # noqa: BLE001
            self._restore_session(*before)  # (not half of the new project – Save would write it to the old file)
            busy.close()
            QMessageBox.critical(self, "Open Project", f"The project could not be opened:\n{e}"
                                 + path_length_hint(path, e))
            return []
        notes = list(project.warnings)
        study = project.results
        if study is not None:  # (parts whose settings fingerprint does not match: stale, with the notice)
            given = project.inputs.get("result_inputs")
            # (efficiency maps: seconds to half a minute – evaluated in the background)
            self._set_stored(study, dict(project.inputs.get("done", {})),
                             (f"Results restored from {os.path.basename(path)}", "ok"), maps="background",
                             result_inputs=given if isinstance(given, dict) else None)
            self.on_analysis_changed()  # the Analyses info and the done marks with the restored results
        self._reset_sim_folder()
        self._set_project_path(path)
        self._mark_clean()
        msg = f"Project opened: {os.path.basename(path)} (saved {project.saved or '?'}, TorqueForge " \
              f"{project.app_version})" + (" – with results" if study is not None or project.machine_results else "")
        geometry = self.status.text()
        invalid = getattr(self, "_status_kind", "") in ("error", "warn")  # invalid geometry (e.g. a variant built by a script): keep it shown
        if invalid:
            msg += f" – {geometry}"
        self._set_status(msg, "warn" if notes or invalid else "ok")
        return notes

    def open_script(self, path: str) -> None:
        """Load the model a Python model script builds (the script runs in import mode: its main part with the
        analyses is skipped). A script is program code – it is only run after a confirmation."""
        if edition.is_demo():  # (before the question whether the script is trusted)
            QMessageBox.information(self, "Open Model Script", SCRIPTING_NOT_IN_DEMO)
            return
        if QMessageBox.question(
                self, "Open Model Script",
                f"Opening {os.path.basename(path)} runs its Python code to build the model.\n\nOnly open scripts you "
                "trust. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        if not self._ask_save_changes("opening the script"):
            return
        geometry = self.status.text(), self.status.property("kind")
        try:
            self._set_status(f"Running {os.path.basename(path)}…", "info")
            QApplication.processEvents()
            model = load_script_model(path)
            self._forget_session()
            self._apply_inputs(model.inputs)
        except Exception as e:  # noqa: BLE001 – the script's error, shown with its location
            import traceback

            self._set_status(geometry[0], geometry[1] or "info")  # (not "Running …" any more)
            QMessageBox.critical(self, "Open Model Script", f"The script could not be run:\n{e}\n\n"
                                 + "".join(traceback.format_exception(e)[-3:]))
            return
        results = model.results
        if results is not None:  # the script ran analyses already
            self._set_stored(model._study, dict(model._done))
            self.on_analysis_changed()  # the Analyses info and the done marks with the script's results
        self._update_load_profile_info()  # (the info of the final model, not of a step of the script)
        self._project_path, self._project_type, self._project_stamp = None, None, None  # Save asks for a file
        self._reset_sim_folder()
        self._script_name = os.path.basename(path)
        common._settings().setValue("project_dir", os.path.dirname(path))
        self._mark_clean()  # (the script holds the inputs; results it solved are not in a file: unsaved)
        if results is not None:
            self._clean = (self._clean[0], None)
            self._update_modified()
        geometry = self.status.text()
        invalid = getattr(self, "_status_kind", "") in ("error", "warn")
        self._set_status(f"Model loaded from the script {os.path.basename(path)}"
                         + (f" – {geometry}" if invalid else ""), "warn" if invalid else "ok")

    def _set_project_path(self, path: str) -> None:
        """The session is bound to the project file ``path`` (as just opened / saved: its topology, its stamp)."""
        self._project_path, self._project_type, self._script_name = path, self.type_id, ""
        self._project_stamp = _file_stamp(path)
        common._settings().setValue("project_dir", os.path.dirname(path))
        self._update_title()
        self._update_sim_folder_hint()

    def _reset_sim_folder(self) -> None:
        """Another project (new, opened, from a script): the simulation model goes to its folder again."""
        if getattr(self, "sim_folder_edit", None) is not None:
            self.sim_folder_edit.clear()
            self._update_sim_folder_hint()

    @extensible
    def export_formats(self) -> list[tuple[str, callable]]:
        """The formats of Export Geometry: (label, export function)."""
        return [("JSON – polygons and FEMM seed points", self.export_json),
                ("DXF – drawing of the cross-section", self.export_dxf)]

    def export_geometry(self) -> None:
        """Export Geometry: ask for the format, then export (one format: no question)."""
        formats = self.export_formats()
        if len(formats) == 1:
            formats[0][1]()
            return
        labels = [label for label, _fn in formats]
        choice, ok = QInputDialog.getItem(self, "Export Geometry", "Format:", labels, 0, False)
        if ok and choice in labels:
            formats[labels.index(choice)][1]()

    def export_dxf(self) -> None:
        """The cross-section as shown (full machine or modelled sector) as a DXF drawing."""
        if self.machine is None:
            QMessageBox.information(self, "Export Geometry", "There is no valid geometry to export: "
                                    + (self._geometry_error or "draw the machine first."))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Geometry", f"{self.type_id}.dxf", "DXF (*.dxf)")
        if not path:
            return
        from ..dxf_export import write_dxf

        try:
            write_dxf(self.machine, path)
        except Exception as e:  # noqa: BLE001 – e.g. a file that cannot be written
            QMessageBox.warning(self, "Export Geometry", f"The DXF file could not be written:\n{e}")
            return
        shown = "full machine" if self.is_full() else "modelled sector"
        QMessageBox.information(self, "Export Successful", f"Geometry ({self.machine.name}, {shown}) written to\n"
                                f"{path}\n\nOne layer per part and region, millimetres.")

    @extensible
    def export_json(self) -> None:
        if self.machine is None:
            QMessageBox.information(self, "Export Geometry", "There is no valid geometry to export: "
                                    + (self._geometry_error or "draw the machine first."))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Geometry", f"{self.type_id}.json", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_json_clean(self.machine.to_dict()), f, indent=1)
        except Exception as e:  # noqa: BLE001 – e.g. a file that cannot be written
            QMessageBox.warning(self, "Export Geometry", f"The JSON file could not be written:\n{e}")
            return
        QMessageBox.information(self, "Export Successful", f"Geometry ({self.machine.name}) written to\n{path}")
