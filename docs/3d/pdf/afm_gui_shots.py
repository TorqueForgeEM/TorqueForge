"""Screenshots of the axial-flux class of the TorqueForge 3D window for the PDF documentation.

    .venv/Scripts/python.exe docs/3d/pdf/afm_gui_shots.py docs/3d/pdf/figures [--no-run]

Opens the real main window on the normal Windows platform plugin (fonts and OpenGL as on the desktop), switches to
axial flux, sets a few inputs programmatically and saves ``window.grab()``:

* ``afm_gui_section.png`` – Geometry step (stator form) with the dimension of the slot width in the Cross-Section view;
* ``afm_gui_materials.png`` – Materials step (the TorqueForge tab) with the magnets highlighted;
* ``afm_gui_matrix.png`` – Pole Slot Combination Matrix of the tooth-coil windings next to the Winding view;
* ``afm_gui_results.png`` – Analyses step and the results of a 2.5D rotation and open circuit (FEMM, a few minutes;
  skipped with ``--no-run``);
* ``afm_gui_field.png`` – the field picture of that rotation between two slices.
* ``afm_gui_field3d.png`` – the 3D model coloured by the field of a 3D solve at one position, cut at the air gap
  and circumferentially (NGSolve, a minute or two).
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "figures")
    out.mkdir(parents=True, exist_ok=True)
    run = "--no-run" not in sys.argv

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    from torqueforge3d.gui import main_window

    w = main_window()
    w.resize(1600, 1000)
    w.show()

    def pump(seconds: float) -> None:
        t = time.time()
        while time.time() - t < seconds:
            app.processEvents()
            time.sleep(0.02)

    def shot(name: str) -> None:
        img = w.grab()
        img.save(str(out / name))
        print(f"saved {out / name} ({img.width()}x{img.height()})")

    def step(name: str) -> None:
        w.tabs.setCurrentIndex([w.tabs.tabText(i) for i in range(w.tabs.count())].index(name))
        pump(0.8)

    failures = 0
    pump(1.5)
    w.extension.set_machine_class("axial")
    afm = w.extension.afm
    afm.topology_page.buttons["double_rotor"].click()
    pump(1.0)
    try:
        step("Geometry")
        w.geo_tabs.setCurrentIndex(0)
        w._set_dimension(hover="b_s")
        pump(1.0)
        shot("afm_gui_section.png")
        w._set_dimension(hover="")
    except Exception:  # noqa: BLE001
        failures += 1
        traceback.print_exc()
    try:
        step("Materials")
        w._set_dimension(hover="group:magnets")
        pump(1.0)
        shot("afm_gui_materials.png")
        w._set_dimension(hover="")
    except Exception:  # noqa: BLE001
        failures += 1
        traceback.print_exc()
    try:
        step("Geometry")
        w.geo_tabs.setCurrentWidget(afm.winding_panel.matrix_page)
        w.main_tabs.setCurrentWidget(afm.winding_panel)
        pump(2.0)
        shot("afm_gui_matrix.png")
    except Exception:  # noqa: BLE001
        failures += 1
        traceback.print_exc()
    if run:
        try:
            step("Analyses")
            afm.set_params({"solver": "slices", "run_static": False, "run_rotation": True, "steps_per_60": 8,
                            "run_open_circuit": True, "oc_steps_per_60": 8})
            pump(0.5)
            w.run_femm()
            t0 = time.time()
            while afm.running and time.time() - t0 < 3600:
                pump(0.5)
            if not afm.results:
                raise RuntimeError(f"no results: {afm.results_view.status.text()}")
            i = afm.results_view.study_combo.findData("rotation")
            afm.results_view.study_combo.setCurrentIndex(i)
            pump(1.5)
            shot("afm_gui_results.png")
            rv = afm.results_view
            rv.tabs.setCurrentIndex(1)  # Field, 2.5D slices
            rv.field_group.button(0).click()
            radii = rv.field_view.result.fields["radii"]
            rv.field_view.set_radius(0.5 * (radii[1] + radii[2]))  # interpolated between two slices
            rv.field_view.position_slider.setValue(4)
            pump(1.5)
            shot("afm_gui_field.png")
            rv.tabs.setCurrentIndex(0)
        except Exception:  # noqa: BLE001
            failures += 1
            traceback.print_exc()
        try:  # the 3D model at one position (NGSolve, a minute or two)
            afm.set_params({"solver": "fem3d", "run_static": True, "run_rotation": False, "run_open_circuit": False})
            pump(0.5)
            w.run_femm()
            t0 = time.time()
            while afm.running and time.time() - t0 < 3600:
                pump(0.5)
            rv = afm.results_view
            if rv.field3d_view.result is None:
                raise RuntimeError(f"no 3D field: {rv.status.text()}")
            rv.study_combo.setCurrentIndex(rv.study_combo.findData("static"))
            rv.tabs.setCurrentIndex(1)
            rv.field_group.button(1).click()
            fv = rv.field3d_view
            fv.quantity.setCurrentIndex(fv.quantity.findData("bz"))
            fv.cut_check.setChecked(True)
            fv.invert_buttons["z"].setChecked(True)  # the upper half, cut at the first air gap
            fv.cut_checks["theta"].setChecked(True)
            pump(2.0)
            shot("afm_gui_field3d.png")
            rv.tabs.setCurrentIndex(0)
        except Exception:  # noqa: BLE001
            failures += 1
            traceback.print_exc()
    w.close()
    pump(0.5)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
