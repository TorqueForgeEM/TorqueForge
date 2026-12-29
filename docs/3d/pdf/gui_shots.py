"""Screenshots of the TorqueForge 3D window for the PDF documentation (run by make_figures.py in its own process).

    .venv/Scripts/python.exe docs/3d/pdf/gui_shots.py docs/3d/pdf/figures [--no-fem]

Opens the real main window (``torqueforge3d.gui.main_window``) on the normal Windows platform plugin – the OpenGL
view does not render with ``QT_QPA_PLATFORM=offscreen`` – sets a few inputs programmatically and saves
``window.grab()``. Every shot is independent; a failing one is reported and skipped. The window is visible on the
desktop for a few seconds (up to a few minutes with the 3D FEM shot).
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "figures")
    out.mkdir(parents=True, exist_ok=True)
    with_fem = "--no-fem" not in sys.argv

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

    def view_is_rendered() -> bool:
        """The OpenGL view shows something (not one flat colour: no GL context, locked screen, offscreen)."""
        gl = getattr(w.extension.view3d, "gl", None)
        if gl is None:
            return False
        fb = gl.grabFramebuffer()
        if fb.isNull() or fb.width() < 10:
            return False
        colours = {fb.pixel(x, y) for x in range(0, fb.width(), max(1, fb.width() // 40))
                   for y in range(0, fb.height(), max(1, fb.height() // 40))}
        return len(colours) > 8

    def shot(name: str) -> None:
        """Save the window; an existing good screenshot is kept if the 3D view did not render."""
        img = w.grab()
        if not view_is_rendered():
            raise RuntimeError(f"{name}: the OpenGL view did not render (locked screen / no GL context?) – kept the "
                               "existing file")
        path = out / name
        img.save(str(path))
        print(f"saved {path} ({img.width()}x{img.height()})")

    def set_segments(n_width: int, n_axial: int) -> None:
        for key, val in (("magnet_seg_width", n_width), ("magnet_seg_axial", n_axial)):
            for form in w.material_forms.values():
                if key in form._widgets:
                    form.set_values({key: val})
            w.on_material_changed(key)

    failures = 0
    pump(2.0)
    # 1 - the 3D view of the default machine (IPMSM single V), modelled sector
    try:
        w.set_view_3d(True)
        pump(4.0)
        shot("gui_3d_sector.png")
    except Exception:  # noqa: BLE001
        failures += 1
        traceback.print_exc()

    # 2 - full machine, 10 mm overhang, segmented magnets, translucent stator, exploded rotor
    try:
        # w.view3d_form.set_values({"rotor_overhang": 10.0, "rotor_offset": 0.0})  # overhang inputs not used for now
        set_segments(3, 4)
        w.full_toggle.setChecked(True)
        pump(1.0)
        w.extension.view3d.apply_settings({"opacity": {"stator": 0.25, "coils": 0.6, "rotor": 1.0, "magnets": 1.0},
                                 "explode": 0.0})
        w.extension.update_3d()
        pump(4.0)
        shot("gui_3d_overhang_translucent.png")
        w.extension.view3d.apply_settings({"opacity": {"stator": 0.35, "coils": 0.6, "rotor": 1.0, "magnets": 1.0},
                                 "explode": 0.75})
        pump(3.0)
        shot("gui_3d_exploded.png")
    except Exception:  # noqa: BLE001
        failures += 1
        traceback.print_exc()

    # 3 - 3D FEM run from the GUI (coarse mesh), result table and |B| on the surfaces
    if with_fem:
        try:
            w.extension.view3d.apply_settings({"opacity": {"stator": 1.0, "coils": 1.0, "rotor": 1.0, "magnets": 1.0},
                                     "explode": 0.0})
            w.full_toggle.setChecked(False)
            set_segments(1, 1)
            w.fem_form.set_values({"fem_mesh_scale": 3.0, "fem_end_space": 25.0, "fem_half": True})
            pump(2.0)
            w.solve_3d()
            t0 = time.time()
            while w._fem.busy and time.time() - t0 < 600:
                pump(1.0)
            if w._fem_result is None:
                raise RuntimeError(f"3D FEM did not finish: {w.fem_status.text()}")
            print(f"3D FEM solved in {time.time() - t0:.0f} s")
            w.extension.view3d.field_check.setChecked(True)
            t0 = time.time()
            pump(3.0)
            while (w._fem.field_pending or w._field_request is not None) and time.time() - t0 < 120:
                pump(0.5)
            pump(2.0)
            w._reveal(w.fem_results, bottom=True)
            pump(1.0)
            shot("gui_3d_fem_field.png")
        except Exception:  # noqa: BLE001
            failures += 1
            traceback.print_exc()

    w.close()
    pump(0.5)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
