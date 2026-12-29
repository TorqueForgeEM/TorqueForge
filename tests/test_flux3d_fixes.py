"""3D machine classes and the radial 3D FEM: the cross-section mesh of a turned rotor, mesh and model arguments, the
drive limits in the AFM/TFM results table, input checks of the script API, Ctrl-C of the 2.5D FEMM pool, the extras in
the project file, Open / New / Save during a run, masses and envelope, the k_H calibration (as 2D) and the window width.
No FEMM run; the meshes are 2D only (Netgen, seconds)."""

from __future__ import annotations

import math
import os
import threading
import time

import numpy as np
import pytest

from torqueforge.gui import window_common

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ----------------------------------------------------------------------------------------------- mesh of a turned rotor
@pytest.mark.parametrize("type_id, angle", [("ipmsm_v", 1.0), ("ipmsm_v", 2.0), ("ipmsm_v", 7.5),
                                            ("double_ipmsm_v", 3.0), ("spmsm_halbach", 7.5), ("synrm", 5.0),
                                            ("synrm_u", 23.0), ("synrm_salient", 17.0), ("outer_eesm", 0.7)])
def test_turned_rotor_meshes_completely(type_id, angle):
    """Rotor angles at which the cut of the sector side left a zero-length edge (a mesh fan over the neighbours, torque
    −86 %), two nodes 4e-7 mm apart (a wire that fell apart) or a bent 3-point piece made an arc (CAD face 3 % off):
    a turned corner missed at a rounding boundary (an arc and a line one spline) or a cut snapped onto a circle on one
    sector side only (no periodic partner): every region meshed with exactly its own area (checked, else MeshError)."""
    from torqueforge.api import Model
    from torqueforge3d import build_model3d
    from torqueforge3d.fem.mesh import cross_section_mesh, meshed_areas

    m = Model(type_id)
    m.set_femm(rotor_angle=angle)
    lay = build_model3d(m.femm_model(), end_space=0.0).layout
    mesh, _ = cross_section_mesh(lay)
    areas = meshed_areas(mesh, len(lay.regions2d))
    for r in lay.regions2d:
        assert areas[r.index] == pytest.approx(r.polygon.area, rel=1e-2), (r.part, r.material)


def test_incomplete_mesh_is_an_error():
    """A mesh whose triangles do not cover a region exactly (Netgen gave up, or overlaps): MeshError, no result."""
    import dataclasses

    from shapely import affinity

    from torqueforge.api import Model
    from torqueforge3d import build_model3d
    from torqueforge3d.fem.mesh import MeshError, check_cross_section, cross_section_mesh

    lay = build_model3d(Model("spmsm").femm_model(), end_space=0.0).layout
    mesh, _ = cross_section_mesh(lay)
    check_cross_section(lay, mesh)  # (complete)
    big = lay.regions2d[0]
    wrong = dataclasses.replace(big, polygon=affinity.scale(big.polygon, 1.2, 1.2, origin="centroid"))
    with pytest.raises(MeshError, match="incomplete"):
        check_cross_section(dataclasses.replace(lay, regions2d=[wrong, *lay.regions2d[1:]]), mesh)


def test_edge_cache_one_point_per_node():
    """Two regions carry a shared node 4e-7 mm apart (below the rounding of node_key, above the OCC tolerance), one of
    them also repeats a point: both faces build, with their areas."""
    from shapely.geometry import Polygon

    from torqueforge3d.layout import node_key
    from torqueforge3d.occ import EdgeCache

    a = Polygon([(0, 0), (10, 0), (10, 10), (10, 10 + 2e-8), (0, 10)])
    b = Polygon([(10, 4e-7), (20, 0), (20, 10), (10, 10)])
    corners = {node_key(p) for poly in (a, b) for p in poly.exterior.coords}
    cache = EdgeCache(corners)
    fa, fb = cache.face(a), cache.face(b)
    assert fa.mass == pytest.approx(100.0, rel=1e-6) and fb.mass == pytest.approx(100.0, rel=1e-5)
    assert len(fa.edges) == 4  # (no zero-length edge)


def test_three_points_are_no_arc():
    """Any three points lie on a circle: a bent 3-point piece is two segments unless the circle is concentric."""
    from torqueforge3d.occ import piece_edges

    assert len(piece_edges([(0.0, 0.0), (1.0, 0.3), (2.0, 0.0)])) == 2
    r = 50.0
    arc = [(r * math.cos(t), r * math.sin(t)) for t in (0.0, 0.01, 0.02)]
    assert len(piece_edges(arc)) == 1  # concentric: an arc


# --------------------------------------------------------------------------------------------- mesh and model arguments
@pytest.fixture(scope="module")
def ipm3d():
    from torqueforge.api import Model
    from torqueforge3d import build_model3d

    return build_model3d(Model("ipmsm_v").femm_model(), end_space=10.0)


@pytest.mark.parametrize("kw", [{"dz_end": 0.0}, {"dz_max": 0.0}, {"mesh_scale": 0.0}, {"mesh_scale": -1.0},
                                {"growth": 0.9}, {"maxh": float("nan")}])
def test_mesh_arguments_checked(ipm3d, kw):
    from torqueforge3d.fem.mesh import build_prism_mesh

    t0 = time.time()
    with pytest.raises(ValueError, match=next(iter(kw))):
        build_prism_mesh(ipm3d, **kw)
    assert time.time() - t0 < 5  # (dz_end = 0 looped forever)


def test_rotor_offset_beside_the_stator():
    from torqueforge.api import Model
    from torqueforge3d import build_model3d

    with pytest.raises(ValueError, match="rotor offset"):
        build_model3d(Model("spmsm").femm_model(), rotor_offset=500.0)


def test_cli_error_without_traceback(capsys):
    from torqueforge3d.__main__ import main

    assert main(["spmsm", "--solve", "--dz-end", "0"]) == 2
    assert "dz_end must be a positive number" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------- results table
def _ctx(**over) -> dict:
    rot = {"solver": "slices", "study": "rotation", "positions": 6, "torque_mean": 65.58, "torque_ripple_pp": 0.52,
           "torque_ripple_pct": 0.8, "torque_min": 65.3, "torque_max": 65.8, "psi_d": 0.0537, "psi_q": 0.0253,
           "speed": 9000.0, "current": 80.0, "i_d": 0.0, "i_q": 80.0, "emf_fundamental": 559.4,
           "emf_line_fundamental": 968.9, "positions_per_cogging_period": 1.0}
    rot |= over.pop("rot", {})
    p = {"current": 80.0, "current_max": 50.0, "gamma": 0.0, "speed": 9000.0, "u_dc": 400.0, "connection": "star",
         "N_slot": 24, "Zp": 10} | over.pop("params", {})
    return {"params": p, "pole_pairs": 10, "copper": {"R_s": 0.0572}, "summaries": {"rotation": {"slices": rot}},
            "n_max": 6000.0, "model": []} | over


def _rows(ctx):
    from torqueforge3d.report3d import all_rows

    return all_rows(ctx)


def test_limit_warnings_in_the_table():
    rows = _rows(_ctx())
    warn = [(s, v) for s, n, v, _u in rows if n == "Caution"]
    text = " ".join(v for _s, v in warn)
    assert "Î = 80 A is above the drive limit Î_max = 50 A" in text
    assert "9000 rpm is above the maximum speed n_max = 6000 rpm" in text
    assert "induced voltage alone (559 V fundamental) exceeds the voltage limit Û = 231 V" in text
    assert "phase voltage U = 5" in text  # (with R·I: the losses section)
    assert any(n.startswith("Voltage limit Û (U_dc/√3") and v == "231" for _s, n, v, _u in rows)
    assert "Only 1 rotor position per cogging period" in text and "8 positions per 60° el." in text
    # within the limits: no warning
    ok = _rows(_ctx(params={"current": 40.0, "speed": 3000.0},
                    rot={"emf_fundamental": 186.0, "speed": 3000.0, "positions_per_cogging_period": 4.0}))
    assert not [r for r in ok if r[1] == "Caution"]


def test_zero_current_and_generator_rows():
    rows = _rows(_ctx(params={"current": 0.0, "speed": 3000.0},
                      rot={"torque_mean": -0.02, "torque_min": -0.023, "torque_max": -0.020, "current": 0.0,
                           "emf_fundamental": 100.0, "speed": 3000.0, "positions_per_cogging_period": 8.0}))
    names = [n for _s, n, _v, _u in rows]
    assert "Torque ripple (pk-pk / mean)" not in names
    assert not any(n.startswith(("Efficiency", "Air-gap power")) for n in names)
    assert any("Open circuit evaluates it" in v for _s, n, v, _u in rows if n == "Note")
    gen = _rows(_ctx(params={"gamma": 180.0, "speed": 3000.0, "current": 40.0},
                     rot={"torque_mean": -35.0, "speed": 3000.0, "emf_fundamental": 100.0}))
    eff = [v for _s, n, v, _u in gen if n.startswith("Efficiency as generator")]
    p_m, p_cu = 35.0 * 3000 * math.pi / 30, 1.5 * 0.0572 * 40.0**2
    assert eff and float(eff[0]) == pytest.approx(100 * (p_m - p_cu) / p_m, rel=1e-3)


# ---------------------------------------------------------------------------------------------------- script API
def test_afm_inputs_checked():
    from torqueforge3d.afm import build_afm, default_params
    from torqueforge3d.afm.params import check

    p = default_params("sssr")
    assert check(p) == []
    for key, bad, what in [("stator_yoke", "yokless", "did you mean 'yokeless'"),
                           ("magnet", "N42", "not a grade"),
                           ("stator_steel", "M330-35A", "not a grade"),
                           ("rotor_core", "Iron", "iron"), ("g", 0.0, "below the minimum"), ("g", -1.0, "minimum"),
                           ("alpha_m", 1.5, "above the maximum"), ("h_m", 0.0, "minimum"), ("n_slices", 0, "minimum"),
                           ("Zp", 5.5, "whole number"), ("positions", 0, "minimum"), ("solver", "3D", "not one of"),
                           ("mesh3d_quality", "bogus", "not one of")]:
        err = check(p | {key: bad})
        assert err and what in " ".join(err), (key, bad, err)
        with pytest.raises(ValueError):
            build_afm(p | {key: bad})
    # a single mesh value without "custom": not silently ignored
    assert "mesh3d_quality = 'custom'" in " ".join(check(p | {"mesh3d": 2.0}))
    assert check(p | {"mesh3d": 2.0, "mesh3d_quality": "custom"}) == []


def test_afm_mesh_values_follow_the_preset():
    from torqueforge3d.afm.params import MESH3D_PRESETS, mesh3d_values

    assert mesh3d_values({"mesh3d_quality": "coarse"}) == MESH3D_PRESETS["coarse"]
    assert mesh3d_values({"mesh3d_quality": "custom", "mesh3d": 2.5})["mesh3d"] == 2.5


@pytest.mark.parametrize("args, match", [((), "Unknown parameter 'zp' – did you mean 'Zp'"),
                                         (("slices", "noload"), "Unknown study 'noload'"),
                                         (("both",), "call run_study once"), (("3D",), "Unknown solver '3D'")])
def test_run_study_refuses_typos(args, match):
    from torqueforge3d.afm import default_params
    from torqueforge3d.afm.study import run_study

    p = default_params("sssr") | ({"zp": 5} if not args else {})
    with pytest.raises(ValueError, match=match):
        run_study(p, *args)


def test_run_study_takes_the_solver_of_the_parameters():
    from torqueforge3d.afm import default_params
    from torqueforge3d.afm.study import study_args

    assert study_args(default_params("sssr") | {"solver": "hybrid"}, None, None, None) == ("hybrid", "static")


def test_hybrid_passes_the_symmetry(monkeypatch):
    from torqueforge3d.afm import default_params, study

    seen = {}

    def fake(p, solver=None, study_=None, **kw):
        seen.update(kw)
        raise RuntimeError("stop")

    monkeypatch.setattr(study, "run_study", fake)
    with pytest.raises(RuntimeError):
        study.run_hybrid(default_params("sssr"), "rotation", symmetry=False)
    assert seen["symmetry"] is False


def test_tfm_inputs_checked():
    from torqueforge3d.tfm.params import check, default_params

    p = default_params()
    for over, what in [({"core": "UI"}, "did you mean 'ui'"), ({"stator_side": "Inner"}, "'inner'"),
                       ({"p": 0}, "minimum"), ({"g": 0.0}, "minimum"), ({"z_m": 200.0}, "beyond the rotor"),
                       ({"rotor_split": 100.0}, "shorter than the rotor")]:
        assert what in " ".join(check(p | over)), over
    # Z-core: no claw checks
    z = default_params("z") | {"L_ph": 22.0}
    assert not any("claw" in e for e in check(z))
    # E-core: back chamfer and pole tips checked
    e = default_params("e")
    assert "back chamfer" in " ".join(check(e | {"c_back": 7.0}))
    assert "middle leg" in " ".join(check(e | {"b_tip": 30.0}))


def test_tfm_study_refuses_typos():
    from torqueforge3d.tfm.params import default_params
    from torqueforge3d.tfm.study import run_rotation, run_static

    with pytest.raises(ValueError, match="did you mean 'p'"):
        run_static(default_params() | {"P": 30})
    with pytest.raises(ValueError, match="whole number ≥ 3"):
        run_rotation(default_params(), positions=0)


def test_winding_warning_q_above_half():
    from torqueforge3d.afm.params import default_params, winding_warning

    assert winding_warning(default_params("sssr")) == ""
    w = winding_warning(default_params("sssr") | {"Zp": 1})
    assert "q = Q/(3·2p) = 4 > ½" in w and "k_w1 = 0.125" in w


# ---------------------------------------------------------------------------------------------------- FEMM pool
def test_femm_pool_ctrl_c(monkeypatch, tmp_path):
    """Ctrl-C reaches the caller while the jobs run (not after all of them); the sessions close, no file stays."""
    import _thread

    from torqueforge.femm import runner
    from torqueforge3d.afm.slices import FemmPool

    closed = []

    class Session:
        def close(self):
            closed.append(self)

    monkeypatch.setattr(runner, "open_session", lambda headless=True, solver="femm": Session())
    done = []

    def job(k):
        def fn(f, fem):
            open(fem, "w").close()
            time.sleep(0.05)
            done.append(k)
        return (k, fn)

    pool = FemmPool(2, workdir=str(tmp_path))
    threading.Timer(0.3, _thread.interrupt_main).start()
    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        pool.run([job(k) for k in range(200)])
    assert time.time() - t0 < 3.0 and len(done) < 200
    assert len(closed) == 2 and not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------------------------------- masses, k_H
def test_afm_masses_and_envelope():
    from torqueforge.femm.materials import magnet_density
    from torqueforge3d.afm.cad import manifest
    from torqueforge3d.afm.geometry import build_afm, masses
    from torqueforge3d.afm.params import coil_width, default_params

    p = default_params("sssr")
    ms = masses(p)
    vol = sum(s["volume_mm3"] for s in manifest(build_afm(p, full=True), air=False)["solids"]
              if s["material"] == "Magnet")
    assert ms["Magnets"] == pytest.approx(vol * 1e-9 * magnet_density(p), rel=1e-6)
    assert set(ms) == {"Stator iron", "Rotor iron", "Magnets", "Coils (copper, with end turns)"}
    s = build_afm(p).summary()
    assert s["outer_diameter_mm"] == pytest.approx(2 * (float(p["R_o"]) + coil_width(p)))
    assert s["inner_diameter_mm"] == pytest.approx(2 * (float(p["R_i"]) - coil_width(p)))
    assert s["model_length_mm"] > s["stack_length_mm"] and "axial_length_mm" not in s


def test_afm_kh_scales_the_polarisation_only():
    """B = J(H/k_H) + μ0·H, as the radial-flux model (femm.materials.calibrated_curve)."""
    from torqueforge.femm.materials import MU0, calibrated_curve
    from torqueforge3d.afm.materials import core_spec
    from torqueforge3d.afm.params import default_params

    p = default_params("sssr")
    b1, h1 = core_spec(p, "stator")["bh"]
    b2, h2 = core_spec(p | {"cal_bh_stator": 2.0}, "stator")["bh"]
    hc, bc = calibrated_curve(h1, b1, 2.0)
    assert np.allclose(h2, hc) and np.allclose(b2, bc)
    assert (b2[-1] - b2[-2]) / (h2[-1] - h2[-2]) == pytest.approx((b1[-1] - b1[-2]) / (h1[-1] - h1[-2]) / 2
                                                                  + MU0 / 2, rel=1e-6)


# ---------------------------------------------------------------------------------------------------- project file
def _sweep():
    from torqueforge3d.analyses3d import PointResult, angle_sweep

    class Backend:
        pole_pairs, rotor_angle = 10, 0.0

        def solve(self, pts, mode, progress=None, should_stop=None):
            out = []
            for cur, g in pts:
                i_d, i_q = -cur * math.sin(math.radians(g)), cur * math.cos(math.radians(g))
                pd, pq = 0.05 + 2e-4 * i_d, 4e-4 * i_q
                out.append(PointResult(cur, g, 1.5 * 10 * (pd * i_q - pq * i_d), pd, pq, np.array([pd, 0.0, 0.0])))
            return out

    return angle_sweep(Backend(), {"gammas": np.linspace(0.0, 90.0, 7)}, 50.0)


def test_sweep_round_trip():
    from torqueforge.project import results_from_bytes, results_to_bytes

    sw = _sweep()
    back = results_from_bytes(results_to_bytes(sw))
    assert type(back) is type(sw) and back.model.pole_pairs == 10
    assert np.array_equal(back.psi_d, sw.psi_d) and back.mtpa_at()["torque"] == sw.mtpa_at()["torque"]
    with pytest.raises(TypeError):
        results_to_bytes(threading.Lock())


# ---------------------------------------------------------------------------------------------------- GUI
@pytest.fixture(scope="module")
def win(tmp_path_factory):
    from PySide6 import QtCore, QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    ini = str(tmp_path_factory.mktemp("settings") / "tf.ini")  # never the user's registry
    orig = window_common._settings
    window_common._settings = lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    from torqueforge3d.gui import main_window

    w = main_window()
    w.confirm_unsaved = False
    yield w
    w.close()
    window_common._settings = orig


def _pe(n=6):
    from PySide6 import QtWidgets

    for _ in range(n):
        QtWidgets.QApplication.processEvents()


@pytest.mark.parametrize("cls", ["axial", "transverse"])
def test_extras_saved_and_restored(win, cls, tmp_path):
    """The flux maps, the sweep and the demagnetisation check go into the project file and come back
    current (not stale) for the same inputs."""
    from torqueforge3d.analyses3d import Extras3d

    win.extension.set_machine_class(cls)
    win.analysis_form.set_values({"run_torque_speed": True, "torque_speed_method": "fast", "run_fluxmap": False})
    _pe()
    ws = win.extension.ws
    p = ws.params()
    ws.clear_extras()
    _pe()
    win._mark_clean()
    ws.store_extras(Extras3d(angle_sweep=_sweep(), model="test model", seconds={"angle_sweep": 2.5}), p)
    assert ws.current_extras(p)[0] is not None
    assert win.is_modified()  # (results of the 3D workspace: unsaved changes)
    path = str(tmp_path / f"{cls}.tqf")
    assert win._write_project(path)
    assert not win.is_modified()
    ws.clear_extras()
    win.open_project(path)
    _pe()
    ws = win.extension.ws
    assert "angle_sweep" in ws.extras and ws.extras_models["angle_sweep"] == "test model"
    ex, stale = ws.current_extras(ws.params())
    assert ex is not None and ex.angle_sweep is not None and not stale
    assert np.allclose(ex.angle_sweep.psi_q, _sweep().psi_q)
    assert "current angle sweep done" in ws.extras_line()
    win.analysis_form.set_values({"run_torque_speed": False})
    win.extension.set_machine_class("radial")


def test_open_new_save_refused_during_a_run(win, monkeypatch, tmp_path):
    """A running AFM/TFM analysis is not stopped silently by Open or New, nor saved half."""
    from PySide6.QtWidgets import QMessageBox

    msgs = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: msgs.append(a[2])))
    win.extension.set_machine_class("axial")
    monkeypatch.setattr(type(win.extension.afm), "running", property(lambda self: True))
    win.new_project()
    win.open_project(str(tmp_path / "x.tqf"))
    assert win._write_project(str(tmp_path / "y.tqf")) is False
    assert len(msgs) == 3 and all("axial-flux analysis is running" in m for m in msgs)
    assert win.extension.machine_class == "axial" and not (tmp_path / "y.tqf").exists()
    monkeypatch.undo()
    win.extension.set_machine_class("radial")


def test_window_width_not_set_by_hidden_views(win):
    """The hidden views of the other machine classes (and the AFM/TFM field view controls) leave the window
    narrow enough for 1366×768 at 125 % (1093 px available) – with the program's font (widths depend on it)."""
    from PySide6 import QtGui, QtWidgets

    from torqueforge3d.gui import main_window

    if not os.path.isfile("C:/Windows/Fonts/segoeui.ttf"):
        pytest.skip("the Windows UI font")
    qapp = QtWidgets.QApplication.instance()
    QtGui.QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    font = qapp.font()
    qapp.setFont(QtGui.QFont("Segoe UI", 9))
    w = main_window()
    try:
        w.show()
        for cls in ("radial", "axial", "transverse", "radial"):
            w.extension.set_machine_class(cls)
            _pe()
            assert w.minimumSizeHint().width() <= 1093, cls
    finally:
        w.confirm_unsaved = False
        w.close()
        qapp.setFont(font)


def test_tfm_defaults_on_the_first_switch(win):
    """Switching an untouched session to transverse flux sets the operating point of a slow direct drive."""
    win.new_project()
    win.extension.__dict__.pop("_tfm_defaults_done", None)
    win._mark_clean()
    win.extension._on_class_switch("transverse")
    _pe()
    assert win.speed_form.values()["speed_rpm"] == pytest.approx(30.0)
    assert win.winding_form.values()["turns_per_coil"] == 50
    win.extension.set_machine_class("radial")
    win.new_project()


def test_tfm_core_switch_scales_the_axial_dimensions(win):
    """UI (L_ph 30 mm) → E-core: the legs scaled to the phase length kept, not a 2 mm coil."""
    from torqueforge3d.tfm.params import coil_box, default_params

    win.extension.set_machine_class("transverse")
    win.extension.tfm.topology_page.set_values({"core": "ui"})
    win.extension.tfm._on_topology("core")
    win.extension.tfm.topology_page.set_values({"core": "e"})
    win.extension.tfm._on_topology("core")
    _pe()
    p = win.extension.tfm.params()
    e = default_params("e")
    assert p["L_ph"] == pytest.approx(30.0)
    assert p["b_leg"] == pytest.approx(e["b_leg"] * 30.0 / e["L_ph"])
    assert coil_box(p)[1] > 4.0
    win.extension.tfm.topology_page.set_values({"core": "ui"})
    win.extension.tfm.reset()
    win.extension.set_machine_class("radial")


# ---------------------------------------------------------------------------------------------------- magnet halves
def test_magnet_cut_lengthwise_is_split_north_south():
    """A piece of a magnet that the sector edge cut along its magnetisation spans both halves: north where the
    magnetisation points, south behind it (not one colour by its centroid). A piece within
    one half (e.g. the pole-face half the rotor builder delivers) keeps one colour."""
    from types import SimpleNamespace

    from shapely.geometry import box

    from torqueforge3d.surface import _magnet_halves, _Piece

    whole = box(0.0, 0.0, 10.0, 4.0)  # magnetised along +x
    lengthwise = box(0.0, 0.0, 10.0, 1.5)  # cut by the sector edge along x
    p = _Piece(SimpleNamespace(magdir=0.0, polygon=lengthwise), lengthwise, 0.0, 1.0, whole=whole)
    halves = _magnet_halves(p)
    assert sorted(h.half for h in halves) == ["N", "S"]
    north = next(h for h in halves if h.half == "N")
    assert north.polygon.bounds[0] == pytest.approx(5.0) and north.polygon.area == pytest.approx(7.5)
    pole_face = box(5.0, 0.0, 10.0, 4.0)
    q = _Piece(SimpleNamespace(magdir=0.0, polygon=pole_face), pole_face, 0.0, 1.0, whole=whole)
    assert [h.half for h in _magnet_halves(q)] == ["N"]
    back = box(0.0, 0.0, 5.0, 4.0)
    q = _Piece(SimpleNamespace(magdir=180.0, polygon=back), back, 0.0, 1.0, whole=whole)
    assert [h.half for h in _magnet_halves(q)] == ["N"]  # (magnetised along −x: the left half is north)


def test_cli_refuses_an_axial_flux_project(tmp_path, capsys):
    """``python -m torqueforge3d --project`` refuses an AFM project instead of building the radial machine
    stored with it."""
    from torqueforge import core, project
    from torqueforge3d.__main__ import main

    path = str(tmp_path / "afm.tqf")
    project.save(path, core.default_inputs("ipmsm_v") | {"afm": {"machine_class": "axial"}})
    assert main(["--project", path]) == 2
    assert "holds an axial-flux machine" in capsys.readouterr().err


def test_afm_cli_refuses_bad_values():
    """Refused with an error: ``--set g=-1``, a typo of a key, a preset given by --set."""
    from torqueforge3d.afm.__main__ import main

    with pytest.raises(SystemExit, match="below the minimum"):
        main(["sssr", "--set", "g=-1"])
    with pytest.raises(SystemExit, match="did you mean 'Zp'"):
        main(["sssr", "--set", "zp=5"])


def test_radial_3d_library_steel_calibration_scales_only_the_polarisation():
    """k_H of a FEMM-library steel in the radial 3D FEM: the same curve as the 2D FEMM model (J scaled only)."""
    import numpy as np

    from torqueforge.femm.materials import calibrated_curve, library
    from torqueforge3d.fem.materials import material

    name = next(k for k, v in library().items() if v.nonlinear)
    m = material({"library": name, "lam_fill": 1.0, "h_scale": 1.5})
    h, b = calibrated_curve(library()[name].h, library()[name].b, 1.5)
    assert np.allclose(m.b, b) and np.allclose(m.h, h)
