"""Axial- and transverse-flux sessions (``torqueforge3d.session3d``) and the machine-class registry of the engine."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from torqueforge.engine import (
    MACHINE_CLASSES,
    Cancelled,
    CancelToken,
    Failed,
    Finished,
    MachineSession,
    PartProgress,
    Progress,
    Session,
    ThreadExecutor,
    machine_types,
    new_session,
    open_session,
    session_class,
)

KINDS = ("axial", "transverse")
SMALL = {"axial": {"slots": 12, "pole_pairs": 5, "model": "fem3d", "mesh_3d_quality": "coarse", "processes_3d": 1},
         "transverse": {"mesh_3d_quality": "coarse", "processes_3d": 1}}

UI_FREE = r"""
import sys
from torqueforge.engine import new_session, open_session
import torqueforge.batch
assert not any(m.startswith("torqueforge3d") for m in sys.modules)
for kind in ("axial", "transverse"):
    s = new_session(kind)
    s.set("air_gap", 0.8)
    s.schema(); assert s.check() == []; s.machine(); s.pending(); s.metrics()
    assert open_session(s.to_dict()).get("air_gap") == 0.8
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("PySide6", "PyQt5", "PyQt6", "pyqtgraph")
             or m.startswith("torqueforge.gui") or "gui" in m.split(".")[-1] and m.startswith("torqueforge3d")
             or m.startswith("matplotlib.backends.backend_qt"))
print("BAD:" + ",".join(bad))
"""


def test_the_sessions_load_no_ui():
    out = subprocess.run([sys.executable, "-c", UI_FREE], capture_output=True, text=True, timeout=180, check=False)
    assert out.returncode == 0, out.stderr
    assert next(x for x in out.stdout.splitlines() if x.startswith("BAD:")) == "BAD:"


# ---------------------------------------------------------------------------------------------- registry
def test_registry():
    assert set(MACHINE_CLASSES) == {"radial", *KINDS}
    assert session_class("radial") is Session
    assert set(machine_types("axial")) == {"sssr", "double_rotor", "double_stator", "multistack"}
    assert {"is_ui", "os_cp"} <= set(machine_types("transverse")) and "ipmsm_v" in machine_types()
    for kind in MACHINE_CLASSES:
        s = new_session(kind)
        assert isinstance(s, MachineSession)
        assert type(open_session(s.to_dict())) is type(s) is session_class(kind)
    with pytest.raises(ValueError, match="Unknown machine class"):
        session_class("linear")
    with pytest.raises(ValueError, match="open_session"):
        session_class("axial").from_dict(new_session("transverse").to_dict())


@pytest.mark.parametrize("kind", KINDS)
def test_every_topology_starts_valid(kind):
    for t in machine_types(kind):
        s = new_session(kind, t)
        assert s.type_id == t and s.check() == [] and s.valid
    with pytest.raises(ValueError, match="Unknown"):
        new_session(kind, "nothing")


# ---------------------------------------------------------------------------------------------- inputs
@pytest.mark.parametrize("kind", KINDS)
def test_schema_describes_every_input(kind):
    s = new_session(kind)
    rows = s.schema()
    json.dumps(rows)
    names = [r["name"] for r in rows]
    assert len(names) == len(set(names)) and names == s.keys()
    for r in rows:
        assert s.get(r["name"]) == r["value"] == r["default"], r["name"]
        if r["choices"] is not None:
            assert r["value"] in [k for k, _ in r["choices"]], r["name"]
    gap = s.describe("air_gap")
    assert (gap["section"], gap["unit"], gap["minimum"]) == ("stator", "mm", 0.1)


@pytest.mark.parametrize("kind", KINDS)
def test_set_checks_and_is_all_or_nothing(kind):
    s = new_session(kind)
    heard = []
    s.subscribe(heard.append)
    assert s.set("air_gap", 0.7).get("g") == 0.7 and heard == ["inputs"]
    before = s.to_dict()
    with pytest.raises(ValueError, match="below the minimum"):
        s.update(magnet_thickness=3.0, air_gap=-1.0)
    with pytest.raises(KeyError, match="did you mean air_gap"):
        s.update({"magnet_thickness": 3.0, "air_gab": 1.0})
    with pytest.raises(ValueError, match="valid choice"):
        s.set("mesh_3d_quality", "superb")
    assert s.to_dict() == before
    s.set("phase_current", 12)
    assert s.params()["current"] == 12.0


@pytest.mark.parametrize("kind", KINDS)
def test_mesh_preset_and_its_values(kind):
    s = new_session(kind)
    normal = s.get("mesh_3d_element_size")
    s.set("mesh_3d_quality", "coarse")
    assert s.get("mesh_3d_element_size") != normal
    s.set("mesh_3d_element_size", 1.7)
    assert s.get("mesh_3d_quality") == "custom" and s.check() == []


def test_axial_parallel_paths_follow_the_winding():
    s = new_session("axial")
    with pytest.raises(ValueError, match="parallel_paths"):
        s.update(slots=12, pole_pairs=5, parallel_paths=3)
    s.update(slots=12, pole_pairs=4, parallel_paths=4)
    with pytest.warns(UserWarning, match="set to a = 2"):
        s.update(pole_pairs=5)
    assert s.get("parallel_paths") == 2 and s.check() == []


def test_transverse_core_change_and_reference_machine():
    s = new_session("transverse")
    s.load_template("os_cp")
    assert s.type_id == "os_cp" and s.params()["template"] == "os_cp"
    s.update(phase_length=20.0)
    s.set("stator_core", "td")
    assert s.get("phase_length") == 20.0 == s.get("magnet_length") and "template" not in s.params()
    assert s.check() == []


def test_check_names_the_problem():
    s = new_session("axial")
    s.update(inner_radius=120.0)
    assert s.check() and not s.valid
    with pytest.raises(ValueError, match="cannot be solved"):
        s.run("static")
    with pytest.raises(ValueError, match="cannot be built"):
        s.machine()
    with pytest.raises(ValueError, match="Unknown analyses"):
        s.run("efficiency_map")


@pytest.mark.parametrize("kind", KINDS)
def test_dict_round_trip_keeps_inputs_and_foreign_sections(kind):
    s = new_session(kind)
    s.update(air_gap=0.9, phase_current=17.0, max_phase_current=33.0, speed=250.0)
    d = json.loads(json.dumps(s.to_dict()))
    d["view3d"] = {"full": True}
    r = open_session(d)
    assert r.params() == s.params()
    assert r.to_dict()["view3d"] == {"full": True}
    c = s.copy()
    c.set("air_gap", 1.1)
    assert s.get("air_gap") == 0.9


@pytest.mark.parametrize("kind", KINDS)
def test_a_current_angle_from_phase_a_is_read_with_the_coils_of_the_machine(kind):
    d = new_session(kind).to_dict()
    d["excitation"] |= {"angle_ref": "phase_a", "phase_angle": 40.0}
    d["femm"]["rotor_angle"] = 2.0
    s = open_session(d)
    if kind == "axial":
        from torqueforge3d.afm.evaluation import gamma_from_phase

        gamma = gamma_from_phase(s.params(), 40.0)
    else:
        gamma = (40.0 - 90.0 - 2.0 * s.get("pole_pairs") + 180.0) % 360.0 - 180.0
    assert s.get("current_angle") == s.params()["gamma"] == pytest.approx(gamma)
    assert open_session(s.to_dict()).params() == s.params()


# ---------------------------------------------------------------------------------------------- the window, same inputs
@pytest.fixture(scope="module")
def win():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    widgets.QApplication.instance() or widgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    yield w
    w.close()


@pytest.mark.parametrize("kind", KINDS)
def test_window_and_session_read_the_same_machine(win, kind):
    s = new_session(kind)
    s.update(air_gap=0.9, turns_per_coil=23, phase_current=17.0, max_phase_current=33.0, speed=250.0,
             current_angle=30.0, rotor_start_angle=2.0)
    win._apply_inputs(s.to_dict())
    ws = win.extension.afm if kind == "axial" else win.extension.tfm
    assert win.extension.machine_class == kind
    assert ws.params() == s.params()
    assert open_session(win._collect_inputs()).params() == ws.params()


# ---------------------------------------------------------------------------------------------- real 3D runs
@pytest.fixture(scope="module", params=KINDS)
def solved(request):
    """A coarse single position in 3D, solved by a session; its events."""
    pytest.importorskip("ngsolve")
    s = new_session(request.param)
    s.update(SMALL[request.param])
    events = []
    s.run("static", on_event=events.append)
    return s, events


def test_run_equals_the_direct_call(solved):
    s, events = solved
    if s.machine_class == "axial":
        from torqueforge3d.afm.params import default_params
        from torqueforge3d.afm.study import run_study

        p = default_params("sssr") | {"N_slot": 12, "Zp": 5, "mesh3d_quality": "coarse", "processes3d": 1}
        p |= {k: s.params()[k] for k in ("mesh3d", "mesh3d_gap_layers", "mesh3d_dz")}
        ref = run_study(p, "fem3d", "static")
        torque, psi = float(ref.torque[0]), ref.psi[0]
    else:
        from torqueforge3d.tfm.params import default_params
        from torqueforge3d.tfm.study import run_static

        p = default_params() | {"mesh3d_quality": "coarse", "processes3d": 1}
        p |= {k: s.params()[k] for k in ("mesh3d", "mesh3d_gap_layers", "mesh3d_dr")}
        ref = run_static(p)
        torque, psi = ref["torque_nm"], ref["psi_abc"]
    assert s.metrics()["static_torque"] == pytest.approx(torque, rel=1e-6)
    np.testing.assert_allclose(s.results.static["fem3d"].psi[0], psi, rtol=1e-6, atol=1e-9)
    assert isinstance(events[-1], Finished) and events[-1].parts == ("static",)
    assert any(isinstance(e, Progress) for e in events)
    assert any(isinstance(e, PartProgress) and e.part == "static" for e in events)


def test_results_follow_the_inputs(solved, tmp_path):
    s = solved[0].copy()
    assert s.pending() == [] and s.run() is s.results  # nothing to solve
    s.select_analyses("rotation")  # (which analyses run is no input of a result)
    assert s.stale == [] and s.results is not None and s.pending() == ["rotation"]
    s.select_analyses("static")
    data = s.results.to_dict()
    assert data["static"]["fem3d"]["torque"].shape == (1,) and data["masses"]
    assert any(k.startswith("table.") for k in s.metrics())
    s.set("speed", 77.0)  # (evaluated live)
    assert s.results is not None and s.stale == []
    gap = s.get("air_gap")
    s.set("air_gap", gap + 0.2)
    assert s.results is None and s.stale == ["single position"] and s.pending() == ["static"]
    s.set("air_gap", gap)
    assert s.results is not None
    r = open_session(s.save(str(tmp_path / "machine")))
    assert r.params() == s.params() and r.stale == []
    assert r.metrics() == s.metrics()


def test_window_opens_a_saved_session(solved, win, tmp_path):
    from torqueforge.project import load

    s = solved[0]
    project = load(s.save(str(tmp_path / "machine")))
    win._apply_inputs(project.inputs)
    win._set_machine_results(project.machine_results)
    ws = win.extension.afm if s.machine_class == "axial" else win.extension.tfm
    assert ws.stale_names() == [] and ws.results_context()["summaries"]["static"]["fem3d"]
    assert ws.results_view.field3d_view.result is ws.results[("static", "fem3d")]


def test_cancel_ends_a_3d_run_at_once():
    pytest.importorskip("ngsolve")
    s = new_session("transverse")
    s.update(SMALL["transverse"])
    events, token = [], CancelToken()

    def listen(e):
        events.append(e)
        if isinstance(e, PartProgress):
            token.cancel()

    job = s.run("rotation", on_event=listen, executor=ThreadExecutor(), cancel=token)
    with pytest.raises(RuntimeError, match="running already"):
        s.run("static")
    with pytest.raises(Cancelled):
        job.result(120)
    assert isinstance(events[-1], Failed) and events[-1].cancelled
    assert s.results is None and s.pending() == ["rotation"]


def test_edits_during_a_run_and_the_shared_budget():
    """The results of a run in another thread belong to the inputs it started with; it reserves its processes."""
    pytest.importorskip("ngsolve")
    from torqueforge.engine import set_femm_budget

    s = new_session("transverse")
    s.update(SMALL["transverse"] | {"processes_3d": 0})
    gap, limits = s.get("air_gap"), []
    solve = s._limit_processes
    s._limit_processes = lambda p, free: (solve(p, free), limits.append((free, p["processes3d"])))
    set_femm_budget(3)
    try:
        job = s.run("static", executor=ThreadExecutor())
        s.set("air_gap", gap + 0.2)
        job.result(120)
    finally:
        set_femm_budget(None)
    assert limits == [(3, 1)]
    assert s.results is None and s.stale == ["single position"]
    s.set("air_gap", gap)
    assert s.metrics()["static_torque"] and s.pending() == []


def test_batch_solves_every_machine_class():
    pytest.importorskip("ngsolve")
    from torqueforge.batch import run_batch

    base = new_session("transverse")
    base.update(SMALL["transverse"])
    res = run_batch(base, [{"phase_current": 5.0}, {"no_such_input": 1}, {"phase_current": 15.0}], ["static"], workers=2)
    assert [r.ok for r in res] == [True, False, True], [r.error for r in res]
    assert 0 < res[0].metrics["static_torque"] < res[2].metrics["static_torque"]


@pytest.mark.femm
def test_axial_slices_and_flux_basis():
    """The 2.5D model (FEMM): a single position and the current angle sweep of the torque–speed estimate."""
    s = new_session("axial")
    s.update(slots=12, pole_pairs=5, model="slices", slices=1, mesh_quality="coarse", torque_speed_angle_count=4)
    s.run("static", "torque_speed", processes=2)
    m = s.metrics()
    assert m["static_torque"] > 0 and m["torque_max"] > 0 and m["power_max"] > 0
    from torqueforge3d.afm.study import run_study

    assert m["static_torque"] == pytest.approx(float(run_study(s.params(), "slices", "static").torque[0]), rel=1e-6)
