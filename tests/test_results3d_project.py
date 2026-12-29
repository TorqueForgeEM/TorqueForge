"""Results of the axial- and transverse-flux machines in the project file: everything comes back as it was (curves, key
figures, field pictures, further analyses), arrays that are equal are stored once, foreign content is refused."""

from __future__ import annotations

import dataclasses
import io
import json
import types
import zipfile

import numpy as np
import pytest

from torqueforge import project
from torqueforge.engine import new_session, open_session

KINDS = ("axial", "transverse")
SECTION = {"axial": "afm", "transverse": "tfm"}
SMALL = {"axial": {"slots": 12, "pole_pairs": 5, "model": "fem3d", "mesh_3d_quality": "coarse", "processes_3d": 1},
         "transverse": {"mesh_3d_quality": "coarse", "processes_3d": 1}}


def assert_same(a, b, where="results"):
    """``b`` is ``a`` bit for bit: types, array dtypes and values, all attributes."""
    assert type(a) is type(b), where
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, where
        if a.dtype.hasobject:
            for i, (x, y) in enumerate(zip(a.ravel(), b.ravel(), strict=True)):
                assert_same(x, y, f"{where}[{i}]")
        else:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), where
    elif isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            assert_same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_same(x, y, f"{where}[{i}]")
    elif dataclasses.is_dataclass(a) or isinstance(a, types.SimpleNamespace):
        assert_same(vars(a), vars(b), f"{where}.{type(a).__name__}")
    else:
        assert a == b or (np.isnan(a) and np.isnan(b)), where


def assert_same_session(s, r):
    assert r.stale == s.stale == [] and r.metrics() == s.metrics() and r.results.summary() == s.results.summary()
    assert set(r.results_by_study) == set(s.results_by_study) and set(r.extras) == set(s.extras)
    for key, res in s.results_by_study.items():
        assert_same(_plain_numbers(res), _plain_numbers(r.results_by_study[key]), str(key))
    for part, (key, value) in s.extras.items():
        assert r.extras[part][0] == key
        assert_same(_plain_numbers(value), _plain_numbers(r.extras[part][1]), part)


def _plain_numbers(x):
    """NumPy scalars as Python numbers (the file keeps their value, not their type)."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain_numbers(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return type(x)(_plain_numbers(v) for v in x)
    if dataclasses.is_dataclass(x) or isinstance(x, types.SimpleNamespace):
        return {"class": type(x).__name__} | {k: _plain_numbers(v) for k, v in vars(x).items()}
    return x


@pytest.fixture(scope="module", params=KINDS)
def solved(request):
    pytest.importorskip("ngsolve")
    s = new_session(request.param)
    s.update(SMALL[request.param])
    s.update(steps_per_60=2, oc_steps_per_60=2)
    s.run("static", "rotation", "open_circuit")
    return s


def test_a_project_gives_the_results_back(solved, tmp_path):
    s = solved
    path = s.save(str(tmp_path / "machine"))
    r = open_session(path)
    assert r.pending() == []
    assert_same_session(s, r)
    assert r.results.rotation["fem3d"].fields3d and len(r.results.open_circuit["fem3d"].torque) == 6
    angle, emf = r.results.open_circuit["fem3d"].back_emf()
    assert_same((angle, emf), s.results.open_circuit["fem3d"].back_emf())
    again = open_session(r.save(str(tmp_path / "again")))  # (and once more through a file)
    assert_same_session(s, again)


def test_the_inputs_stay_small_and_equal_arrays_are_stored_once(solved, tmp_path):
    s = solved
    path = s.save(str(tmp_path / "machine"))
    with zipfile.ZipFile(path) as zf:
        sizes = {i.filename: i.file_size for i in zf.infolist()}
        inputs = json.loads(zf.read(project.INPUTS))
        stored = [np.load(io.BytesIO(zf.read(n))) for n in sizes if n.endswith(".npy")]
    assert sizes[project.INPUTS] < 20_000 and set(inputs[SECTION[s.machine_class]]) <= {"params", "template",
                                                                                       "machine_class"}
    keys = [(a.dtype.str, a.shape, a.tobytes()) for a in stored]
    assert len(keys) == len(set(keys))


def test_the_window_shows_them_as_after_the_run(solved, tmp_path):
    """Table, graphs and field view of a window that opens the project; a project that fails to open leaves them."""
    widgets = pytest.importorskip("PySide6.QtWidgets")
    widgets.QApplication.instance() or widgets.QApplication([])
    from torqueforge3d.gui import main_window

    path = solved.save(str(tmp_path / "machine"))
    w = main_window()
    w.confirm_unsaved = False
    try:
        w.open_project(path)
        ws = w.extension.afm if solved.machine_class == "axial" else w.extension.tfm
        assert not w.is_modified() and ws.stale_names() == []
        for key, r in solved.results_by_study.items():
            assert_same(_plain_numbers(r), _plain_numbers(ws.results[key]), str(key))
        view = ws.results_view
        assert view.graph_names() and view.table_text() and view.field3d_view.result is not None
        before = dict(ws.results)
        bad = tmp_path / "bad.tqf"
        project.save(str(bad), {"type_id": "no_such_machine"})
        with pytest.MonkeyPatch.context() as mp:
            said = []
            mp.setattr(widgets.QMessageBox, "critical", staticmethod(lambda *a, **k: said.append(a[2])))
            w.open_project(str(bad))
        assert said and dict(ws.results) == before and ws.stale_names() == []
        assert w._write_project(str(tmp_path / "from_window.tqf"))
        assert_same_session(solved, open_session(str(tmp_path / "from_window.tqf")))
        ws.results = {k: v for k, v in before.items() if k[0] == "static"}
        assert w.is_modified()  # (other results than in the file)
    finally:
        w.close()


def test_the_radial_model_keeps_the_results_of_the_other_classes(solved, tmp_path):
    from torqueforge.api import Model

    path = solved.save(str(tmp_path / "machine"))
    out = Model.load(path).save(str(tmp_path / "resaved.tqf"))
    assert_same_session(solved, open_session(out))


def test_a_single_number_as_an_array_keeps_its_shape():
    back = project.results_from_bytes(project.results_to_bytes({"x": np.array(1.5), "y": np.zeros((0, 3))}))
    assert back["x"].shape == () and back["x"] == 1.5 and back["y"].shape == (0, 3)


# ---------------------------------------------------------------------------------------------- foreign content
def _rewrite(path, change) -> None:
    with zipfile.ZipFile(path) as zf:
        members = {i.filename: zf.read(i) for i in zf.infolist()}
    change(members)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def _small_project(tmp_path) -> str:
    """An axial machine with a made-up single position (nothing solved)."""
    from torqueforge3d.afm.study import AfmStudyResult

    s = new_session("axial")
    s.select_analyses("static")
    p = s.params()
    s._run_params = p
    s.results_by_study[("static", "fem3d")] = AfmStudyResult(
        "fem3d", "static", np.array([0.0]), np.array([12.5]), np.ones((1, 3)), np.ones((1, 2)), np.ones((1, 3)), p)
    return s.save(str(tmp_path / "small"))


def test_an_unknown_class_is_refused_and_the_inputs_open(tmp_path):
    path = _small_project(tmp_path)

    def change(members):
        members[project.TREE] = members[project.TREE].replace(b"torqueforge3d.afm.study:AfmStudyResult",
                                                              b"subprocess:Popen")

    _rewrite(path, change)
    with pytest.warns(UserWarning, match="axial-flux results could not be restored.*'subprocess:Popen' is not allowed"):
        s = open_session(path)
    assert s.results is None and s.params() == open_session(s.to_dict()).params()


def test_a_pickled_array_is_not_loaded(tmp_path):
    path = _small_project(tmp_path)

    def change(members):
        buf = io.BytesIO()
        np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        members["results/0.npy"] = buf.getvalue()

    _rewrite(path, change)
    with pytest.warns(UserWarning, match="could not be restored"):
        assert open_session(path).results is None


def test_a_result_that_is_none_of_its_kind_is_left_out(tmp_path):
    path = _small_project(tmp_path)

    def change(members):
        doc = json.loads(members[project.TREE])
        node = next(v for k, v in doc["machines"]["afm"]["__d__"] if k == "studies")
        node[0]["__t__"][2] = {"__o__": "types:SimpleNamespace", "id": 99, "s": {"__d__": []}}
        members[project.TREE] = json.dumps(doc)

    _rewrite(path, change)
    with pytest.warns(UserWarning, match="run again.*single position"):
        s = open_session(path)
    assert s.results is None and s.pending() == ["static"]


# ---------------------------------------------------------------------------------------------- 2.5D and hybrid (FEMM)
@pytest.mark.femm
def test_slices_hybrid_and_further_analyses(tmp_path):
    pytest.importorskip("ngsolve")
    s = new_session("axial")
    s.update(slots=12, pole_pairs=5, model="hybrid", slices=2, mesh_quality="coarse", mesh_3d_quality="coarse",
             processes_3d=1, steps_per_60=2, torque_speed_angle_count=4)
    s.run("static", "rotation", processes=2)
    s.set("model", "slices")
    s.run("torque_speed", "demagnetization", processes=2)
    r = open_session(s.save(str(tmp_path / "machine")))
    assert_same_session(s, r)
    assert r.extras and r.results.torque_speed is not None and r.results.demagnetization is not None
    assert ("rotation", "slices") in r.results_by_study and ("rotation", "hybrid") in r.results_by_study
    assert r.results_by_study[("rotation", "slices")].fields["data"].dtype == np.float16
