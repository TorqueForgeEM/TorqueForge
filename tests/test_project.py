import io
import json
import os
import struct
import zipfile
import zlib

import numpy as np
import pytest

from torqueforge import project


def test_round_trip_keeps_inputs_and_results(tmp_path):
    path = str(tmp_path / "machine.tqf")
    inputs = {"type_id": "ipmsm_v", "stator": {"R_out": 115.0, "N_slot": 48}, "flags": [1, 2], "n": np.int64(3)}
    results = {"torque": np.linspace(0, 1, 5), "label": "x"}
    project.save(path, inputs, results)
    with zipfile.ZipFile(path) as zf:  # a ZIP: meta and inputs first, the inputs as readable JSON
        names = zf.namelist()
        assert names[:2] == [project.META, project.INPUTS] and project.TREE in names
        assert json.loads(zf.read(project.INPUTS))["stator"] == {"R_out": 115.0, "N_slot": 48}
        assert b'\n "type_id": "ipmsm_v"' in zf.read(project.INPUTS)  # (indented)
        meta = json.loads(zf.read(project.META))
        assert meta["format"] == project.FORMAT_ID and meta["format_version"] == project.FORMAT_VERSION
    p = project.load(path)
    assert p.inputs["stator"] == {"R_out": 115.0, "N_slot": 48} and p.inputs["n"] == 3
    np.testing.assert_array_equal(p.results["torque"], results["torque"])
    assert p.format_version == project.FORMAT_VERSION and not p.warnings
    q = project.load(path, with_results=False)
    assert q.results is None and q.inputs == p.inputs


def test_a_project_without_results_is_small(tmp_path):
    from torqueforge import core

    path = tmp_path / "p.tqf"
    project.save(str(path), core.default_inputs("ipmsm_v"))
    assert path.stat().st_size < 20_000
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist() == [project.META, project.INPUTS]


def test_renamed_material_grades_open_with_their_present_id(tmp_path, monkeypatch):
    import hashlib

    from torqueforge import core
    from torqueforge import materials as matdb
    from torqueforge.materials import renamed

    known = {**matdb.soft_materials(), **matdb.magnets()}
    assert set(renamed._RENAMED.values()) <= set(known) | set(renamed.MERGED)
    assert len(set(renamed._RENAMED.values())) == len(renamed._RENAMED)
    assert all(renamed.current_id(k) == k for k in known)

    monkeypatch.setitem(renamed._RENAMED, hashlib.sha256(b"old-steel").hexdigest()[:12], "m270-50a")
    monkeypatch.setitem(renamed._RENAMED, hashlib.sha256(b"old-magnet").hexdigest()[:12], "n42")
    inputs = core.default_inputs("ipmsm_v")
    groups = [g for g in inputs["materials"].values() if isinstance(g, dict)]
    assert any("stator_steel" in g for g in groups) and any("magnet" in g for g in groups)
    for g in groups:
        g.update({k: "old-steel" if k.endswith("_steel") else "old-magnet"
                  for k in g if k.endswith("_steel") or k == "magnet"})
    inputs["result_inputs"] = {"materials": inputs["materials"]}  # (the inputs of the stored results)
    path = str(tmp_path / "old.tqf")
    project.save(path, inputs, {"steel": "old-steel", "note": "an old-steel sheet"})
    p = project.load(path)
    assert not p.warnings
    assert p.results == {"steel": "m270-50a", "note": "an old-steel sheet"}
    for g in (*p.inputs["materials"].values(), *p.inputs["result_inputs"]["materials"].values()):
        for k, v in g.items():
            assert not (k.endswith("_steel") and v != "m270-50a") and not (k == "magnet" and v != "n42")


def test_replaced_cobalt_iron_grades_open_with_the_nearest_one_and_without_old_results(tmp_path):
    from torqueforge import core
    from torqueforge import materials as matdb
    from torqueforge.materials.renamed import MERGED

    assert set(MERGED.values()) <= set(matdb.laminations()) and not set(MERGED) & set(matdb.soft_materials())
    inputs = core.default_inputs("ipmsm_v")
    groups = [g for g in inputs["materials"].values() if isinstance(g, dict)]
    path = str(tmp_path / "old.tqf")

    def opened(**values):
        for g in groups:
            g.update({k: v for k, v in values.items() if k in g})
        inputs["done"] = {"static": "x"}
        project.save(path, inputs, {"note": "results"})
        p = project.load(path)
        return p, {k: v for g in p.inputs["materials"].values() if isinstance(g, dict) for k, v in g.items()}

    # a B–H curve that is not in use (no custom lamination): the present id, nothing to say
    p, vals = opened(rotor_bh="cofe50-d-0.35mm")
    assert vals["rotor_bh"] == "cofe50-240-0.35mm" and not p.warnings and p.results == {"note": "results"}
    # in use: the nearest grade, said, and the results of the earlier data are not used
    p, vals = opened(rotor_steel="custom")
    assert "'cofe50-d-0.35mm' → 'cofe50-240-0.35mm'" in p.warnings[0] and p.results is None
    p, vals = opened(stator_steel="cofe50-hs-0.20mm-720c", rotor_steel="m330-35a")
    assert vals["stator_steel"] == "cofe50-750-0.20mm" and p.inputs["done"] == {} and p.results is None
    assert len(p.warnings) == 1 and "run the analyses again" in p.warnings[0]
    p, vals = opened(stator_steel="no20-c", rotor_steel="m330-35a")  # thin NO steel: one grade per thickness
    assert vals["stator_steel"] == "no20" and p.results is None


def test_results_of_earlier_material_data_are_not_used(tmp_path, monkeypatch):
    """The grades kept their ids when their data changed: a file of an earlier data revision opens without results."""
    from torqueforge import core
    from torqueforge.materials.renamed import revised_grades

    path = str(tmp_path / "old.tqf")
    inputs = core.default_inputs("ipmsm_v") | {"done": {"static": "x"}}
    project.save(path, inputs, {"note": "results"})
    assert project.load(path).results == {"note": "results"}
    with monkeypatch.context() as m:
        m.setattr(project, "DATA_REVISION", 1)
        project.save(path, inputs, {"note": "results"})
    p = project.load(path)
    assert p.results is None and p.inputs["done"] == {} and "'m330-35a'" in p.warnings[0] and "'n42'" in p.warnings[0]
    assert revised_grades({"materials": {"a": {"stator_steel": "linear", "stator_bh": "m330-35a", "magnet": "ferrite-y30"}}}) == []


def test_damaged_and_foreign_files_are_rejected(tmp_path):
    path = tmp_path / "machine.tqf"
    project.save(str(path), {"type_id": "spmsm"})
    data = bytearray(path.read_bytes())
    data[60] ^= 0xFF  # inside the (compressed) meta member
    path.write_bytes(bytes(data))
    with pytest.raises(project.ProjectError, match="damaged"):
        project.load(str(path))
    (tmp_path / "other.tqf").write_bytes(b"hello world, this is not a project")
    with pytest.raises(project.ProjectError, match="Not a TorqueForge"):
        project.load(str(tmp_path / "other.tqf"))
    with zipfile.ZipFile(tmp_path / "zip.tqf", "w") as zf:  # a ZIP, but not a project
        zf.writestr("readme.txt", "hello")
    with pytest.raises(project.ProjectError, match="Not a TorqueForge"):
        project.load(str(tmp_path / "zip.tqf"))


def test_projects_of_earlier_formats_are_refused_with_a_clear_message(tmp_path):
    """No migration: the binary format of earlier versions (magic + manifest + results) is not read."""
    path = tmp_path / "old.tqf"
    man = zlib.compress(b'{"format_version": 2, "inputs": {"type_id": "spmsm"}}')
    body = b"TORQUEFORGE\x1a" + struct.pack("<HI", 2, len(man)) + man + struct.pack("<I", 0)
    path.write_bytes(body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF))
    with pytest.raises(project.ProjectError, match="earlier TorqueForge file format"):
        project.load(str(path))


def _rewrite(path, members: dict) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_newer_format_versions_are_refused(tmp_path):
    path = tmp_path / "future.tqf"
    meta = {"format": project.FORMAT_ID, "format_version": project.FORMAT_VERSION + 1, "app_version": "9.9"}
    _rewrite(path, {project.META: json.dumps(meta), project.INPUTS: "{}"})
    with pytest.raises(project.ProjectError, match="newer"):
        project.load(str(path))


def _with_results(tmp_path, tree: dict, arrays: dict | None = None) -> str:
    path = str(tmp_path / "evil.tqf")
    meta = {"format": project.FORMAT_ID, "format_version": project.FORMAT_VERSION}
    members = {project.META: json.dumps(meta), project.INPUTS: json.dumps({"type_id": "spmsm"}),
               project.TREE: json.dumps(tree)}
    for name, a in (arrays or {}).items():
        buf = io.BytesIO()
        np.lib.format.write_array(buf, a)
        members[name] = buf.getvalue()
    _rewrite(path, members)
    return path


def test_data_results_only_build_listed_classes(tmp_path):
    path = _with_results(tmp_path, {"arrays": [], "tree": {"__o__": "subprocess:Popen", "id": 0, "s": {"__d__": []}}})
    p = project.load(path)
    assert p.results is None and p.inputs == {"type_id": "spmsm"} and "not allowed" in p.warnings[0]


def test_object_arrays_in_the_results_are_not_unpickled(tmp_path):
    """An ``.npy`` member holding a pickled object array is refused (``allow_pickle=False``)."""
    evil = np.array([{"x": 1}], dtype=object)
    path = _with_results(tmp_path, {"arrays": [0], "tree": {"__nd__": 0}}, {"results/0.npy": evil})
    p = project.load(path)
    assert p.results is None and "could not be restored" in p.warnings[0]


def test_result_objects_keep_shared_references(tmp_path):
    from torqueforge.femm.model import Symmetry
    from torqueforge.femm.sketch import Segment, Sketch

    sym = Symmetry("periodic", 90.0, 12, 2, 4)
    sk = Sketch(segments=[Segment((0.0, 0.0), (1.0, 0.0), "A0", 2)])
    sk.extra = {(1, 2): np.arange(3.0), "nan": float("nan")}  # attributes set after construction are kept
    path = str(tmp_path / "r.tqf")
    project.save(path, {"type_id": "spmsm"}, {"a": sym, "b": sym, "sketch": sk})
    r = project.load(path).results
    assert r["a"] is r["b"] and r["a"] == sym
    assert r["sketch"].segments == sk.segments and np.isnan(r["sketch"].extra["nan"])
    np.testing.assert_array_equal(r["sketch"].extra[(1, 2)], np.arange(3.0))


def test_equal_arrays_are_stored_once_and_read_back_as_separate_arrays(tmp_path):
    """The same mesh in several results: one member; the arrays stay separate objects (a change of one does not
    change the other), a shared array stays shared."""
    mesh = np.arange(30_000, dtype=np.int64).reshape(-1, 3)
    shared = np.linspace(0.0, 1.0, 1000)
    results = {"a": mesh, "b": mesh.copy(), "c": shared, "d": shared, "dense": np.random.default_rng(0).random(50_000)}
    path = tmp_path / "r.tqf"
    project.save(str(path), {"type_id": "spmsm"}, results)
    with zipfile.ZipFile(path) as zf:
        npy = [i for i in zf.infolist() if i.filename.endswith(".npy")]
        assert len(npy) == 3
        kinds = {i.file_size: i.compress_type for i in npy}
        assert kinds[max(kinds)] == zipfile.ZIP_STORED  # dense floats: not compressed (zlib gains nothing)
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in npy if i.file_size < max(kinds))
    r = project.load(str(path)).results
    assert r["a"] is not r["b"] and np.array_equal(r["a"], mesh) and np.array_equal(r["b"], mesh)
    assert r["c"] is r["d"]
    np.testing.assert_array_equal(r["dense"], results["dense"])


def test_damaged_file_keeps_its_intact_inputs(tmp_path):
    """A truncated or damaged results part – the inputs part is intact: the inputs are read without the
    results, with a warning; a save that fails leaves no temporary copy."""
    path = tmp_path / "machine.tqf"
    project.save(str(path), {"type_id": "spmsm", "done": {"rotation": "x"}}, {"torque": np.linspace(0, 1, 5000)})
    data = bytes(path.read_bytes())
    for damaged in (data[:-200], data[:-1], data[: len(data) // 2]):  # truncated: the ZIP directory is lost
        path.write_bytes(damaged)
        p = project.load(str(path))
        assert p.inputs["type_id"] == "spmsm" and p.results is None and p.inputs["done"] == {}
        assert "damaged" in p.warnings[0] and "recovered" in p.warnings[0]
    with zipfile.ZipFile(io.BytesIO(data)) as zf:  # a damaged array: the results are not used, the inputs are
        start = zf.getinfo("results/0.npy").header_offset + 30 + len("results/0.npy") + 200
    path.write_bytes(data[:start] + bytes(40) + data[start + 40:])
    p = project.load(str(path))
    assert p.inputs["type_id"] == "spmsm" and p.results is None and "could not be restored" in p.warnings[0]
    path.write_bytes(data[:30])
    with pytest.raises(project.ProjectError, match="damaged|truncated"):
        project.load(str(path))
    target = tmp_path / "dir_not_file"
    target.mkdir()
    with pytest.raises(OSError):
        project.save(str(target), {"type_id": "spmsm"})
    assert not os.path.exists(str(target) + ".tmp")


def test_reluctance_machines_start_at_45_degrees():
    from torqueforge import core

    assert core.default_inputs("synrm")["excitation"]["current_angle"] == 45.0
    assert core.default_inputs("outer_pmasynrm_u")["excitation"]["current_angle"] == 45.0
    assert core.default_inputs("ipmsm_v")["excitation"]["current_angle"] == 0.0
    partial = core.default_inputs("synrm")
    del partial["excitation"]["current_angle"]
    assert core.complete(partial)["excitation"]["current_angle"] == 45.0
    with pytest.raises(ValueError, match="section 'stator'"):
        core.complete(core.default_inputs("synrm") | {"stator": [1, 2]})


def test_efficiency_maps_and_drive_cycle_losses_are_stored_with_the_results(tmp_path):
    """StudyResult.derived (the window's efficiency maps and drive-cycle losses, with the inputs they were computed
    with) goes through the project file: the maps, their generator part and the profile come back."""
    from torqueforge.femm.efficiency import efficiency_maps
    from torqueforge.femm.runner import StudyResult
    from torqueforge.loadprofile import LoadProfile, evaluate

    from .test_efficiency import CORE, _linear_lossmap

    lm = _linear_lossmap()
    maps = efficiency_maps(lm, u_dc=400.0, r_phase=0.1, field_coefficient=0.0, core=CORE, n_max=6000,
                           strategies=("mtpa", "me"), n_speed=12, n_torque=12)
    prof = LoadProfile("test", np.array([0.0, 1.0, 2.0]), np.array([1000.0, 2000.0, 3000.0]),
                       np.array([5.0, 10.0, -5.0]))
    res = evaluate(prof, maps["me"], maps["me"], "mirrored")
    derived = {"effmaps": {"key": "(1, 2)", "out": (maps, "note")},
               "profile_losses": {"key": "(3,)", "out": (res, "")}}
    study = StudyResult(model=None, fem_file="", derived=derived)
    path = str(tmp_path / "p.tqf")
    project.save(path, {"type_id": "ipmsm_v"}, study)
    back = project.load(path).results.derived
    em, note = back["effmaps"]["out"]
    assert note == "note" and set(em) == {"mtpa", "me"}
    np.testing.assert_array_equal(em["me"].data["eta"], maps["me"].data["eta"])
    r2 = back["profile_losses"]["out"][0]
    np.testing.assert_allclose(r2.energies["e_mech"] if "e_mech" in r2.energies else list(r2.energies.values()),
                               res.energies["e_mech"] if "e_mech" in res.energies else list(res.energies.values()))
    assert r2.motor_map is em["me"]  # (shared, as in the window: the profile's map is the one shown)


def _sweep_like(n: int = 8, m: int = 600):
    """A rotation of a half-wave symmetric machine as the runner assembles it (no FEMM): the second half of the
    positions the first one with the stator part reversed, |B| from B, H from B."""
    from torqueforge.femm.model import ROTOR_GROUPS
    from torqueforge.femm.runner import FemmResult, SweepResult

    rng = np.random.default_rng(1)
    groups = rng.choice([ROTOR_GROUPS[0], 1000], size=m)
    sign = np.where(np.isin(groups, ROTOR_GROUPS), 1.0, -1.0).astype(np.float32)
    half = [rng.normal(size=(m, 2)).astype(np.float32) for _ in range(n // 2)]
    b_vec = half + [v * sign[:, None] for v in half]
    a = [rng.normal(size=m).astype(np.float32) for _ in range(n // 2)]
    a = a + [x * sign for x in a]
    base = object.__new__(FemmResult)
    base.__dict__.update(element_groups=groups, b_vectors=b_vec[0], h_vectors=None, mu_elements=None, model=None)
    sw = object.__new__(SweepResult)
    sw.__dict__.update(base=base, b_vec_steps=b_vec, a_steps=a, b_steps=[np.hypot(v[:, 0], v[:, 1]) for v in b_vec],
                       h_vec_steps=[rng.normal(size=(m, 2)).astype(np.float32) for _ in range(n)], j_steps=[],
                       torque=np.arange(n, dtype=float))
    return sw


def test_fields_that_follow_from_others_are_rebuilt_exactly(tmp_path):
    """|B| and the second half of a half-wave symmetric period are not stored but rebuilt – bit for bit; a field
    that differs from its recipe (here: a changed |B|) is stored as it is."""
    sw = _sweep_like()
    sw.b_steps[3] = sw.b_steps[3] + np.float32(1e-3)
    full = len(project.results_to_bytes(_sweep_like()))
    raw = project.results_to_bytes(sw)
    back = project.results_from_bytes(raw)
    for name in ("b_vec_steps", "a_steps", "b_steps", "h_vec_steps"):
        got, want = getattr(back, name), getattr(sw, name)
        assert len(got) == len(want)
        for x, y in zip(got, want, strict=True):
            assert x.dtype == y.dtype and np.array_equal(x, y), name
    assert back.b_vec_steps[0] is back.base.b_vectors
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        tree = json.loads(zf.read(project.TREE))["tree"]
    derived = tree["dv"]
    assert [k for k, *_ in derived["b_steps"]] == [0, 1, 2, 4, 5, 6, 7]  # (3 stored: it differs from |B|)
    assert [k for k, *_ in derived["b_vec_steps"]] == [4, 5, 6, 7] and "h_vec_steps" not in derived  # (H: random)
    sizes = len(raw), full
    assert sizes[0] > sizes[1]  # one |B| more stored


def test_results_with_a_derived_field_of_an_unknown_recipe_are_refused(tmp_path):
    sw = _sweep_like()
    raw = project.results_to_bytes(sw)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = {i.filename: zf.read(i) for i in zf.infolist()}
    doc = json.loads(members[project.TREE])
    doc["tree"]["dv"]["b_steps"][0][1] = "eval"
    members[project.TREE] = json.dumps(doc)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    with pytest.raises(ValueError, match="unknown derived field"):
        project.results_from_bytes(buf.getvalue())


def _femm_available() -> bool:
    try:
        from torqueforge.femm.locate import find_femm_dir

        return find_femm_dir() is not None
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_solved_model_round_trips_exactly(tmp_path):
    """A solved model (single position + full-period rotation, coarse mesh) saved and loaded: the same results table
    and bit-identical field arrays – also those not stored but rebuilt (|B|, the half-wave second half, H)."""
    from torqueforge.api import Model

    m = Model("ipmsm_v")
    m.set("mesh_quality", "coarse")
    m.set("rotation_span", "full")
    m.set("rotation_steps_per_60deg", 4)
    m.run("static", "rotation", workdir=str(tmp_path))
    rows = m.results.summary()
    path = m.save(str(tmp_path / "solved.tqf"))
    loaded = Model.load(path)
    assert loaded.results.summary() == rows
    a, b = m._study, loaded._study
    assert np.array_equal(a.static.b_vectors, b.static.b_vectors) and np.array_equal(a.rotation.torque, b.rotation.torque)
    for name in ("b_vec_steps", "a_steps", "b_steps", "h_vec_steps", "j_steps"):
        x, y = getattr(a.rotation, name), getattr(b.rotation, name)
        assert len(x) == len(y) and len(x) > 2, name
        assert all(p.dtype == q.dtype and np.array_equal(p, q) for p, q in zip(x, y, strict=True)), name
    with zipfile.ZipFile(path) as zf:
        derived = json.dumps(json.loads(zf.read(project.TREE))["tree"])
    assert '"hypot"' in derived and '"h"' in derived  # (|B| and H rebuilt, not stored)


def test_a_project_file_holds_no_full_paths(tmp_path):
    """Imported files are stored with their name: a full path would hand on the user name with the project."""
    home = "C:\\Users\\somebody\\data\\"
    inputs = {"load_data": {"cycle": {"path": home + "trip.csv", "source": home + "trip.csv", "time": [0.0, 1.0]},
                            "profile": {"path": "/home/somebody/duty.csv"}},
              "imported": {"rotor": {"source": home + "rotor.dxf", "pieces": [{"source": "drawn by hand"}]}}}
    path = str(tmp_path / "p.tqf")
    project.save(path, inputs)
    got = project.load(path).inputs
    assert got["load_data"]["cycle"]["path"] == got["load_data"]["cycle"]["source"] == "trip.csv"
    assert got["load_data"]["profile"]["path"] == "duty.csv" and got["load_data"]["cycle"]["time"] == [0.0, 1.0]
    assert got["imported"]["rotor"]["source"] == "rotor.dxf"
    assert got["imported"]["rotor"]["pieces"][0]["source"] == "drawn by hand"
    assert inputs["load_data"]["cycle"]["path"] == home + "trip.csv"  # (the open model keeps its paths)
