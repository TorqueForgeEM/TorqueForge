"""The web front end (``torqueforge.web``) over real HTTP: a server in a process of its own on a free port."""

from __future__ import annotations

import http.client
import io
import json
import subprocess
import sys
import time
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

import torqueforge.web
from torqueforge.engine import Session, machine_types, new_session

KINDS_3D = ("axial", "transverse")
ROOT = Path(__file__).resolve().parents[1]
# serves until its standard input closes, then names the UI modules it has loaded
SERVER = r"""
import os
import sys
# the end of the pipe stops the server; the processes of a 3D run get an empty stdin, as on Windows a process that
# inherits a pipe somebody is reading from does not start
pipe = os.fdopen(os.dup(0))
os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
from torqueforge.web import create_server
from torqueforge.web.server import serve_in_thread
server = create_server()
serve_in_thread(server)
print(server.url, flush=True)
pipe.read()
server.shutdown()
server.close()
print("UI:" + ",".join(sorted(m for m in sys.modules if m.split(".")[0] in ("PySide6", "PyQt5", "PyQt6", "pyqtgraph")
      or m.startswith(("torqueforge.gui", "matplotlib.backends.backend_qt"))
      or m.startswith("torqueforge3d") and "gui" in m.split(".")[-1])), flush=True)
"""


class Client:
    """A page: speaks to the server with the headers a browser sends."""

    def __init__(self, url: str):
        parts = urlsplit(url)
        self.host, self.port = parts.hostname, parts.port
        self.token = parts.fragment.removeprefix("token=")
        self.session = ""

    def request(self, method, path, body=None, headers=None, drop=()):
        h = {"X-TorqueForge-Token": self.token, "X-TorqueForge-Session": self.session}
        if method != "GET":
            h |= {"Origin": f"http://{self.host}:{self.port}", "Content-Type": "application/json"}
        h |= headers or {}
        h = {k: v for k, v in h.items() if k not in drop}
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        con = http.client.HTTPConnection(self.host, self.port, timeout=120)
        try:
            con.request(method, path, body, h)
            r = con.getresponse()
            return r.status, r.read(), r.headers
        finally:
            con.close()

    def json(self, method, path, body=None, expect=200, **kw):
        status, data, _ = self.request(method, path, body, **kw)
        assert status == expect, data[:500]
        return json.loads(data)

    def open(self):
        answer = self.json("POST", "/api/session", {}, 201)
        self.session = answer["session"]
        return answer["state"]

    def set(self, expect=200, **values):
        return self.json("POST", "/api/values", {"values": values}, expect)

    def upload(self, data: bytes, expect=200):
        return self.json("POST", "/api/project", data, expect, headers={"Content-Type": "application/octet-stream"})

    def wait(self, timeout=180.0):
        end = time.monotonic() + timeout
        while (run := self.json("GET", "/api/run/events"))["state"] == "running":
            assert time.monotonic() < end, run
            time.sleep(0.1)
        return run


def start_server():
    p = subprocess.Popen([sys.executable, "-c", SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         cwd=ROOT)
    return p, p.stdout.readline().strip()


@pytest.fixture(scope="module")
def url():
    p, address = start_server()
    yield address
    p.communicate(timeout=60)


@pytest.fixture
def page(url):
    c = Client(url)
    c.state = c.open()
    return c


def by_name(inputs):
    return {d["name"]: d for d in inputs}


# ---------------------------------------------------------------------------------------------- inputs
def test_types_and_schema(page):
    types = page.json("GET", "/api/types")["classes"][0]["types"]
    assert {"id": "ipmsm_v", "path": "Inner runner › PMSM › IPM › Single V"} in types and len(types) > 50
    inputs = by_name(page.state["inputs"])
    assert inputs["stator_outer_radius"]["unit"] == "mm" and inputs["stator_outer_radius"]["value"] == 115.0
    assert inputs["coil_span"]["value"] == 9 and [9, "9 (k_w1 = 0.9598)"] in inputs["coil_span"]["choices"]
    assert "femm_window" not in inputs and page.state["check"] == []
    shown = {s["id"] for step in page.state["steps"] for s in step["sections"]}
    assert {d["section"] for d in page.state["inputs"]} <= shown  # no section without a place in the form
    names = [d["name"] for d in page.state["inputs"]]
    assert len(names) == len(set(names))


def test_a_change_returns_all_coupled_inputs(page):
    answer = page.set(slots=36)
    direct = Session("ipmsm_v")
    direct.set("slots", 36)
    changed = by_name(answer["changed"])
    assert {"slots", "tooth_width", "current_density", "coil_span"} <= set(changed)
    assert "stator_outer_radius" not in changed
    for name, d in changed.items():
        if name != "coil_span":
            assert d["value"] == direct.get(name, d["section"]), name
    assert changed["coil_span"]["value"] == direct.coil_span
    after = page.json("GET", "/api/state")
    assert {k: d["value"] for k, d in by_name(after["inputs"]).items()} \
        == {k: d["value"] for k, d in (by_name(page.state["inputs"]) | changed).items()}
    assert answer["revision"] == after["revision"] == page.state["revision"] + 1


def test_notices_of_the_engine_arrive(page):
    page.set(coil_span=12)
    answer = page.set(slots=18)
    assert any("coil_span = 12 is not possible" in n for n in answer["notices"]), answer["notices"]
    assert by_name(answer["changed"])["coil_span"]["value"] == 3
    page.set(slots=54)
    page.set(parallel_paths=9)
    answer = page.set(slots=36)
    assert any("parallel_paths" in n for n in answer["notices"]), answer["notices"]
    assert "parallel_paths" in by_name(answer["changed"])


def test_invalid_values_are_refused_and_change_nothing(page):
    before = page.json("GET", "/api/state")
    for values, name in (({"stator_outer_radius": -5}, "stator_outer_radius"),
                         ({"stator_outer_radius": "abc"}, "stator_outer_radius"),
                         ({"slot_shape": "round"}, "slot_shape"), ({"no_such_input": 1}, "no_such_input"),
                         ({"air_gap": [1, 2]}, "air_gap"), ({"air_gap": 10**400}, "air_gap"),
                         ({"slots": 36, "pole_pairs": 0}, "pole_pairs")):
        error = page.set(422, **values)
        assert error["name"] == name and name in error["error"], error
    assert page.json("GET", "/api/state") == before
    assert page.request("POST", "/api/values", b'{"values": {"air_gap": NaN}}')[0] == 400
    assert page.request("POST", "/api/values", b"[1")[0] == 400
    assert page.request("POST", "/api/values", {"values": {}})[0] == 400


def test_check_messages_and_geometry_follow(page):
    g = page.json("GET", "/api/geometry")
    assert g["valid"] and {"Shaft", "Rotor core", "Stator core", "Air gap"} <= {la["title"] for la in g["layers"]}
    outer = lambda d: max((x * x + y * y) ** 0.5 for la in d["layers"] for ring in la["rings"] for x, y in ring)
    assert outer(g) == pytest.approx(115.0, abs=0.01)
    assert all(ring[0] == ring[-1] for la in g["layers"] for ring in la["rings"])
    page.set(stator_outer_radius=120.0)
    assert outer(page.json("GET", "/api/geometry")) == pytest.approx(120.0, abs=0.01)
    full = page.json("GET", "/api/geometry?view=full")
    assert full["bounds"] == pytest.approx([-120, -120, 120, 120], abs=0.1)
    answer = page.set(stator_outer_radius=60.0)  # below the bore radius
    assert answer["check"]
    bad = page.json("GET", "/api/geometry")
    assert not bad["valid"] and bad["error"]


def test_machine_type_and_separate_sessions(page, url):
    other = Client(url)
    other.open()
    state = page.json("POST", "/api/type", {"type": "eesm"})
    assert state["type"] == "eesm" and by_name(state["inputs"])["field_current"]["active"]
    assert other.json("GET", "/api/state")["type"] == "ipmsm_v"
    assert page.json("POST", "/api/type", {"type": "nonsense"}, 422)["error"]


@pytest.mark.parametrize("type_id", ["eesm_non_salient", "spmsm_halbach", "synrm", "outer_spmsm", "double_ipmsm_v"])
def test_every_kind_of_machine_is_drawn(page, type_id):
    page.json("POST", "/api/type", {"type": type_id})
    g = page.json("GET", "/api/geometry")
    assert g["valid"] and len(g["layers"]) > 5


# ---------------------------------------------------------------------------------------------- machine classes
@pytest.fixture
def axial(page):
    pytest.importorskip("ngsolve")
    page.state = page.json("POST", "/api/type", {"class": "axial"})
    return page


def test_classes_are_listed_with_their_types(page):
    pytest.importorskip("ngsolve")
    classes = {c["id"]: c for c in page.json("GET", "/api/types")["classes"]}
    assert list(classes) == ["radial", "axial", "transverse"]
    for kind, c in classes.items():
        assert c["available"] and not c["reason"] and {t["id"] for t in c["types"]} == set(machine_types(kind))


@pytest.mark.parametrize("missing", ["torqueforge3d", "ngsolve"])
def test_a_class_that_is_not_installed_is_named_with_the_reason(monkeypatch, missing):
    import torqueforge.web.service as web

    if missing == "ngsolve":
        find = web.importlib.util.find_spec
        monkeypatch.setattr(web.importlib.util, "find_spec", lambda n, *a: None if n == "ngsolve" else find(n, *a))
    else:
        def session_class(kind):
            raise RuntimeError("not installed")

        monkeypatch.setattr(web, "session_class", session_class)
    classes = {c["id"]: c for c in web.machine_classes()}
    assert classes["radial"]["available"] and classes["radial"]["types"]
    for kind in KINDS_3D:
        assert not classes[kind]["available"] and not classes[kind]["types"]
        assert "not installed" in classes[kind]["reason"]
    w = web.Service().create()
    with pytest.raises(web.ServiceError) as e:
        w.set_type(None, "axial")
    assert e.value.status == 422 and "not installed" in str(e.value)
    assert w.state()["class"] == "radial" and w.geometry()["valid"]


@pytest.mark.parametrize("kind", KINDS_3D)
def test_form_of_the_3d_classes(page, kind):
    pytest.importorskip("ngsolve")
    state = page.json("POST", "/api/type", {"class": kind})
    direct = new_session(kind)
    assert state["class"] == kind and state["type"] == direct.type_id and state["check"] == []
    shown = [s["id"] for step in state["steps"] for s in step["sections"]]
    assert {d["section"] for d in state["inputs"]} == set(shown) and len(shown) == len(set(shown))
    assert all(step["sections"] for step in state["steps"]) and state["steps"][0]["title"] == "Geometry"
    values = {(d["section"], d["name"]): d["value"] for d in state["inputs"]}
    assert values == {(d["section"], d["name"]): d["value"] for d in direct.schema() if d["name"] != "femm_window"}
    error = page.set(422, air_gap="abc")
    assert error["name"] == "air_gap" and error["error"]
    answer = page.set(magnet_thickness=3.0)
    assert by_name(answer["changed"])["magnet_thickness"]["value"] == 3.0
    answer = page.set(pole_pairs=7, **({"slots": 7} if kind == "axial" else {"coil_window_height": 90.0}))
    assert answer["check"]
    assert not page.json("GET", "/api/geometry")["valid"]


def test_inputs_without_effect_are_inactive(axial):
    assert not by_name(axial.state["inputs"])["stator_yoke"]["active"]  # (a single stator has one)
    answer = axial.set(topology="double_rotor")
    assert answer["type"] == "double_rotor" and by_name(answer["changed"])["stator_yoke"]["active"]
    assert not by_name(axial.state["inputs"])["solver_precision"]["active"]  # (the built-in solver has no such choice)
    assert by_name(axial.set(field_solver="femm")["changed"])["solver_precision"]["active"]
    changed = by_name(axial.set(model="fem3d")["changed"])
    assert changed["mesh_3d_quality"]["active"]
    assert not changed["mesh_quality"]["active"] and not changed["solver_precision"]["active"]


def test_the_machine_of_a_class_is_kept(axial):
    axial.set(slots=12, pole_pairs=5)
    axial.json("POST", "/api/type", {"class": "radial", "type": "eesm"})
    axial.set(stator_outer_radius=121.0)
    state = axial.json("POST", "/api/type", {"class": "axial", "type": "double_rotor"})
    assert state["type"] == "double_rotor" and by_name(state["inputs"])["slots"]["value"] == 12
    state = axial.json("POST", "/api/type", {"class": "radial"})
    assert state["type"] == "eesm" and by_name(state["inputs"])["stator_outer_radius"]["value"] == 121.0
    for bad in ({}, {"class": "linear"}, {"class": ["axial"]}, {"class": "axial", "type": "eesm"}, {"type": 3}):
        assert axial.json("POST", "/api/type", bad, 422)["error"], bad
    assert axial.json("GET", "/api/state")["class"] == "radial"


@pytest.mark.parametrize(("kind", "type_id"), [(k, t) for k in KINDS_3D for t in machine_types(k)])
def test_every_3d_topology_is_drawn(kind, type_id):
    from torqueforge.web.drawing import drawing_of, views_of

    s = new_session(kind, type_id)
    for view, title in views_of(s):
        d = drawing_of(s, view)
        x0, y0, x1, y1 = d["bounds"]
        assert title and d["valid"] and d["caption"] and d["layers"] and x1 > x0 and y1 > y0
        assert all(ring[0] == ring[-1] for la in d["layers"] for ring in la["rings"])
        json.dumps(d, allow_nan=False)


def area(layers, *titles) -> float:
    from shapely.geometry import Polygon

    total = 0.0
    for la in layers:
        if la["title"] in titles:
            polys = [Polygon(r) for r in la["rings"]]
            total += 2 * max(p.area for p in polys) - sum(p.area for p in polys) if la["title"] == "Rotor core" \
                else sum(p.area for p in polys)
    return total


def test_axial_drawing_has_the_dimensions_of_the_inputs(axial):
    import math

    g = axial.json("GET", "/api/geometry")
    assert g["view"] == "section" and [v["id"] for v in g["views"]] == ["section", "magnets", "teeth"]
    v = {k: d["value"] for k, d in by_name(axial.state["inputs"]).items()}
    height = sum(v[k] for k in ("stator_yoke_height", "slot_depth", "tooth_shoe_height", "air_gap", "magnet_thickness",
                                "rotor_yoke_height"))
    assert g["bounds"][3] - g["bounds"][1] == pytest.approx(height, abs=1e-3)
    assert {"Phase A+", "Phase A−", "Air gap"} <= {la["legend"] for la in g["layers"]}
    g = axial.json("GET", "/api/geometry?view=magnets")
    assert g["bounds"] == pytest.approx([-100, -100, 100, 100], abs=0.05)
    both = area(g["layers"], "Magnet, magnetised +z", "Magnet, magnetised −z")
    ring = math.pi * (v["outer_radius"] ** 2 - v["inner_radius"] ** 2)
    assert both == pytest.approx(v["magnet_arc_ratio"] * ring, rel=2e-3)


def test_transverse_drawing_has_the_dimensions_of_the_inputs(page):
    pytest.importorskip("ngsolve")
    v = by_name(page.json("POST", "/api/type", {"class": "transverse"})["inputs"])
    g = page.json("GET", "/api/geometry?view=core")
    z0, _r0, z1, r1 = g["bounds"]
    assert z1 - z0 == pytest.approx(v["phase_length"]["value"])
    assert r1 == pytest.approx(0.5 * v["air_gap_diameter"]["value"] + 0.5 * v["air_gap"]["value"]
                               + v["magnet_thickness"]["value"] + v["rotor_yoke_height"]["value"])
    assert {"Coil", "U-core", "Air gap"} <= {la["title"] for la in g["layers"]}


# ---------------------------------------------------------------------------------------------- charts
def test_charts_of_flux_maps_and_torque_speed():
    """The data of the charts against a machine with constant inductances."""
    from types import SimpleNamespace

    import numpy as np

    from torqueforge.femm.fluxmap import PolarFluxMap, torque_speed
    from torqueforge.web.charts import charts_of

    p, psi_pm, l_d, l_q = 4, 0.1, 2e-3, 5e-3
    cur, gam = np.linspace(0, 20, 6), np.linspace(-90, 90, 13)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    i_d, i_q = -ii * np.sin(gg), ii * np.cos(gg)
    psi_d, psi_q = psi_pm + l_d * i_d, l_q * i_q
    fm = PolarFluxMap(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur,
                      gammas=gam, psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * i_q - psi_q * i_d),
                      psi_abc=np.zeros((6, 13, 3)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=20.0)
    ts = torque_speed(fm, 400.0, 0.1, 6000.0)
    results = SimpleNamespace(rotation=None, open_circuit=None, flux_map=fm, torque_speed=ts)
    charts = {c["id"]: c for c in charts_of(SimpleNamespace(machine_class="radial", results=results))}
    assert set(charts) == {"flux_d", "flux_q", "flux_torque", "torque_speed", "power_speed"}
    grid = {k: np.array(v) for k, v in charts["flux_d"]["grid"].items()}
    assert np.allclose(grid["z"], psi_pm + l_d * grid["x"], atol=2e-4)
    levels = charts["flux_d"]["levels"]
    assert 4 <= len(levels) <= 10 and levels == sorted(levels)
    assert grid["z"].min() < levels[0] and levels[-1] < grid["z"].max()
    line = charts["torque_speed"]["series"][0]
    assert max(line["y"]) == pytest.approx(np.nanmax(ts.torque), rel=1e-4) and len(line["x"]) == len(line["y"])
    json.dumps(list(charts.values()), allow_nan=False)


def test_a_defect_in_one_chart_leaves_the_others(capsys):
    from types import SimpleNamespace

    from torqueforge.web.charts import charts_of

    sweep = SimpleNamespace(gammas=[0, 45, 90], torque_dq=[1.0, 2.0, 0.0], i_rated=5.0, current_unit="A")
    results = SimpleNamespace(rotation="broken", open_circuit=None, flux_map=None, torque_speed=None,
                              current_angle_sweep=sweep)
    assert [c["id"] for c in charts_of(SimpleNamespace(machine_class="radial", results=results))] == ["angle_sweep"]
    assert "Traceback" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------- access
def test_wrong_token_host_and_origin_are_refused(page):
    values = {"values": {"slots": 36}}
    here = f"{page.host}:{page.port}"
    assert page.request("GET", "/api/state", drop=("X-TorqueForge-Token",))[0] == 401
    assert page.request("GET", "/api/state", headers={"X-TorqueForge-Token": "x" * 43})[0] == 401
    assert page.request("GET", f"/api/state?token={page.token}", drop=("X-TorqueForge-Token",))[0] == 401
    for host in ("evil.example", f"evil.example:{page.port}", "127.0.0.1", "127.0.0.1:1", ""):
        assert page.request("GET", "/api/state", headers={"Host": host})[0] == 403, host
        assert page.request("GET", "/", headers={"Host": host})[0] == 403, host
    for origin in ("http://evil.example", "null", f"https://{here}", "http://127.0.0.1:1", f"http://localhost:{page.port}"):
        assert page.request("POST", "/api/values", values, headers={"Origin": origin})[0] == 403, origin
        assert page.request("GET", "/api/state", headers={"Origin": origin})[0] == 403, origin
    assert page.request("POST", "/api/values", values, drop=("Origin",))[0] == 403
    assert by_name(page.json("GET", "/api/state")["inputs"])["slots"]["value"] == 54
    local = {"Host": f"localhost:{page.port}", "Origin": f"http://localhost:{page.port}"}
    assert page.request("POST", "/api/values", values, headers=local)[0] == 200


def test_unknown_session_path_and_method(page):
    assert page.request("GET", "/api/state", headers={"X-TorqueForge-Session": "nobody"})[0] == 404
    assert page.request("GET", "/api/nothing")[0] == 404
    assert page.request("GET", "/api/values")[0] == 405
    assert page.request("DELETE", "/api/state")[0] == 501


def test_only_the_page_files_are_served(page):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/app.css", "text/css"),
                       ("/charts.js", "text/javascript"), ("/icon.svg", "image/svg+xml")):
        status, data, headers = page.request("GET", path, drop=("X-TorqueForge-Token",))
        assert status == 200 and data and headers.get_content_type() == kind
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert page.token.encode() not in data
    for path in ("/../server.py", "/static/../server.py", "/..%2fserver.py", "/%2e%2e/server.py", "/..\\server.py",
                 "//app.js/../../server.py", "/C:/Windows/win.ini", "/server.py", "/static/app.js", "/index.html"):
        assert page.request("GET", path)[0] == 404, path


def test_size_limit_and_content_type(page):
    big = {"Content-Length": str(2 << 20)}
    assert page.request("POST", "/api/values", b"{}", headers=big)[0] == 413  # (refused before the body arrives)
    assert page.request("POST", "/api/project", b"x", headers={"Content-Type": "application/octet-stream",
                                                                "Content-Length": str(10**12)})[0] == 413
    assert page.request("POST", "/api/values", {"values": {"slots": 36}}, headers={"Content-Type": "text/plain"})[0] == 415
    assert page.request("POST", "/api/values", b"", headers={"Transfer-Encoding": "chunked"})[0] == 411


def test_the_page_loads_nothing_from_elsewhere():
    static = Path(torqueforge.web.__file__).parent / "static"
    for f in ("index.html", "app.css", "app.js", "charts.js"):
        text = (static / f).read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
        assert "http:" not in text and "https:" not in text and "@import" not in text, f
        assert "innerHTML" not in text and "eval(" not in text, f


# ---------------------------------------------------------------------------------------------- project file
def test_project_download_and_upload(page, url, tmp_path):
    page.set(stator_outer_radius=121.0, slots=36)
    status, data, headers = page.request("GET", "/api/project")
    assert status == 200 and headers["Content-Disposition"] == 'attachment; filename="ipmsm_v.tqf"'
    f = tmp_path / "a.tqf"
    f.write_bytes(data)
    assert Session.load(str(f)).get("stator_outer_radius") == 121.0
    other = Client(url)
    other.open()
    other.json("POST", "/api/type", {"type": "eesm"})
    state = other.upload(data)
    assert state["type"] == "ipmsm_v" and by_name(state["inputs"])["slots"]["value"] == 36


def changed_project(data: bytes, change) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(out, "w") as dst:
        for name in src.namelist():
            raw = src.read(name)
            if name == "inputs.json":
                inputs = json.loads(raw)
                change(inputs)
                raw = json.dumps(inputs).encode()
            dst.writestr(name, raw)
    return out.getvalue()


def test_bad_uploads_are_refused(page):
    data = page.request("GET", "/api/project")[1]
    before = page.json("GET", "/api/state")
    script = b"import torqueforge.api as tf\nm = tf.Model('ipmsm_v')\n"
    for bad in (b"", script, b"PK\x03\x04 broken", data[:len(data) // 2],
                changed_project(data, lambda i: i.update(type_id="nonsense")),
                changed_project(data, lambda i: i.update(stator=[1, 2])),
                changed_project(data, lambda i: i["femm"].update(mesh='fine") execute("calc'))):
        assert page.upload(bad, 422)["error"]
    assert page.json("GET", "/api/state") == before


@pytest.mark.parametrize("kind", KINDS_3D)
def test_3d_project_download_and_upload(page, url, kind):
    pytest.importorskip("ngsolve")
    page.json("POST", "/api/type", {"class": kind})
    page.set(air_gap=0.8)
    status, data, headers = page.request("GET", "/api/project")
    assert status == 200 and headers["Content-Disposition"].startswith(f'attachment; filename="{kind}_')
    other = Client(url)
    other.open()
    state = other.upload(data)
    assert state["class"] == kind and by_name(state["inputs"])["air_gap"]["value"] == 0.8 and state["check"] == []
    before = other.json("GET", "/api/state")
    key = {"axial": "afm", "transverse": "tfm"}[kind]
    own = {"axial": "topology", "transverse": "core"}[kind]
    for change in (lambda i: i[key]["params"].update({own: "nonsense"}),
                   lambda i: i[key]["params"].update(mesh3d='3") execute("calc'),
                   lambda i: i[key]["params"].update(g=True),
                   lambda i: i[key].update(params=[1, 2]),
                   lambda i: i[key].update(template="nonsense") if kind == "transverse" else i.update(winding=3),
                   lambda i: i["femm"].update(mesh='fine") execute("calc'),
                   lambda i: i["femm"].update(rotor_angle="0) execute(1")):
        assert other.upload(changed_project(data, change), 422)["error"]
    assert other.json("GET", "/api/state") == before


def test_formulas_in_the_results_of_the_3d_classes_are_checked(tmp_path):
    """Also those of a class the uploaded project does not show."""
    from torqueforge.project import save
    from torqueforge.web.service import Service, ServiceError

    bad = {"extras": {"demag": {"key": "k", "value": SimpleNamespace(magdir="().__class__")}}}
    for kind in ("axial", "radial"):
        path = str(tmp_path / f"{kind}.tqf")
        save(path, new_session(kind).to_dict(), None, {"afm": bad})
        w = Service().create()
        with pytest.raises(ServiceError, match="magnetisation direction"):
            w.load_project(path)
        assert w.state()["class"] == "radial"


def test_magnetisation_formulas_of_uploads():
    from torqueforge.femm.sketch import Label
    from torqueforge.web.service import ServiceError, _check_directions

    for type_id in ("spmsm_halbach", "outer_spmsm_halbach", "double_spmsm_halbach", "ipmsm_v"):
        model = Session(type_id).femm_model()
        assert any(lb.material == "Magnet" for lb in model.sketch.labels)
        _check_directions(model)
    for bad in ("().__class__", "theta.real", "theta if x else y", "[theta]", "9**9**9", "__import__", "x" * 501):
        with pytest.raises(ServiceError):
            _check_directions({"a": [Label(0, 0, "Magnet", magdir=bad)]})


# ---------------------------------------------------------------------------------------------- server
def test_the_server_process_loads_no_ui():
    p, address = start_server()
    try:
        c = Client(address)
        c.open()
        c.set(slots=36)
        c.json("GET", "/api/geometry?view=full")
        c.json("GET", "/api/results")
        c.upload(c.request("GET", "/api/project")[1])
        for kind in [k["id"] for k in c.json("GET", "/api/types")["classes"] if k["available"]]:
            c.json("POST", "/api/type", {"class": kind})
            for view in c.json("GET", "/api/geometry")["views"]:
                c.json("GET", f"/api/geometry?view={view['id']}")
            c.json("GET", "/api/results")
            c.upload(c.request("GET", "/api/project")[1])
    finally:
        out, _ = p.communicate(timeout=60)
    assert "UI:" in out.splitlines(), out


def test_command_line():
    p = subprocess.Popen([sys.executable, "-m", "torqueforge.web", "--no-browser"], stdout=subprocess.PIPE, text=True,
                         cwd=ROOT)
    try:
        address = p.stdout.readline().split()[-1]
        assert address.startswith("http://127.0.0.1:")
        assert Client(address).open()["type"] == "ipmsm_v"
    finally:
        p.kill()
        p.communicate(timeout=60)


def test_page_files_are_part_of_the_wheel():
    """hatchling takes every file of the package folder that git does not ignore."""
    with open(ROOT / "pyproject.toml", "rb") as fh:
        assert tomllib.load(fh)["build-system"]["build-backend"] == "hatchling.build"
    files = [str(f) for f in (Path(torqueforge.web.__file__).parent / "static").iterdir()]
    assert len(files) == 5
    assert subprocess.run(["git", "check-ignore", *files], cwd=ROOT, capture_output=True,
                          check=False).returncode == 1


# ---------------------------------------------------------------------------------------------- runs
def test_run_without_an_analysis_and_unknown_ones(page):
    assert "nonsense" in page.json("POST", "/api/run", {"analyses": ["nonsense"]}, 422)["error"]
    page.set(run_rotation=False)
    assert "at least one analysis" in page.json("POST", "/api/run", {}, 422)["error"]
    assert page.json("GET", "/api/run/events")["state"] == "idle"
    assert page.json("POST", "/api/run/cancel", {})["state"] == "idle"


def test_edits_during_a_run_and_failures(monkeypatch):
    """A run solves the inputs of its start; edits, a second run and an upload meanwhile (without FEMM: the solver is
    a stand-in)."""
    import threading

    from torqueforge.engine import session as engine
    from torqueforge.web.service import Service, ServiceError

    go, seen = threading.Event(), []

    def solver(spec, emit, token):
        seen.append(spec)
        go.wait(30)
        raise RuntimeError("Cancelled." if token.cancelled else "no solver here")

    monkeypatch.setattr(engine, "execute", solver)
    service = Service()
    a, b = service.create(), service.create()
    assert a.start(["static"])["run"]["state"] == "running"
    a.set_values({"stator_outer_radius": 121.0})
    assert a.running and a.state()["running"]
    for refused in (lambda: a.start(["static"]), lambda: b.start(["static"]), lambda: a.load_project("x")):
        with pytest.raises(ServiceError) as e:
            refused()
        assert e.value.status == 409
    assert a.cancel()["stopping"]
    go.set()
    a.run.job.wait(30)
    assert a.events()["state"] == "cancelled"
    assert seen[0].inputs["stator"]["R_out"] == 115.0 and a._machine.get("stator_outer_radius") == 121.0
    assert not Path(seen[0].workdir).exists()
    b.start(["static"])  # the way is free again
    b.run.job.wait(30)
    assert b.events()["state"] == "failed" and b.events()["error"] == "no solver here"
    assert b.results()["rows"] == []


def test_axial_3d_run_and_its_project(axial):
    """A coarse 3D solution over HTTP: progress, key figures, table, and the project with the results."""
    axial.set(slots=12, pole_pairs=5, model="fem3d", mesh_3d_quality="coarse", processes_3d=1)
    answer = axial.json("POST", "/api/run", {"analyses": ["static"]}, 202)
    assert answer["run"]["state"] == "running"
    assert axial.json("POST", "/api/type", {"class": "radial"}, 409)["error"]
    run = axial.wait(400)
    assert run["state"] == "done" and all(p["done"] == p["total"] for p in run["parts"]), run
    r = axial.json("GET", "/api/results")
    assert r["current"] and r["rows"] and r["metrics"]["static_torque"] > 1
    assert r["figures"][0] == {"label": "Torque, single position", "value": r["metrics"]["static_torque"], "unit": "Nm"}
    data = axial.request("GET", "/api/project")[1]
    axial.set(air_gap=1.2)
    r2 = axial.json("GET", "/api/results")
    assert r2["stored"] and not r2["current"] and r2["charts"] == []
    axial.upload(data)
    assert axial.json("GET", "/api/results")["metrics"]["static_torque"] == pytest.approx(r["metrics"]["static_torque"])


def test_a_3d_run_can_be_stopped(axial):
    axial.set(slots=12, pole_pairs=5, model="fem3d", processes_3d=1)
    axial.json("POST", "/api/run", {"analyses": ["rotation"]}, 202)
    axial.json("POST", "/api/run/cancel", {})
    assert axial.wait(60)["state"] == "cancelled"
    assert axial.json("GET", "/api/results")["rows"] == []


def _femm_available() -> bool:
    from .test_femm_model import _femm_available as available

    return available()


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_static_run_equals_a_direct_session(page, tmp_path):
    answer = page.json("POST", "/api/run", {"analyses": ["static"]}, 202)
    assert answer["run"]["state"] == "running" and by_name(answer["changed"])["run_static"]["value"] is True
    page.set(stator_outer_radius=121.0)  # an edit during the run: its results belong to the inputs before
    run = page.wait()
    assert run["state"] == "done", run
    assert [e["type"] for e in run["events"]][-1] == "finished" and run["parts"][0]["part"] == "static"
    r = page.json("GET", "/api/results")
    assert r["stored"] and not r["current"] and r["rows"] == []
    page.set(stator_outer_radius=115.0)
    r = page.json("GET", "/api/results")
    direct = Session("ipmsm_v")
    direct.run("static", femm_window=False, workdir=str(tmp_path))
    assert r["current"] and r["metrics"]["static_torque"] == pytest.approx(direct.metrics()["static_torque"], rel=1e-9)
    assert [row[:2] for row in r["rows"]] == [list(row[:2]) for row in direct.results.summary()]
    again = page.json("POST", "/api/run", {}, 202)["run"]
    assert again["state"] == "done" and "stored" in again["text"]
    data = page.request("GET", "/api/project")[1]  # the project file carries the results
    other = Client(f"http://{page.host}:{page.port}/#token={page.token}")
    other.open()
    other.upload(data)
    assert other.json("GET", "/api/results")["metrics"] == pytest.approx(r["metrics"])


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_charts_of_a_rotation(page):
    page.set(rotation_span="sixth", rotation_steps_per_60deg=6, femm_processes_mode="manual", femm_processes=2)
    page.json("POST", "/api/run", {"analyses": ["rotation"]}, 202)
    assert page.wait()["state"] == "done"
    r = page.json("GET", "/api/results")
    charts = {c["id"]: c for c in r["charts"]}
    assert set(charts) == {"rotation_torque", "rotation_flux", "rotation_voltage"}
    torque = charts["rotation_torque"]["series"][0]["y"]
    assert sum(torque) / len(torque) == pytest.approx(r["metrics"]["torque_mean"], rel=1e-4)
    assert [s["name"] for s in charts["rotation_voltage"]["series"]] == ["Phase A", "Phase B", "Phase C"]
    assert "Mean torque" in [f["label"] for f in r["figures"]]


def test_advice_about_the_operating_point_is_part_of_every_answer():
    from torqueforge.web.service import Service

    w = Service().create()
    assert w.state()["advice"] == []
    top = next(d["value"] for d in w.state()["inputs"] if d["name"] == "max_phase_current")
    answer = w.set_values({"phase_current": 2 * top})
    assert any("above the drive limit" in a for a in answer["advice"]) and answer["check"] == []
