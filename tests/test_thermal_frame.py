"""Bearings with their own dimensions and end caps in radial rings: the inputs of
Geometry › Thermal (stored in the project section "cooling"), the network, the notes, the 3D frame and the tab."""

from __future__ import annotations

import itertools
import math
import os

import pytest

LOSSES = {"p_cu": 500.0, "p_fe_teeth": 100.0, "p_fe_yoke": 80.0, "p_fe_rot": 20.0, "p_pm": 10.0}


def _setup(type_id="ipmsm_v", **cool):
    from torqueforge.api import Model
    from torqueforge.thermal.setup import thermal_setup

    m = Model(type_id)
    if cool:
        m.set_cooling(**cool)
    return thermal_setup(m._inp)


def _solve(ts, speed=4000.0):
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_analytic import analytic_section

    sec, blocks = analytic_section(ts)
    temps = None
    for _ in range(3):
        net, info = build(ts, sec, blocks, speed, LOSSES, temps)
        temps = net.steady()
    return net, info, temps


def test_automatic_bearing_is_the_earlier_one():
    """0 = automatic: d = shaft diameter, D = 1.8·d, B = 0.3·d (at least 10 mm) – both sides alike."""
    from torqueforge.thermal.builder import frame_dims

    ts = _setup()
    fd = frame_dims(ts)
    for side in ("DE", "NDE"):
        b = fd["bearings"][side]
        assert b["r_seat"] == pytest.approx(fd["r_shaft"])
        assert b["r_out"] == pytest.approx(1.8 * fd["r_shaft"])
        assert b["w"] == pytest.approx(max(0.6 * fd["r_shaft"], 10e-3))
        assert len(fd["rings"][side]) == 4 + 1  # default: 4 rings
        assert fd["rings"][side][0] == pytest.approx(b["r_out"])
        assert fd["rings"][side][-1] == pytest.approx(fd["r_hous_in"])
    assert fd["notes"] == []


def test_bearing_inputs_per_side():
    from torqueforge.thermal.builder import frame_dims

    ts = _setup(th_b_d_de=30.0, th_b_od_de=62.0, th_b_w_de=16.0)
    fd = frame_dims(ts)
    for side in ("DE", "NDE"):  # NDE like DE (the default)
        assert fd["bearings"][side] == pytest.approx({"r_seat": 15e-3, "r_out": 31e-3, "w": 16e-3})
    fd = frame_dims(_setup(th_b_d_de=30.0, th_b_od_de=62.0, th_b_w_de=16.0, th_b_same=False, th_b_d_nde=25.0,
                           th_b_od_nde=52.0, th_b_w_nde=15.0))
    assert fd["bearings"]["DE"]["r_out"] == pytest.approx(31e-3)
    assert fd["bearings"]["NDE"] == pytest.approx({"r_seat": 12.5e-3, "r_out": 26e-3, "w": 15e-3})
    assert fd["rings"]["NDE"][0] == pytest.approx(26e-3)
    _, _, temps = _solve(_setup(th_b_same=False, th_b_d_nde=25.0, th_b_od_nde=52.0, th_b_w_nde=15.0))
    assert {"bearing.DE", "bearing.NDE", "end_cap.NDE.0", "end_cap.NDE.3"} <= set(temps)


def test_bearing_inputs_out_of_range_give_notes():
    from torqueforge.thermal.builder import frame_dims

    ts = _setup()
    r_shaft = frame_dims(ts)["r_shaft"]
    fd = frame_dims(_setup(th_b_d_de=2e3 * r_shaft + 10.0, th_b_od_de=5000.0 / 2))
    b = fd["bearings"]["DE"]
    assert b["r_seat"] == pytest.approx(r_shaft) and b["r_out"] <= 0.95 * fd["r_hous_in"] + 1e-12
    assert any("larger than the shaft" in n for n in fd["notes"])
    assert any("does not fit" in n for n in fd["notes"])


def test_end_cap_rings_divide_the_radial_resistance_exactly():
    """The radial path bearing seat → housing wall is ln(r_j/r_bo)/(2π·k·t) for any number of rings: the ring nodes
    sit at √(r_k·r_k+1), so the pieces add up exactly; capacities and the inner / outer faces add up to the plate's."""
    from torqueforge.thermal.builder import frame_dims

    def chain(n):
        ts = _setup(th_ec_rings=n)
        net, _, _ = _solve(ts)
        r = sum(1.0 / g for a, b, g, lab in net.links
                if lab in ("bearing – end cap", "end cap radial", "housing – end cap")
                and (a == "bearing.DE" or a.startswith("end_cap.DE.")))
        cap = sum(c for name, c in zip(net.names, net.cap, strict=True) if name.startswith("end_cap.DE."))
        amb = sum(g for a, b, g, lab in net.links if lab == "end cap DE – ambient")
        return ts, r, cap, amb

    ts1, r1, c1, a1 = chain(1)
    _, r6, c6, a6 = chain(6)
    assert r6 == pytest.approx(r1, rel=1e-9)
    assert c6 == pytest.approx(c1, rel=1e-9)
    fd = frame_dims(ts1)
    k, t = ts1.housing.k, fd["t_ec"]
    r_bo = fd["bearings"]["DE"]["r_out"]
    r_j = fd["r_hous_in"]
    assert c1 == pytest.approx(ts1.housing.rho_cp * math.pi * (fd["r_hous_out"] ** 2 - r_bo ** 2) * t)
    assert r1 > math.log(r_j / r_bo) / (2 * math.pi * k * t)  # (+ the bearing gap and the axial part)
    assert a6 == pytest.approx(a1, rel=0.05)  # the ambient: h of each ring at its own temperature


def test_bearing_loss_flows_out_through_the_rings():
    """A bearing loss: the bearing is the hottest of its path and the rings fall off outward; more rings converge."""
    net, _, t = _solve(_setup(th_p_bearing=200.0, th_n_ref=4000.0, th_ec_rings=6))
    rings = [t[f"end_cap.DE.{k}"] for k in range(6)]
    assert t["bearing.DE"] > rings[0]
    assert all(a > b for a, b in itertools.pairwise(rings))
    assert net.balance(t) < 1e-6
    t_b = {n: _solve(_setup(th_p_bearing=200.0, th_n_ref=4000.0, th_ec_rings=n))[2]["bearing.DE"] for n in (1, 4, 12)}
    assert abs(t_b[12] - t_b[4]) < abs(t_b[12] - t_b[1])


def test_3d_frame_uses_the_bearing_and_ring_dimensions():
    from torqueforge.api import Model
    from torqueforge.thermal.setup import thermal_setup
    from torqueforge3d.frame3d import frame_dims_of, frame_parts
    from torqueforge3d.thermal3d import _spec_values

    m = Model("ipmsm_v").set_cooling(th_b_d_de=30.0, th_b_od_de=62.0, th_b_w_de=16.0, th_ec_rings=3)
    dims = frame_dims_of(thermal_setup(m._inp))
    assert dims.bearings["DE"]["r_out"] == pytest.approx(31.0)
    parts = frame_parts(dims, 0.0, 360.0, shaft_in_model=True)
    caps = [e for e in parts if e.key == "end_caps" and e.move == "cap_DE"]
    assert caps and all(e.temp["kind"] == "radial" for e in caps)
    assert [n for _, n in caps[0].temp["profile"]] == [f"end_cap.DE.{k}" for k in range(3)]
    bearing_r = [e.polygon.bounds[2] for e in parts if e.key == "bearings" and e.polygon is not None
                 and e.move == "cap_DE"]
    assert max(bearing_r) == pytest.approx(31.0, abs=0.05)
    shaft = [e for e in parts if e.key == "rotor_shaft"]
    assert min(e.polygon.bounds[2] for e in shaft) == pytest.approx(15.0, abs=0.05)  # stepped down to the seat
    temps = {"end_cap.DE.0": 90.0, "end_cap.DE.1": 80.0, "end_cap.DE.2": 70.0}
    rho = [r for r, _ in caps[0].temp["profile"]]
    pts = [[rho[0], 0.0, 0.0], [0.0, 0.5 * (rho[0] + rho[1]), 0.0], [rho[2] + 5.0, 0.0, 0.0]]
    import numpy as np

    v = _spec_values(caps[0].temp, np.array(pts), temps)
    assert v[0] == pytest.approx(90.0) and 80.0 < v[1] < 90.0 and v[2] == pytest.approx(70.0)


# ------------------------------------------------------------------------------------------------ GUI
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def win():
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.close()


def test_thermal_tab_under_geometry(win):
    tabs = win.geo_tabs
    titles = [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]
    assert titles[-1] == "Thermal"
    vals = win.cool_form.values()
    for key in ("th_h_thick", "th_endcap", "th_ec_rings", "th_b_d_de", "th_b_same", "th_b_w_nde"):
        assert key in vals
    win.cool_form.set_values({"th_b_d_de": 35.0, "th_ec_rings": 5})
    assert win.cool_form.values()["th_b_d_de"] == 35.0
    form = next(f for f in win.frame_forms if "th_b_d_nde" in f._params)
    win.cool_form.update_visibility(win.cool_form.values() | {"th_b_same": True})
    assert not form._layout.isRowVisible(form._rows["th_b_d_nde"])
    win.cool_form.update_visibility(win.cool_form.values() | {"th_b_same": False})
    assert form._layout.isRowVisible(form._rows["th_b_d_nde"])


def test_thermal_tab_shows_the_axial_section(win):
    """In Geometry › Thermal the drawing is the axial section with the dimensions of the tab (live, the hovered
    field emphasised); the other sub-tabs show the cross-section again."""
    from torqueforge.thermal.frame_section import HIGHLIGHT

    win.geo_tabs.setCurrentWidget(win.frame_page)
    assert win.frame_view_active()
    assert "axial section" in win.ax.get_title().lower()
    win.cool_form.set_values({"th_endcap": 20.0})
    win.on_cooling_changed()
    assert any(t.get_text() == "t = 20" for t in win.ax.texts)
    win._set_frame_highlight(hover="th_endcap")
    hl = [t.get_text() for t in win.ax.texts if t.get_color() == HIGHLIGHT]
    assert hl == ["t = 20"]
    win._set_frame_highlight(hover="")
    assert not [t for t in win.ax.texts if t.get_color() == HIGHLIGHT]
    win.geo_tabs.setCurrentIndex(0)
    assert not win.frame_view_active()
    assert "IPMSM" in win.ax.get_title()  # the cross-section again


def test_axial_section_of_every_single_gap_machine():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from torqueforge.api import Model
    from torqueforge.thermal.frame_section import plot_frame_section
    from torqueforge.thermal.setup import thermal_setup

    for tid in ("ipmsm_v", "outer_spmsm", "eesm"):
        fig, ax = plt.subplots()
        notes = plot_frame_section(ax, thermal_setup(Model(tid).set_cooling(th_b_od_de=2500.0)._inp))
        assert ax.patches and any("does not fit" in n for n in notes)
        plt.close(fig)


@pytest.mark.parametrize("type_id,cool", [("eesm", {"th_oil": True, "th_shaft_cool": True, "th_p_bearing": 40.0}),
                                          ("outer_spmsm", {"th_jacket": False}), ("ipmsm_v", {})])
def test_network_view_is_orderly(type_id, cool):
    """The network view: every flow runs horizontally / vertically (columns, bars and
    lanes – nothing across the schematic); the ambient is shown."""
    from types import SimpleNamespace

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from torqueforge.thermal import plots as tp
    from torqueforge.thermal.analysis import Solver
    from torqueforge.thermal.section_analytic import analytic_section

    ts = _setup(type_id, **cool)
    sec, blocks = analytic_section(ts)
    th = SimpleNamespace(point=SimpleNamespace(speed_rpm=6000.0, losses=LOSSES | {"p_field": 200.0}), setup=ts,
                         model="network (analytic cross-section)")
    fig = Figure(figsize=(11, 7.5))
    tp.plot_network(fig, th, Solver(ts, sec, blocks))
    ax = fig.axes[0]
    assert ax.lines
    for ln in ax.lines:
        x, y = ln.get_data()
        for i in range(len(x) - 1):
            assert abs(x[i + 1] - x[i]) < 1e-9 or abs(y[i + 1] - y[i]) < 1e-9, (type_id, list(zip(x, y)))
    texts = [t.get_text() for t in ax.texts]
    assert any(t.startswith("Ambient") for t in texts)
    assert any(t.startswith("Housing") or t.startswith("Hub") for t in texts) or type_id == "outer_spmsm"


def _detail_inputs(type_id):
    from types import SimpleNamespace

    from torqueforge.thermal.analysis import Solver
    from torqueforge.thermal.section_analytic import analytic_section

    ts = _setup(type_id)
    sec, blocks = analytic_section(ts)
    loss = LOSSES | {"p_field": 200.0}
    th = SimpleNamespace(point=SimpleNamespace(speed_rpm=4000.0, losses=loss), setup=ts, section=None,
                         model="network (analytic cross-section)")
    return th, Solver(ts, sec, blocks)


@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "outer_spmsm"])
def test_section_flows_balance(type_id):
    """Inside the cross-section: the flows of every node sum to the heat it gives into the
    section (exact), internal nodes to zero."""
    import numpy as np

    from torqueforge.thermal.section_flows import section_flows

    th, solver = _detail_inputs(type_id)
    net, temps, _ = solver.steady(4000.0, th.point.losses)
    nodes, flows, kind = section_flows(net, temps, solver.sec)
    assert kind == "analytic" and flows
    into: dict[str, float] = {}
    for nm, g, lab in net.blocks:
        if lab == "cross-section (analytic)":
            for x, q in zip(nm, g @ np.array([temps[n] for n in nm]), strict=True):
                b = x.rsplit(".", 1)[0]
                into[b] = into.get(b, 0.0) + q
    out: dict[str, float] = {}
    for (a, b), q in flows.items():
        out[a] = out.get(a, 0.0) + q
        out[b] = out.get(b, 0.0) - q
    for n, q in into.items():
        assert out.get(n, 0.0) == pytest.approx(q, abs=1e-6 * max(1.0, abs(q)))
    assert out.get("yoke_teeth", 0.0) == pytest.approx(0.0, abs=1e-6)
    assert "stator_yoke" in nodes and "stator_back" in nodes


def test_section_detail_view_and_click():
    """The detail view draws the radial chain; a pick on the section bar of the network view opens it and the back
    link returns."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backend_bases import MouseEvent, PickEvent
    from matplotlib.figure import Figure

    from torqueforge.thermal import plots as tp

    th, solver = _detail_inputs("eesm")
    fig = Figure(figsize=(11, 7.5))
    tp.plot_network(fig, th, solver)
    bar = next(a for a in fig.axes[0].patches if a.get_gid() == tp.GID_SECTION)
    fig.canvas.callbacks.process("pick_event", PickEvent("pick_event", fig.canvas, MouseEvent("button_press_event", fig.canvas, 0, 0), bar))
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any(t.startswith("Tooth root") for t in texts) and any(t.startswith("Pole separator") for t in texts)
    for ln in fig.axes[0].lines:  # orderly: horizontal / vertical segments only
        x, y = ln.get_data()
        for i in range(len(x) - 1):
            assert abs(x[i + 1] - x[i]) < 1e-9 or abs(y[i + 1] - y[i]) < 1e-9
    back = next(t for t in fig.axes[0].texts if t.get_gid() == tp.GID_BACK)
    fig.canvas.callbacks.process("pick_event", PickEvent("pick_event", fig.canvas, MouseEvent("button_press_event", fig.canvas, 0, 0), back))
    assert any(t.get_text().startswith("Cross-section") for t in fig.axes[0].texts)


@pytest.mark.skipif(not __import__("torqueforge.femm.locate", fromlist=["x"]).find_femm_dir(),
                    reason="FEMM 5 not installed")
def test_fe_section_flows_balance():
    """FE section: the heat across the region interfaces sums, for every region and surface, to the heat it gives
    into the section (the nodal residuals are exact and conservative)."""
    import numpy as np

    from torqueforge.api import Model
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_fe import solve_section
    from torqueforge.thermal.section_flows import section_flows

    m = Model("eesm")
    ts = _setup("eesm")
    sec = solve_section(m.femm_model(), ts.specs())
    assert sec.flow_pairs and sec.flow_op is not None
    temps = None
    for _ in range(3):
        net, _ = build(ts, sec, None, 4000.0, LOSSES | {"p_field": 200.0}, temps)
        temps = net.steady()
    _, flows, kind = section_flows(net, temps, sec)
    assert kind == "FE"
    into: dict[str, float] = {}
    for nm, g, lab in net.blocks:
        if lab == "cross-section (FE)":
            for x, q in zip(nm, g @ np.array([temps[n] for n in nm]), strict=True):
                b = x.rsplit(".", 1)[0]
                into[b] = into.get(b, 0.0) + q
    out: dict[str, float] = {}
    for (a, b), q in flows.items():
        out[a] = out.get(a, 0.0) + q
        out[b] = out.get(b, 0.0) - q
    for n, q in into.items():
        assert out.get(n, 0.0) == pytest.approx(q, abs=1e-3 * max(1.0, abs(q)))
    assert ("field", "rotor_iron") in flows and ("separator", "field") in flows or ("field", "separator") in flows
