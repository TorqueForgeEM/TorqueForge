"""Thermal model: network core (exact steady / transient), analytic elements, correlations, the machine network and
the FE cross-section."""

from __future__ import annotations

import math

import numpy as np
import pytest

from torqueforge.thermal import correlations as cr
from torqueforge.thermal import props
from torqueforge.thermal.network import Network
from torqueforge.thermal.section_analytic import radial_block, slab_block


def _femm_available() -> bool:
    try:
        from torqueforge.femm.locate import find_femm_dir

        return find_femm_dir() is not None
    except Exception:  # noqa: BLE001
        return False


femm = pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")


# ------------------------------------------------------------------------------------------------ network core
def test_series_chain_and_balance():
    net = Network()
    net.fixed("amb", 20.0)
    net.node("a", 1.0)
    net.node("b", 0.0)  # no capacity: eliminated in the transient
    net.resistance("a", "b", 2.0)
    net.resistance("b", "amb", 3.0)
    net.source("a", 10.0)
    t = net.steady()
    assert t["a"] == pytest.approx(20 + 10 * 5)
    assert t["b"] == pytest.approx(20 + 10 * 3)
    assert net.balance(t) < 1e-9


def test_controlled_source_follows_another_node():
    """A source at one node with R(T) of another: the same as moving that node's own linear source there."""
    def net_of(where: str):
        net = Network()
        net.fixed("amb", 20.0)
        net.node("w", 1.0)
        net.node("x", 1.0)
        net.resistance("w", "x", 0.5)
        net.resistance("x", "amb", 1.0)
        net.linear_source("w", 100.0, 0.004, 20.0)
        if where == "x":
            net.controlled_source("x", "w", 30.0, 0.004, 20.0)
        else:
            net.linear_source("w", 30.0, 0.004, 20.0)
        return net
    t_x, t_w = net_of("x").steady(), net_of("w").steady()
    # the heat leaving to the ambient: both sources at the temperature of w
    p = lambda t: 130.0 * (1 + 0.004 * (t["w"] - 20.0))
    assert (t_x["x"] - 20.0) / 1.0 == pytest.approx(p(t_x))
    assert (t_w["x"] - 20.0) / 1.0 == pytest.approx(p(t_w))
    net = net_of("x")
    assert net.balance(t_x) < 1e-9 and net.total_source(t_x) == pytest.approx(p(t_x))
    assert net.source_at("x", t_x) == pytest.approx(30.0 * (1 + 0.004 * (t_x["w"] - 20.0)))


def test_transient_exact_rc():
    """One node: T(t) = T∞ + (T0 − T∞)·e^(−t/RC) – the step is exact for any step length."""
    r, c, p = 0.5, 400.0, 30.0
    net = Network()
    net.fixed("amb", 40.0)
    net.node("m", c)
    net.node("x", 0.0)
    net.resistance("m", "x", r / 2)
    net.resistance("x", "amb", r / 2)
    net.source("m", p)
    temps = {"m": 40.0, "x": 40.0}
    for h in (1.0, 37.0, 500.0):
        temps = net.step(temps, h)
    t = 538.0
    exact = 40 + p * r * (1 - math.exp(-t / (r * c)))
    assert temps["m"] == pytest.approx(exact, rel=1e-10)


def test_transient_matches_fine_euler():
    rng = np.random.default_rng(1)
    net = Network()
    net.fixed("amb", 25.0)
    names = [net.node(f"n{i}", float(rng.uniform(50, 500))) for i in range(6)]
    for i in range(5):
        net.resistance(names[i], names[i + 1], float(rng.uniform(0.1, 1.0)))
    net.resistance(names[0], "amb", 0.3)
    net.resistance(names[3], "amb", 0.7)
    for n in names:
        net.source(n, float(rng.uniform(0, 20)))
    t0 = {n: 25.0 for n in names}
    exact = net.step(t0, 120.0)
    m, s = net.assemble()
    c = np.asarray(net.cap)
    x = np.full(6, 25.0)
    dt = 1e-3
    for _ in range(int(120 / dt)):
        x = x + dt * (s - m @ x) / c
    assert np.allclose([exact[n] for n in names], x, atol=2e-3)


def test_linear_copper_source():
    """P = P_ref·(1 + α(T − T_ref)) folded into the matrix: the steady state is the fixed point."""
    net = Network()
    net.fixed("amb", 40.0)
    net.node("w", 1.0)
    net.resistance("w", "amb", 0.1)
    net.linear_source("w", 500.0, 0.00393, 100.0)
    t = net.steady()["w"]
    p = 500 * (1 + 0.00393 * (t - 100))
    assert t == pytest.approx(40 + 0.1 * p, rel=1e-12)


def test_advection_energy():
    """A coolant chain takes up exactly the heat it is given: outlet = inlet + P/(ṁc_p)."""
    net = Network()
    net.fixed("in", 60.0)
    prev = "in"
    for i in range(5):
        net.node(f"c{i}", 1.0)
        net.flow(prev, f"c{i}", 200.0)
        net.node(f"w{i}", 1.0)
        net.resistance(f"w{i}", f"c{i}", 0.05)
        net.source(f"w{i}", 100.0)
        prev = f"c{i}"
    t = net.steady()
    assert t["c4"] == pytest.approx(60 + 500 / 200.0)


# ------------------------------------------------------------------------------------------------ analytic elements
def test_slab_block_is_mellor_t():
    """Bar with uniform generation Q and both ends at 0: mean = Q·R/12, each end takes Q/2."""
    blk = slab_block(0.1, 1e-4, 20.0)
    r = 0.1 / (20.0 * 1e-4)
    net = Network()
    net.fixed("e0", 0.0)
    net.fixed("e1", 0.0)
    net.node("m", 1.0)
    net.block(["m", "e0", "e1"], blk)
    net.source("m", 12.0)
    t = net.steady()
    assert t["m"] == pytest.approx(12.0 * r / 12)


def test_axial_chain_exact_for_any_slices():
    """The builder's axial scheme (half-slice resistances to a centre node and the −R/6 branch to the mean) gives
    the exact mean temperature of a bar with uniform generation for every number of slices."""
    length, area, k, q = 0.2, 2e-4, 5.0, 40.0
    r_total = length / (k * area)
    for n in (1, 2, 5, 9):
        r_s = r_total / n
        net = Network()
        net.fixed("de", 0.0)
        net.fixed("nde", 0.0)
        for s in range(n):
            net.node(f"m{s}", 1.0)
            net.node(f"c{s}", 0.0)
            net.link(f"m{s}", f"c{s}", -6.0 / r_s)
            net.source(f"m{s}", q / n)
            if s:
                net.resistance(f"c{s - 1}", f"c{s}", r_s)
        net.resistance("c0", "de", r_s / 2)
        net.resistance(f"c{n - 1}", "nde", r_s / 2)
        t = net.steady()
        mean = np.mean([t[f"m{s}"] for s in range(n)])
        assert mean == pytest.approx(q * r_total / 12, rel=1e-10)


def test_radial_block_conduction_and_mean():
    a, b, k = 0.02, 0.05, 30.0
    blk = radial_block(a, b, k)
    g = 2 * math.pi * k / math.log(b / a)
    assert np.allclose(blk.sum(axis=1), 0.0, atol=1e-9)
    # without heat the mean node is passive: between the surfaces only the conduction 2πk/ln(b/a)
    net = Network()
    net.fixed("i", 1.0)
    net.fixed("o", 0.0)
    net.node("m", 1.0)
    net.block(["m", "i", "o"], blk)
    t = net.steady()
    flow_in = blk[1] @ np.array([t["m"], 1.0, 0.0])  # heat leaving the inner surface node into the block
    assert flow_in == pytest.approx(g, rel=1e-9)
    # uniform generation q, both surfaces at 0: mean from the closed solution, integrated numerically
    qv = 1e5
    area = math.pi * (b * b - a * a)
    net = Network()
    net.fixed("i", 0.0)
    net.fixed("o", 0.0)
    net.node("m", 1.0)
    net.block(["m", "i", "o"], blk)
    net.source("m", qv * area)
    tm = net.steady()["m"]
    c1 = (qv * (b * b - a * a) / (4 * k)) / math.log(b / a)
    r = np.linspace(a, b, 200001)
    temp = -qv * (r * r - a * a) / (4 * k) + c1 * np.log(r / a)
    mean = np.trapezoid(temp * r, r) / np.trapezoid(r, r)
    assert tm == pytest.approx(mean, rel=1e-6)


# ------------------------------------------------------------------------------------------------ properties, correlations
def test_field_block_cuboid():
    """Field coil sides as cuboids: without the pole shoe over the coil both directions are one-sided slabs
    (mean − face = l/(3kA) plus the liner), the pole shoe adds a second face in the depth direction."""
    from types import SimpleNamespace

    from torqueforge.thermal.section_analytic import field_block

    k, h, w, d = 0.6, 800.0, 0.012, 0.03

    def ts(cover):
        return SimpleNamespace(poles=4, field_coil=(w, d, cover), cu_fill_field=0.5, field_conductor="copper",
                               k_slot=lambda fill, cond: k, h_liner=h)

    area = 8 * w * d
    g0 = field_block(ts(0.0), area)[0, 0]
    r_x = w / (3 * k * d) + 1 / (h * d)
    r_y = d / (3 * k * w) + 1 / (h * w)
    assert g0 == pytest.approx(8 * (1 / r_x + 1 / r_y), rel=1e-12)
    g1 = field_block(ts(w), area)[0, 0]
    r_y2 = d / (12 * k * w) + 1 / (2 * h * w)  # symmetric slab cooled on both faces
    assert g1 == pytest.approx(8 * (1 / r_x + 1 / r_y2), rel=1e-12)


def test_air_and_liquids():
    a = props.air(20.0)
    assert a.k == pytest.approx(0.0257, rel=0.02)
    assert a.nu == pytest.approx(1.51e-5, rel=0.03)
    w = props.fluid("water", 20.0)
    assert w.k == pytest.approx(0.598, rel=0.02)
    assert props.fluid("wg50", 60.0).cp < w.cp


def test_lamination_axial_conductivity():
    k = props.lamination_axial_k(28.0, 0.97, 0.07)
    assert 1.0 < k < 3.0  # Staton: 1–3 W/(m·K) along a stack of insulated laminations


def test_airgap_conduction_at_rest():
    k_eff, d = cr.airgap_k_eff(0.0, 0.05, 1e-3, 60.0)
    assert d["Nu"] == 2.0
    assert k_eff == pytest.approx(props.air(60.0).k)


def test_airgap_turbulent_rises():
    lo, _ = cr.airgap_k_eff(100.0, 0.05, 1e-3, 60.0)
    hi, d = cr.airgap_k_eff(2000.0, 0.05, 1e-3, 60.0)
    assert hi > lo
    assert d["regime"] in ("Taylor vortices", "turbulent")


def test_duct_limits():
    assert cr.duct_nusselt(500.0, 7.0, 0.01, 100.0) == pytest.approx(3.66, rel=0.05)  # laminar, developed
    nu_t = cr.duct_nusselt(5e4, 5.0, 0.01, 10.0)
    dittus = 0.023 * 5e4 ** 0.8 * 5.0 ** 0.4
    assert nu_t == pytest.approx(dittus, rel=0.25)


def test_end_space_models():
    for name, (_, k1, k2, k3) in cr.END_SPACE_MODELS.items():
        assert cr.end_space_h(0.0, k1, k2, k3) == pytest.approx(k1), name
        assert cr.end_space_h(20.0, k1, k2, k3) > k1


# ------------------------------------------------------------------------------------------------ machine network
@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "outer_spmsm"])
def test_machine_network_balance(type_id):
    from torqueforge.api import Model
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    ts = thermal_setup(Model(type_id)._inp)
    sec, blocks = analytic_section(ts)
    losses = {"p_cu": 500.0, "p_field": 100.0, "p_fe_teeth": 100.0, "p_fe_yoke": 80.0, "p_fe_rot": 20.0,
              "p_pm": 10.0}
    temps = None
    for _ in range(3):
        net, info = build(ts, sec, blocks, 4000.0, losses, temps)
        temps = net.steady()
    assert net.balance(temps) < 1e-6
    hot = max(v for k, v in temps.items() if net.groups.get(k) in ("winding", "end winding"))
    assert hot > float(ts.cool["th_j_inlet"])
    assert min(temps.values()) >= min(float(ts.cool["th_ambient"]), float(ts.cool["th_j_inlet"])) - 1e-6
    # every watt leaves through the boundaries (jacket outlet heat-up + ambient links)
    jet = info["jacket"]["mcp"] * (temps[f"jacket.{info['slices'] - 1}"] - float(ts.cool["th_j_inlet"]))
    amb = sum(g * (temps[a] - temps[b]) for a, b, g, _ in net.links if b == "ambient")
    assert jet + amb == pytest.approx(net.total_source(temps), rel=1e-6)


def test_end_space_factors_per_surface():
    """The factors on h act on their own surfaces only: 0 removes the links, the field end winding then runs
    hotter and the stator end winding hardly changes; all four at 0 is refused."""
    from torqueforge.api import Model
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    losses = {"p_cu": 500.0, "p_field": 300.0, "p_fe_teeth": 100.0, "p_fe_yoke": 80.0, "p_fe_rot": 20.0}

    def run(**factors):
        m = Model("eesm").set_cooling(**factors)
        ts = thermal_setup(m._inp)
        sec, blocks = analytic_section(ts)
        net, info = build(ts, sec, blocks, 4000.0, losses, None)
        return net, net.steady()

    net0, t0 = run()
    net1, t1 = run(end_space_factor_field_end_windings=0.0)
    labels = {lab for *_, lab in net1.links}
    assert "field end winding – end-space air" in {lab for *_, lab in net0.links}
    assert "field end winding – end-space air" not in labels and "end winding – end-space air" in labels
    assert t1["field_end.DE"] > t0["field_end.DE"] + 5.0
    assert abs(t1["end_winding.DE"] - t0["end_winding.DE"]) < 0.2 * (t1["field_end.DE"] - t0["field_end.DE"])
    net2, _ = run(end_space_factor_rotor=0.0)
    assert not any(lab in ("rotor_iron face – end-space air", "shaft – end-space air") for *_, lab in net2.links)
    assert "stator_yoke face – end-space air" in {lab for *_, lab in net2.links}
    _, t3 = run(end_space_factor_end_windings=2.0)
    assert t3["end_winding.DE"] < t0["end_winding.DE"]
    with pytest.raises(ValueError, match="every factor"):
        run(end_space_factor_end_windings=0.0, end_space_factor_field_end_windings=0.0, end_space_factor_rotor=0.0,
            end_space_factor_housing=0.0)


def test_setup_inputs_are_live():
    """Cooling inputs change the network, not the electromagnetic fingerprint."""
    from torqueforge import core
    from torqueforge.api import Model

    m = Model("ipmsm_v")
    sig = core.signature_of(m._inp)
    m.set_cooling(water_jacket_flow=20.0, winding_temperature_limit=155.0)
    assert core.signature_of(m._inp) == sig
    assert m._inp["cooling"]["th_j_flow"] == 20.0


def test_thermal_part_fingerprint_follows_conductivities():
    from torqueforge import core
    from torqueforge.api import Model

    m = Model("ipmsm_v")
    m.set_analyses(run_thermal=True)
    a = core.part_signatures(m._inp, ("thermal",))["thermal"]
    m.set_cooling(water_jacket_flow=20.0)  # not in the cross-section
    assert core.part_signatures(m._inp, ("thermal",))["thermal"] == a
    m.set_cooling(lamination_conductivity=22.0)
    assert core.part_signatures(m._inp, ("thermal",))["thermal"] != a


# ------------------------------------------------------------------------------------------------ FE cross-section
@femm
@pytest.mark.parametrize("type_id", ["ipmsm_v", "outer_spmsm", "eesm"])
def test_section_fe_reduction(type_id):
    from torqueforge.api import Model
    from torqueforge.thermal.section_fe import solve_section
    from torqueforge.thermal.setup import thermal_setup

    m = Model(type_id)
    ts = thermal_setup(m._inp)
    sec = solve_section(m.femm_model(), ts.specs())
    g = sec.G
    assert np.allclose(g, g.T)
    assert np.abs(g.sum(axis=1)).max() < 1e-8 * np.abs(g).max()
    assert sec.check["rel"] < 0.02  # FE without interfaces vs FEMM's own solution
    for r in ("winding", "magnets", "field"):
        if ts.areas[r] > 0:
            assert sec.areas[r] == pytest.approx(ts.areas[r], rel=0.02)
    # the air gap is the network's: no still air between the pole faces and the rotor port – the rotor iron is
    # within a few kelvin of the rotor surface for its own heat (conduction in the iron only)
    names = sec.names
    i_r, i_p = names.index("rotor_iron"), names.index("rotor_gap")
    free = [i for i in range(len(names)) if names[i] not in ("stator_back", "stator_gap", "rotor_gap")]
    q = np.zeros(len(names))
    q[i_r] = 1000.0  # W per metre into the rotor iron
    t = np.linalg.solve(g[np.ix_(free, free)], q[free])
    assert t[free.index(i_r)] < 15.0, t[free.index(i_r)]


# ------------------------------------------------------------------------------------------------ meshed conductors
def _conductor_model(shape="round", **analyses):
    from torqueforge.api import Model

    m = Model("ipmsm_v")
    m.update({"conductor_shape": shape}, "winding")
    m.set_analyses(run_thermal=True, thermal_cross_section="conductors", **analyses)
    return m


def test_conductor_layout_of_the_slot_fill():
    from shapely.geometry import Point, Polygon

    from torqueforge import core
    from torqueforge.thermal.setup import thermal_setup

    m = _conductor_model()
    ts = thermal_setup(m._inp)
    c = ts.slot_fill
    assert ts.conductors_meshed and c["shape"] == "round" and c["placed"] == c["turns"] == 10
    slot = Polygon(c["slot"])
    assert all(slot.contains(Point(p).buffer(c["width"] / 2)) for p in c["centers"])
    assert c["fill"] == pytest.approx(ts.cu_fill, rel=1e-3)  # the copper of k_Cu, all of it placed
    sp = ts.specs()
    assert sp["k"]["winding"] == pytest.approx(props.COPPER.k)  # bare copper; the impregnation between
    assert sp["k"]["slot_fill"] == pytest.approx(ts.k_matrix())
    assert sp["k"]["winding_slot"] == pytest.approx(ts.k_slot(ts.cu_fill, ts.conductor))  # (coil sides not drawn)
    assert sp["h_interface"]["slot_fill"] == pytest.approx(ts.h_liner)
    # the conductors re-solve the section: strands in hand, the conductor shape (Windings tab)
    a = core.part_signatures(m._inp, ("thermal",))["thermal"]
    m.update({"strands": 2}, "winding")
    b = core.part_signatures(m._inp, ("thermal",))["thermal"]
    assert b != a and thermal_setup(m._inp).slot_fill["placed"] == 20
    m.update({"conductor_shape": "hairpin"}, "winding")  # (round wire anyway: no parallel slot)
    assert core.part_signatures(m._inp, ("thermal",))["thermal"] == b
    # hairpins need a double layer: the single-layer default meshes round wires (said)
    m2 = _conductor_model("hairpin")
    m2.update({"slot_type": "parallel_slot"}, "stator")
    ts2 = thermal_setup(m2._inp)
    assert ts2.slot_fill["shape"] == "round" and any("double-layer" in n for n in ts2.notes)
    m2.set_coil_span(8)
    m2.update({"turns_per_coil": 5}, "winding")
    ts3 = thermal_setup(m2._inp)
    assert ts3.slot_fill["shape"] == "hairpin" and ts3.slot_fill["placed"] == 10
    # the homogeneous cross-section has none
    m.set_analyses(thermal_cross_section="hybrid")
    assert not thermal_setup(m._inp).conductors_meshed and "slot_fill" not in thermal_setup(m._inp).specs()["k"]


def test_meshed_slots_turn_the_conductors_into_every_slot():
    from torqueforge.thermal.section_fe import label_roles, meshed_slots
    from torqueforge.thermal.setup import thermal_setup

    m = _conductor_model()
    ts = thermal_setup(m._inp)
    fm = m.femm_model()
    roles = label_roles(fm, tuple(ts.yoke_band))
    ms = meshed_slots(fm, roles, ts.slot_fill, len(roles) + 1)
    n_cs = sum(r == "winding" for r in roles)
    assert ms.homogeneous == 0 and ms.slots == 9 and ms.conductors == 90 and len(ms.skip_labels) == n_cs
    cu = [lb for lb in ms.labels if lb[2] == "winding"]
    assert len(cu) == 90 and len({lb[3] for lb in cu}) == 1  # one group: the role follows from it
    assert any(lb[2] == "slot_fill" for lb in ms.labels)
    # the conductors in the slots: between the bore and the slot bottom, each slot's own ten apart
    assert all(sh[1][2] == pytest.approx(ts.slot_fill["width"] / 2) for sh in ms.shapes)
    xy = np.array([sh[1][:2] for sh in ms.shapes])
    radii = np.hypot(xy[:, 0], xy[:, 1])
    assert radii.min() > ts.r_bore * 1e3 and radii.max() < (ts.r_slot_mid + ts.slot_depth / 2) * 1e3
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)) + np.eye(len(xy)) * 1e9
    assert d.min() > ts.slot_fill["width"]  # (bare copper apart: the enamel between)


@femm
def test_section_with_meshed_conductors():
    m = _conductor_model(run_rotation=True)
    m.run(progress=lambda s: None)
    th = m.results.thermal
    sec = th.section
    c = sec.conductors
    assert c["conductors"] == 90 and c["homogeneous"] == 0 and "90 conductors meshed" in th.model
    assert sec.check["rel"] < 0.02  # our assembly with the conductors vs FEMM's own solution
    assert np.allclose(sec.G, sec.G.T)
    # the winding region is the copper; the network takes the slot fill's heat capacity on the slot area
    assert c["area_factor"] == pytest.approx(1 / m.results.thermal.setup.cu_fill, rel=1e-3)
    p = th.point
    assert p.hotspots["winding"] > p.group_mean(("winding",))
    # the Fields view draws the conductors' outlines (round: closed polygons of the bare copper)
    from torqueforge.gui.results_panel import _thermal_field

    fd = _thermal_field(th, None)
    assert len(fd.outlines[1]) == 90 and np.allclose(fd.outlines[1][0][0], fd.outlines[1][0][-1])
    assert len(_thermal_field(th, None, full=True).outlines[1]) == 90 * round(360 / sec.sector_deg)
    # the slot hot spot of the homogeneous winding: above its mean as well (the field takes the heat the network's
    # cross-section block takes, end-winding exchange included)
    m.set_analyses(thermal_cross_section="hybrid")
    m.run(progress=lambda s: None)
    q = m.results.thermal.point
    assert q.hotspots["winding"] > q.group_mean(("winding",))
    assert p.group_mean(("winding",)) > q.group_mean(("winding",))  # copper apart from the slot wall


@femm
def test_ac_excess_among_the_meshed_conductors():
    m = _conductor_model(run_rotation=True)
    m.run(progress=lambda s: None)
    th = m.results.thermal
    sec, sol = th.section, th.solver
    pat = sec.patterns
    assert sec.check["pattern_dev_K"] < 1e-9  # the reduced patterns against the direct FE solution
    assert len(pat["area_share"]) == 10 and pat["area_share"].sum() == pytest.approx(1.0)
    assert np.abs(pat["e"].sum(axis=1)).max() < 1e-9  # a redistribution: no net heat
    loss = dict(th.point.losses) | {"p_cu_ac": 150.0}
    sol.cu_excess = None
    flat = sol.point(3000.0, loss)
    x = np.zeros(10)
    x[0] = 1.0  # all of the excess in the conductor next to the slot opening
    sol.cu_excess = x
    peak = sol.point(3000.0, loss)
    net, t, info = sol.steady(3000.0, loss)
    assert net.balance(t) < 1e-6
    # same heat, moved towards the air gap: the hot spot rises, its place moves to that conductor
    assert peak.hotspots["winding"] > flat.hotspots["winding"] + 0.5
    # the field keeps exactly the region means of the network (patterns have zero mean in every region)
    tri, k = np.asarray(sec.tri), sec.roles.index("winding")
    el = tri[np.asarray(sec.elem_region) == k]
    xy = np.asarray(sec.nodes, float)[:, :2]
    d1, d2 = xy[el[:, 1]] - xy[el[:, 0]], xy[el[:, 2]] - xy[el[:, 0]]
    a = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    mean = float((np.asarray(peak.section_temps)[el].mean(axis=1) * a).sum() / a.sum())
    assert mean == pytest.approx(peak.temps[f"winding.{peak.slice_hot}"], abs=1e-6)


def test_ac_excess_shares_by_coil_side_and_position():
    from types import SimpleNamespace

    from torqueforge.thermal.ac_share import excess_shares

    # AC: 2 slots, two coil sides of 3 conductors; the excess falls from the opening (rank 0) to the bottom
    side = np.array([0, 0, 0, 1, 1, 1] * 2)
    rank = np.array([0, 1, 2, 0, 1, 2] * 2)
    dc = 1.0
    ex = np.array([6.0, 3.0, 1.0, 2.0, 1.0, 0.0] * 2)
    res = SimpleNamespace(per_conductor=dc + ex, side=side, rank=rank, p_dc_active=dc * 12)
    # thermal: the same placement, each conductor its own class
    pat = {"cond_side": [0, 0, 0, 1, 1, 1], "cond_pos": [0, 0.5, 1, 0, 0.5, 1], "cond_class": [0, 1, 2, 3, 4, 5],
           "area_share": np.full(6, 1 / 6)}
    x = excess_shares(pat, SimpleNamespace(result=res))
    assert x == pytest.approx(np.array([6, 3, 1, 2, 1, 0]) / 13)
    # five conductors per side in the thermal slot: interpolated along the coil side; two classes per side
    pat5 = {"cond_side": [0] * 5 + [1] * 5, "cond_pos": list(np.linspace(0, 1, 5)) * 2,
            "cond_class": [0, 0, 1, 1, 1, 2, 2, 3, 3, 3], "area_share": np.array([0.2, 0.3, 0.2, 0.3])}
    y = excess_shares(pat5, res)
    ex5 = np.concatenate([np.interp(np.linspace(0, 1, 5), [0, 0.5, 1], [6, 3, 1]),
                          np.interp(np.linspace(0, 1, 5), [0, 0.5, 1], [2, 1, 0])])
    assert y == pytest.approx(np.array([ex5[:2].sum(), ex5[2:5].sum(), ex5[5:7].sum(), ex5[7:].sum()]) / ex5.sum())
    assert excess_shares(pat, SimpleNamespace(result=SimpleNamespace(per_conductor=np.full(12, dc), side=side,
                                                                     rank=rank, p_dc_active=12.0))) is None


def test_ac_excess_heats_the_active_part_only():
    from torqueforge.api import Model
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    ts = thermal_setup(Model("ipmsm_v")._inp)
    sec, blocks = analytic_section(ts)
    loss = {"p_cu": 600.0, "p_cu_ac": 100.0}
    net, _ = build(ts, sec, blocks, 3000.0, loss, coupling="one_way")
    act = sum(net.p_const.get(f"winding.{s}", 0.0) for s in range(4))
    end = sum(net.p_const.get(f"end_winding.{side}", 0.0) for side in ("DE", "NDE"))
    share = ts.L / (ts.L + ts.l_end)
    assert act == pytest.approx(500.0 * share + 100.0) and end == pytest.approx(500.0 * (1 - share))


# ------------------------------------------------------------------------------------------------ coupling both ways
class _FakeMap:
    """A loss map whose components are linear in the magnet temperature it stands for (exact interpolation)."""

    def __init__(self, t_mag, env=200.0, ok=True):
        self.t, self.env, self.ok = t_mag, env, ok

    def envelope(self, n):
        return np.full(len(np.atleast_1d(n)), self.env)

    def __call__(self, n, tq):
        dt = self.t - 100.0
        return [{"p_cu": 500.0 + 4.0 * dt, "p_field": 0.0, "p_fe_teeth": 60.0 - 0.1 * dt, "p_fe_yoke": 40.0,
                 "p_fe_rot": 10.0, "p_pm": 30.0 - 0.2 * dt, "p_sleeve": 0.0, "p_wedge": 0.0, "ok": self.ok}]

    def current(self, n, tq):
        return np.array([200.0 + 0.5 * (self.t - 100.0)])


def test_magnet_coupling_interpolates_exactly():
    from torqueforge.thermal.analysis import MagnetCoupling

    mc = MagnetCoupling({60.0: _FakeMap(60.0), 100.0: _FakeMap(100.0), 140.0: _FakeMap(140.0, env=150.0)}, 100.0)
    base = _FakeMap(100.0)(0, 0)[0]
    for t in (60.0, 85.0, 100.0, 133.0):  # inside: the map of that temperature itself
        got, want = mc.apply(base, 1000.0, 50.0, t), _FakeMap(t)(0, 0)[0]
        assert all(got[k] == pytest.approx(want[k]) for k in ("p_cu", "p_fe_teeth", "p_pm"))
    assert mc.delta(1000.0, 50.0, 120.0)["current"] == pytest.approx(10.0)
    assert not mc.notes()
    assert mc.apply(base, 1000.0, 50.0, 170.0)["p_cu"] == pytest.approx(500.0 + 4.0 * 70.0)  # linear beyond
    assert not mc.notes()  # (only solved states count)
    mc.seen(170.0)
    assert "extrapolated" in " ".join(mc.notes()) and "held" not in " ".join(mc.notes())
    assert mc.apply(base, 1000.0, 50.0, 400.0)["p_cu"] == pytest.approx(500.0 + 4.0 * 80.0)  # one step beyond, no more
    mc.seen(-2000.0)  # (a runaway state never reaches here; if one did, the note says so)
    assert "held at 20 … 180 °C" in " ".join(mc.notes())
    assert mc.envelope([1000.0])[0] == 150.0  # valid at every temperature
    # a point beyond the envelope of the hot map: the two others
    mc2 = MagnetCoupling({60.0: _FakeMap(60.0), 100.0: _FakeMap(100.0), 140.0: _FakeMap(140.0, ok=False)}, 100.0)
    assert mc2.apply(base, 1000.0, 50.0, 120.0)["p_cu"] == pytest.approx(580.0)
    assert "beyond the envelope" in " ".join(mc2.notes())


def test_coupled_steady_state_is_consistent():
    """The losses of the coupled steady state are those of its own mean magnet temperature (fixed point); hotter
    magnets than T_mag draw more copper loss here: the winding runs hotter than with the standard coupling."""
    from torqueforge.api import Model
    from torqueforge.thermal.analysis import MagnetCoupling, Solver
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    ts = thermal_setup(Model("ipmsm_v").set_temperature(magnet_temperature=60.0)._inp)
    sec, blocks = analytic_section(ts)
    solver = Solver(ts, sec, blocks)
    base = _FakeMap(100.0)(0, 0)[0] | {"p_cu": 1500.0}
    std = solver.point(3000.0, base, 50.0)
    shift = {t: _FakeMap(t + 40.0) for t in (20.0, 60.0, 100.0)}  # the fake maps around T_mag = 60 °C
    solver.mag = MagnetCoupling(shift, 60.0)
    cpl = solver.point(3000.0, base, 50.0)
    t_m = Solver.magnet_temp(cpl.temps, cpl.groups)
    assert t_m > 60.0 and cpl.info["magnet_temperature_of_losses"] == pytest.approx(t_m, abs=0.2)
    assert cpl.losses["p_cu"] == pytest.approx(1500.0 + 4.0 * (t_m - 60.0), abs=1.0)
    assert cpl.group_max(("winding",)) > std.group_max(("winding",)) + 1.0


def test_full_coupling_plans_the_extra_loss_maps():
    from torqueforge import core
    from torqueforge.api import Model
    from torqueforge.femm.runner import magnet_model

    m = Model("ipmsm_v").set_analyses(run_effmap=True, run_thermal=True, thermal_coupling="full")
    plan = core.plan_of(m._inp)
    assert plan["effmap_temps"] and plan["counts"]["effmap_temps"] > 0 and plan["counts"]["effmap_temps"] % 2 == 0
    t0 = float(m._inp["temperature"]["magnet_temp"])
    hc = plan["effmap_temps_hc"]
    assert sorted(hc) == [t0 - 40.0, t0 + 40.0] and hc[t0 - 40.0] > hc[t0 + 40.0]  # B_r falls with T
    sig = core.part_signatures(m._inp, ("effmap_temps",))["effmap_temps"]
    m.set_analyses(thermal_coupling_magnet_step=30.0)
    assert core.part_signatures(m._inp, ("effmap_temps",))["effmap_temps"] != sig
    assert core.part_signatures(m._inp, ("effmap",)) == core.part_signatures(
        Model("ipmsm_v").set_analyses(run_effmap=True)._inp, ("effmap",))  # the loss maps themselves stay
    assert not core.plan_of(Model("ipmsm_v").set_analyses(run_effmap=True, run_thermal=True)._inp)["effmap_temps"]
    assert not core.plan_of(Model("eesm").set_analyses(run_effmap=True, run_thermal=True,
                                                       thermal_coupling="full")._inp)["effmap_temps"]
    model = m.femm_model()
    hot = magnet_model(model, 1000.0)
    assert hot.materials["Magnet"]["Hc"] == 1000.0 and model.materials["Magnet"]["Hc"] != 1000.0
    assert {k: v for k, v in hot.materials.items() if k != "Magnet"} == {
        k: v for k, v in model.materials.items() if k != "Magnet"}


def test_thermal_operating_point_runs_the_rotation_over_the_full_period():
    """A rotation over 1/6 period has no losses: with the thermal operating point ticked it runs the full period."""
    from torqueforge import core
    from torqueforge.api import Model
    from torqueforge.femm.settings import analysis_plan, losses_ticked

    base = {"type_id": "ipmsm_v", "run_rotation": True, "rotation_span": "sixth"}
    assert analysis_plan(base)["span_el"] == 60.0 and not losses_ticked(base)
    plan = analysis_plan(base | {"run_thermal": True})
    assert plan["span_el"] == 360.0 and plan["span_thermal"] and losses_ticked(base | {"run_thermal": True})
    assert analysis_plan(base | {"run_thermal": True, "th_op": False})["span_el"] == 60.0
    assert not analysis_plan(base | {"run_thermal": True, "rotation_span": "full"})["span_thermal"]
    assert core.plan_of(Model("ipmsm_v").set_analyses(run_rotation=True, rotation_span="sixth",
                                                      run_thermal=True)._inp)["span_el"] == 360.0


def test_cross_section_graph_says_why_it_is_missing():
    from types import SimpleNamespace

    from torqueforge.thermal.plots import section_field_missing

    op = SimpleNamespace(section_temps=None)
    net = SimpleNamespace(point=op, section=None, setup=SimpleNamespace(ana={"th_model": "network"}))
    assert "hybrid" in section_field_missing(net)
    unsolved = SimpleNamespace(point=op, section=None, setup=SimpleNamespace(ana={"th_model": "hybrid"}))
    assert "Run Analysis" in section_field_missing(unsolved)
    assert "operating point" in section_field_missing(SimpleNamespace(point=None, section=None))


def test_cross_section_temperature_is_a_field_view():
    """The FE temperature field of the cross-section in Fields (element means of the nodes; whole machine: the
    sector repeated), reached from the thermal graphs by Show Field."""
    pytest.importorskip("PySide6")
    from types import SimpleNamespace

    from torqueforge.gui.results_panel import VIEW_LOSS, VIEW_TH, _thermal_field, field_view_of

    nodes = np.array([[10.0, 0.0], [20.0, 0.0], [20.0 * np.cos(np.pi / 4), 20.0 * np.sin(np.pi / 4)],
                      [10.0 * np.cos(np.pi / 4), 10.0 * np.sin(np.pi / 4)]])
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    sec = SimpleNamespace(nodes=nodes, tri=tri, elem_region=np.array([0, 1]), roles=["winding", "stator_yoke"],
                          sector_deg=45.0)
    op = SimpleNamespace(section_temps=np.array([60.0, 90.0, 120.0, 30.0]), info={"slices": 4}, slice_hot=2,
                         speed_rpm=3000.0, torque=float("nan"), hotspots={"winding": 120.0, "end winding": 130.0})
    th = SimpleNamespace(point=op, section=sec)
    fd = _thermal_field(th, None)
    from matplotlib.figure import Figure

    ax = Figure().add_subplot()
    fd.decorate(ax)  # the hot spot of the winding (its hottest node) marked and labelled; the end winding is no region
    assert [t.get_text() for t in ax.texts] == ["Stator winding (slot) 120 °C"]
    assert tuple(ax.lines[0].get_xydata()[0]) == pytest.approx(tuple(nodes[2]))
    assert fd.values == pytest.approx([90.0, 70.0]) and fd.unit == "°C"
    assert list(fd.regions) == ["Stator winding (slot)", "Stator yoke"] and "slice 3/4" in fd.title
    rotor = [np.array([[12.0, 0.0], [18.0, 0.0]]), np.array([[15.0, 1.0], [15.0, 2.0]])]  # a sector cut, a border
    full = _thermal_field(th, (rotor, []), full=True)
    assert len(full.elements) == 16 and len(full.nodes) == 32 and full.values == pytest.approx([90.0, 70.0] * 8)
    assert len(full.outlines[0]) == 8  # the cut dropped, the border in every copy
    assert _thermal_field(SimpleNamespace(point=None, section=sec), None) is None
    views = [VIEW_LOSS, VIEW_TH]
    assert field_view_of("Thermal: Temperatures at the Operating Point", views) == VIEW_TH
    assert field_view_of("Thermal: S1 Continuous Torque", views) is None


# ------------------------------------------------------------------------------------------------ faces of small parts
def test_small_parts_take_their_faces_from_the_geometry():
    """Wedges, pole separators and magnets: the analytic section links them through the
    faces of the drawn pieces – the separators of a salient EESM to the field coils and the air gap (not the iron),
    the magnets with their real thickness (V magnets drawn as two halves of 2.5 mm, cooled on one face each)."""
    from torqueforge.api import Model
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    ts = thermal_setup(Model("eesm")._inp)
    roles = {f[0] for f in ts.contacts["separator"]}
    assert roles == {"field", "gap"}
    _, blocks = analytic_section(ts)
    links = {tuple(n) for n, _ in blocks if "separator" in n}
    assert links == {("separator", "field"), ("separator", "rotor_gap")}
    for n, g in blocks:  # every block symmetric with zero row sums, conductances positive
        assert np.allclose(g, g.T) and np.allclose(g.sum(axis=1), 0.0)
    ts = thermal_setup(Model("ipmsm_v")._inp)
    faces = [f for f in ts.contacts["magnets"] if f[0] == "rotor_iron"]
    s = sum(f[1] for f in faces)
    assert sum(f[1] * f[2] for f in faces) / s == pytest.approx(2.5e-3, rel=0.02)
    wedge = {f[0] for f in ts.contacts["wedge"]}
    assert wedge == {"stator_teeth", "winding", "gap"}


def test_small_parts_without_faces_fall_back():
    from dataclasses import replace

    from torqueforge.api import Model
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.setup import thermal_setup

    ts = replace(thermal_setup(Model("eesm_non_salient")._inp), contacts={})
    _, blocks = analytic_section(ts)
    names = {tuple(n) for n, _ in blocks}
    assert ("separator", "rotor_iron") in names and ("wedge", "stator_teeth") in names


@femm
@pytest.mark.parametrize("type_id", ["eesm", "eesm_non_salient", "ipmsm_spoke"])
def test_small_parts_close_to_the_fe_section(type_id):
    """The analytic separators / magnets within 3 K of the FE section."""
    from torqueforge.api import Model
    from torqueforge.thermal.builder import build
    from torqueforge.thermal.section_analytic import analytic_section
    from torqueforge.thermal.section_fe import solve_section
    from torqueforge.thermal.setup import thermal_setup

    loss = {"p_cu": 500.0, "p_fe_teeth": 100.0, "p_fe_yoke": 80.0, "p_fe_rot": 50.0, "p_pm": 300.0,
            "p_field": 200.0, "p_wedge": 40.0}
    m = Model(type_id)
    ts = thermal_setup(m._inp)

    def peak(sec, blocks):
        temps = None
        for _ in range(3):
            net, _ = build(ts, sec, blocks, 4000.0, loss, temps)
            temps = net.steady()
        return {r: max(v for k, v in temps.items() if k.split(".")[0] == r and k.count(".") == 1
                       and k.split(".")[1].isdigit()) for r in ("separator", "magnets") if ts.areas[r] > 0}

    ana = peak(*analytic_section(ts))
    fe = peak(solve_section(m.femm_model(), ts.specs()), None)
    for r, t in ana.items():
        assert t == pytest.approx(fe[r], abs=3.0), (r, t, fe[r])


# ------------------------------------------------------------------------------------------------ export
def test_temperatures_along_the_profile_go_into_the_load_profile_export():
    """The quantities of the graph "Thermal: temperatures along the load profile" are columns of load_profile.csv
    (results export), choosable as the others; the reserve without a current (inf) is empty."""
    from torqueforge import loadprofile as L
    from torqueforge.femm.efficiency import efficiency_maps
    from torqueforge.femm.report import load_profile_table, select_tables
    from torqueforge.thermal.analysis import cycle_series

    from .test_load_profile import KW, VEHICLE, _lossmap

    lm = _lossmap()
    res = L.evaluate(L.profile_of(VEHICLE | {"lp_cycle": "udds", "lp_ratio": 8.0}, None, inertia=0.03),
                     efficiency_maps(lm, **KW)["me"], efficiency_maps(lm, generator=True, **KW)["me"], "mirror")
    n = len(res.profile.time)
    cycle = {"time": res.profile.time, "winding": np.linspace(40, 120, n), "field": None,
             "magnet": np.linspace(40, 80, n), "rotor": np.full(n, 60.0), "housing": np.full(n, 45.0),
             "coolant": np.full(n, 40.0), "reserve": np.r_[np.inf, np.full(n - 1, 2.5)], "limits": {}}
    extra = cycle_series(cycle)
    assert list(extra) == ["T_winding", "T_magnet", "T_rotor", "T_housing", "T_coolant", "demag_reserve"]
    assert cycle_series(None) is None
    t = load_profile_table(res, extra=extra)
    assert t.header[-6:] == ["T_winding_degC", "T_magnet_degC", "T_rotor_degC", "T_housing_degC", "T_coolant_degC",
                             "demag_reserve"]
    assert t.rows[-1][-6] == 120.0 and math.isnan(t.rows[0][-1])
    got = select_tables([t], ["load_profile"], res, ["speed", "T_magnet"], extra)[0]
    assert got.header == ["time_s", "speed_rpm", "T_magnet_degC"]
