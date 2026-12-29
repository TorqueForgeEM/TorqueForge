"""Valid machines whose cross-section leaves regions of no width, or sector edges with different nodes: without a
repair they give no field model ("Model topology check failed", "No periodic partner")."""

import math

import pytest

from torqueforge.engine.session import Session
from torqueforge.femm.own import available
from torqueforge.femm.sketch import Sketch


def machine(type_id, **values):
    s = Session(type_id)
    for section, vals in values.items():
        for k, v in vals.items():
            s.set(k, v, section)
    assert s.valid and not s.check()
    return s


CASES = {
    "T-junction 1e-6 mm beside its edge": ("double_eesm", {"stator": {"pole_pairs": 4}}),
    "thin wedge at the pole shoe": ("hesm_surface", {"stator": {"pole_pairs": 5}}),
    "magnet corner on one sector edge only": ("outer_spmsm_bar", {"stator": {"pole_pairs": 8, "slots": 24}}),
    "long slivers at the outside of the outer rotor": ("double_spmsm_bar", {
        "stator": {"pole_pairs": 1}, "rotor": {"outer_rotor_outer_radius": 136.7}}),
    "small air pocket behind a neck of no width": ("hesm_surface", {
        "stator": {"stator_inner_radius": 71.94}, "rotor": {"pole_body_depth": 29.72}, "femm": {"extent": "full"}}),
    "shoe tip cut off by the magnet": ("hesm_surface", {"rotor": {
        "hybrid_magnet_thickness": 2.7, "pole_shoe_arc_ratio": 0.54, "pole_shoe_shape": "sinusoidal"}}),
}


@pytest.mark.parametrize("case", CASES)
def test_model_of_a_valid_machine(case):
    type_id, values = CASES[case]
    model = machine(type_id, **values).femm_model()
    assert model.sketch.region_report() == []


@pytest.mark.skipif(not available(), reason="tfcore.dll does not load on this computer")
def test_sector_with_a_node_on_one_edge_only_gives_the_torque_of_the_full_machine():
    s = machine("outer_spmsm_bar", stator={"pole_pairs": 8, "slots": 24}, femm={"mesh_quality": "coarse"})
    torque = []
    for extent in ("sector", "full"):
        s.set("extent", extent)
        s.run("static", processes=1, force=True)
        torque.append(s.metrics()["static_torque"])
    assert torque[0] == pytest.approx(torque[1], rel=2e-3)


def square(offset):
    """Two regions side by side; the edge between them is drawn twice, ``offset`` mm apart at its middle."""
    sk = Sketch()
    sk.polyline([(0, 0), (10, 0), (20, 0), (20, 10), (10, 10), (0, 10)], closed=True)
    sk.line((10, 0), (10, 10))
    sk.polyline([(10, 0), (10 + offset, 5), (10, 10)])
    sk.label(5, 5, "Iron"), sk.label(15, 5, "Air")
    return sk.finalize()


def test_a_sliver_joins_its_neighbour_and_a_real_region_does_not():
    sk = square(1e-3)
    assert len(sk.region_report()) == 1
    assert sk.repair() and sk.region_report() == []
    assert sum(f.area for f in sk.faces()) == pytest.approx(200)
    sk = square(1.0)  # a region with a width: the error stays
    assert not sk.repair() and len(sk.region_report()) == 1


def test_a_piece_cut_off_from_its_part_gets_the_label_of_the_part():
    from shapely.geometry import box

    sk = square(1.0)
    sk.parts.append((box(10, 0, 20, 10), {"material": "Air", "group": 3}))
    assert sk.repair() and sk.region_report() == []
    assert (sk.labels[-1].material, sk.labels[-1].group) == ("Air", 3)


def test_two_nodes_just_apart_on_one_sector_edge():
    """The ray at 90° has a node twice, 5e-6 mm apart: one node, and the edges pair."""
    sk = Sketch()
    sk.line((1, 0), (2, 0)), sk.line((2, 0), (3, 0))
    sk.line((0, 1), (0, 2)), sk.line((0, 2), (0, 2 + 5e-6)), sk.line((0, 2 + 5e-6), (0, 3))
    sk.arc((0, 0), 1, 0, 90), sk.arc((0, 0), 3, 0, 90)
    sk.finalize()
    assert len(sk.pair_periodic(0, 90, "PB")) == 2
    assert min(math.dist(s.a, s.b) for s in sk.segments) > 0.9
