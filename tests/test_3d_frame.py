"""3D model view beyond the cross-section: end windings, housing, end caps, bearings, coolant (frame3d), the faces
of the cuts (cut3d), the staged exploded view and the temperatures of these parts (thermal3d)."""

import numpy as np
import pytest
import shapely

from torqueforge import core
from torqueforge.api import Model
from torqueforge.thermal.setup import thermal_setup
from torqueforge3d import build_model3d
from torqueforge3d.cut3d import Solid, clip, faces
from torqueforge3d.frame3d import machine_extras
from torqueforge3d.surface import explode_offsets, surface_mesh


@pytest.fixture(scope="module")
def machine():
    m = Model("ipmsm_v")
    m3 = build_model3d(m.femm_model(), stator_length=100.0, rotor_length=100.0, end_space=0.0)
    return m, m3, thermal_setup(m._inp)


def _area(tri):
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def test_end_windings_leave_the_slots_of_their_coil_sides(machine):
    m, m3, ts = machine
    extras, notes = machine_extras(m3, core.layout_of(m._inp), ts, copies=1)
    coils = [e for e in extras if e.key.startswith("coils_")]
    assert coils and not notes
    import shapely.affinity

    one = shapely.union_all([r.polygon for r in m3.layout.regions2d if r.material.startswith("Coil")])
    sym = m3.model2d.symmetry  # the return sides of a coil may lie in the next sector (span 9 of 9 slots)
    sides = shapely.union_all([shapely.affinity.rotate(one, k * sym.angle_deg, origin=(0, 0))
                               for k in range(sym.repeats)]).buffer(0.05)
    for e in coils:
        pts = e.tri.reshape(-1, 3)
        assert np.abs(pts[:, 2]).min() >= 50.0 - 1e-6  # beyond the stack ends
        at_face = pts[np.abs(np.abs(pts[:, 2]) - 50.0) < 1e-6]
        assert len(at_face)  # the end winding starts on the stack end face …
        inside = shapely.contains_xy(sides, at_face[:, 0], at_face[:, 1])
        assert inside.all()  # … inside the slots
    reach = max(np.abs(e.tri[..., 2]).max() for e in coils) - 50.0
    assert 0.0 < reach <= ts.ew_overhang * 1000 + 1e-6  # within the overhang of the Cooling tab


def test_frame_from_the_cooling_tab_and_none_without_thermal_model(machine):
    m, m3, ts = machine
    keys = {e.key for e in machine_extras(m3, core.layout_of(m._inp), ts, copies=1)[0]}
    assert {"housing", "end_caps", "bearings", "rotor_shaft"} <= keys
    housing = [e for e in machine_extras(m3, core.layout_of(m._inp), ts, copies=1)[0] if e.key == "housing"]
    r = np.hypot(*np.concatenate([e.tri.reshape(-1, 3) for e in housing])[:, :2].T)
    assert r.max() == pytest.approx(ts.r_housing_out * 1000, rel=1e-6)
    bare, _ = machine_extras(m3, core.layout_of(m._inp), None, copies=1)
    assert bare and all(e.key.startswith("coils_") for e in bare)  # end windings only


def test_prism_faces_on_the_cuts_are_exact():
    ring = shapely.Point(0, 0).buffer(20.0, 256).difference(shapely.Point(0, 0).buffer(10.0, 256))
    s = Solid(unit=0, color=(1, 1, 1, 1), polygon=ring, z0=0.0, z1=5.0)
    area = lambda cuts: sum(_area(t).sum() for _i, t in faces([s], cuts, 0.5))
    assert area({"z": (2.5, False)}) == pytest.approx(ring.area, rel=1e-9)
    assert area({"theta": (40.0, False)}) == pytest.approx(10.0 * 5.0, rel=1e-4)  # (256-gon circles)
    # full circle: the θ cut also opens the ring at θ = 0
    assert sum(_area(t).sum() for _i, t in faces([s], {"theta": (40.0, False)}, 0.5, full_circle=True)) \
        == pytest.approx(2 * 10.0 * 5.0, rel=1e-4)
    assert area({"r": (15.0, False)}) == pytest.approx(ring.exterior.length * 15.0 / 20.0 * 5.0, rel=1e-3)


def test_clip_keeps_one_side_and_refines_the_cut_edge():
    tri = np.array([[[-10.0, 1.0, 0.0], [10.0, 1.0, 0.0], [0.0, 1.0, 10.0]]])
    out, _c, idx = clip(tri, None, {"z": (5.0, False)}, 1.0)
    assert len(out) > 1 and (idx == 0).all()
    assert out[..., 2].max() <= 5.0 + 1e-9 or out[..., 2].min() >= 5.0 - 1e-9


def test_clip_splits_only_along_the_cut():
    """A large face, a fine cut: triangles beside the cut stay whole (else millions, out of memory)."""
    tri = np.array([[[50.0, 1.0, 0.0], [400.0, 1.0, 0.0], [400.0, 400.0, 0.0]]])
    corner = tri[..., :1] * 2.0
    side = shapely.Polygon([(0, 0), (900, 0), (900, 900 * np.tan(np.radians(20.0)))])
    out, c, _idx = clip(tri, corner, {"theta": (20.0, False)}, 0.5)
    assert len(out) < 20_000  # (every triangle down to 0.5 mm: more than half a million)
    assert _area(out).sum() == pytest.approx(shapely.Polygon(tri[0, :, :2]).intersection(side).area, rel=2e-3)
    assert np.allclose(c, out[..., :1] * 2.0)  # the values follow the position


def test_clip_of_a_face_around_the_axis():
    """A θ cut of a face that contains the axis (a shaft end): the right sector stays."""
    a = np.radians([-30.0, 90.0, 210.0])
    tri = np.stack([20 * np.cos(a), 20 * np.sin(a), 0 * a], axis=1)[None]
    out, _c, _idx = clip(tri, None, {"theta": (120.0, False)}, 0.2, full_circle=True)
    assert _area(out).sum() == pytest.approx(_area(tri).sum() / 3, rel=2e-2)


def test_explosion_opens_the_end_caps_before_the_rotor_leaves(machine):
    m, m3, ts = machine
    extras, _ = machine_extras(m3, core.layout_of(m._inp), ts, copies=6)
    mesh = surface_mesh(m3, sectors="all", extras=extras)
    early, late = explode_offsets(mesh.units, 0.2), explode_offsets(mesh.units, 1.0)
    caps = [i for i, s in enumerate(mesh.solids) if s.source >= 0 and mesh.extras[s.source].key == "end_caps"]
    housing = [i for i, s in enumerate(mesh.solids) if s.source >= 0 and mesh.extras[s.source].key == "housing"]
    rotor = [i for i, s in enumerate(mesh.solids) if s.source < 0 and mesh.units[s.unit].category == "magnets"]
    assert caps and housing and rotor
    cap_move = max(np.abs(early[mesh.solids[i].unit][2]) for i in caps)
    rotor_move = max(np.abs(early[mesh.solids[i].unit]).max() for i in rotor)
    assert cap_move > 0.0 and rotor_move < cap_move  # the end caps first
    assert all(not np.any(late[mesh.solids[i].unit]) for i in housing)  # the housing stays with the stator
    # the rotor clears the stationary parts beyond the stack (end windings, housing overhang)
    top = max(float(e.tri[..., 2].max()) for e in mesh.extras if e.move == "stator")
    assert min(late[mesh.solids[i].unit][2] for i in rotor) - 50.0 > top


def test_end_winding_temperatures_continue_the_slot_and_keep_the_network_mean():
    from torqueforge3d.thermal3d import _end_turn_values

    class Uniform:
        def values(self, pts):
            return np.full(len(pts), 80.0)

    s = np.linspace(0.0, 1.0, 2001)
    xy = np.zeros((len(s), 2))
    temps = {"winding.DE": 80.0, "end_winding.DE": 95.0}
    v = _end_turn_values({"side": "DE", "winding": "winding", "z": 50.0}, s, xy, xy, Uniform(), temps)
    assert v[0] == pytest.approx(80.0) and v[-1] == pytest.approx(80.0)  # no step at the slot exits
    assert np.trapezoid(v, s) == pytest.approx(95.0, abs=1e-5)  # the mean of the T-element
    assert v.max() == pytest.approx(80.0 + 1.5 * 15.0, abs=1e-5)  # apex 1.5 × the mean excess
    assert np.isnan(_end_turn_values({"side": "NDE", "winding": "winding", "z": -50.0}, s, xy, xy, Uniform(),
                                     temps)).all()


def _inside(tri: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Points inside a closed triangle surface: parity of ray crossings, the majority of three directions."""
    votes = np.zeros(len(pts), int)
    for d in ([1.0, 0.37, 0.11], [-0.21, 1.0, 0.43], [0.31, -0.17, 1.0]):
        d = np.asarray(d) / np.linalg.norm(d)
        v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-12
        v0, e1, e2, h, f = v0[ok], e1[ok], e2[ok], h[ok], 1.0 / a[ok]
        s = pts[:, None, :] - v0[None]
        u = f * np.einsum("pij,ij->pi", s, h)
        q = np.cross(s, e1[None])
        v = f * (q @ d)
        t = f * np.einsum("ij,pij->pi", e2, q)
        votes += ((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)).sum(axis=1) % 2
    return votes >= 2


def test_neighbouring_end_turns_do_not_penetrate(machine):
    m, m3, ts = machine
    from scipy.spatial import cKDTree

    extras, _ = machine_extras(m3, core.layout_of(m._inp), ts, copies=2)
    ends = [e for e in extras if e.key.startswith("coils_") and e.temp["side"] == "NDE"]
    assert len(ends) >= 4
    for i, a in enumerate(ends[:5]):
        for j, b in enumerate(ends):
            if i == j:
                continue
            lo, hi = b.closed.reshape(-1, 3).min(axis=0), b.closed.reshape(-1, 3).max(axis=0)
            pts = a.tri.reshape(-1, 3)[::3]
            pts = pts[np.all((pts > lo) & (pts < hi), axis=1)]
            if not len(pts):
                continue
            deep = _inside(b.closed, pts)
            if deep.any():  # touching surfaces are fine, not deeper than 0.3 mm
                d, _ = cKDTree(b.closed.reshape(-1, 3)).query(pts[deep])
                assert (d <= 0.3 + 0.6).all(), (i, j, float(d.max()))


@pytest.mark.parametrize("tid", ["ipmsm_v", "outer_spmsm"])
def test_exploded_view_without_penetration(tid):
    from torqueforge3d.surface import explode_collisions

    m = Model(tid)
    m3 = build_model3d(m.femm_model(), stator_length=100.0, rotor_length=100.0, end_space=0.0)
    extras, _ = machine_extras(m3, core.layout_of(m._inp), thermal_setup(m._inp), copies=m3.model2d.symmetry.repeats)
    mesh = surface_mesh(m3, sectors="all", extras=extras)
    assert explode_collisions(mesh, steps=41) == []  # embedded magnets leave their pockets axially first
