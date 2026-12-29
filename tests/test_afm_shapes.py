"""Shape options of the axial-flux machines (:mod:`torqueforge3d.afm.shapes`): skewed and rounded teeth, single-layer
tooth-coil windings with unequal teeth, magnets with a shifted focal point, skewed magnets, magnet overhang – the
shapes themselves, the sector (cut faces, symmetry, coils), the 2.5D slice model, the coil potential of the 3D model
and the CAD model. No FEMM / NGSolve solve here."""

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from torqueforge3d.afm import build_afm, default_params, shapes
from torqueforge3d.afm.geometry import COIL, COILS, MAGNET, RIRON, TOOTH
from torqueforge3d.afm.params import check
from torqueforge3d.afm.section import arc_intervals

SKEW = {"tooth_skew": 15.0}


def _p(topology="sssr", **over):
    return default_params(topology) | over


def test_plain_machine_unchanged():
    """Without any option the plain construction of :mod:`.geometry` is used (the validated geometry)."""
    p = _p()
    assert not shapes.stator_generic(p) and not shapes.rotor_generic(p)
    assert shapes.rotor_radii(p) == (float(p["R_i"]), float(p["R_o"]))
    assert shapes.tooth_coils(p) == [(c.phase, c.sign) for c in __import__(
        "torqueforge.winding", fromlist=["x"]).generate_winding(24, 20, 1).top]


@pytest.mark.parametrize("shape", ["curved", "straight"])
def test_tooth_skew(shape):
    """The tooth centre line turns by Δθ from R_i to R_o (symmetric about r_m); the slot keeps its width b_s."""
    p = _p(tooth_skew=15.0, tooth_skew_shape=shape)
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    a = shapes.slot_angles(p, 3)
    t0 = shapes.tooth_outline(p, a[0], a[1], float(p["b_s"]), 0.0, r_i, r_o)
    t1 = shapes.tooth_outline(p, a[1], a[2], float(p["b_s"]), 0.0, r_i, r_o)
    mids = {}
    for r in (r_i + 1e-3, 0.5 * (r_i + r_o), r_o - 1e-3):
        (lo, hi), = arc_intervals(t0, r, 7.5)
        mids[r] = 0.5 * (lo + hi)
    rm = 0.5 * (r_i + r_o)
    for r, mid in mids.items():  # the tooth centre follows the skew of the slot centre lines (the walls are parallel
        # to them, not radial: their angular middle deviates a little at the ends)
        assert mid == pytest.approx(7.5 + shapes.skew_offset(r, r_i, r_o, 15.0, shape), abs=0.3)
    if shape == "curved":
        assert mids[rm] == pytest.approx(7.5, abs=0.05)
        assert mids[r_o - 1e-3] - mids[r_i + 1e-3] == pytest.approx(15.0, abs=0.1)
    else:  # straight flanks: one straight segment from R_i to R_o, the line ends at R_i∠−Δθ/2, R_o∠+Δθ/2
        assert shapes.skew_offset(r_o, r_i, r_o, 15.0, "straight") == pytest.approx(7.5, abs=1e-9)
        assert shapes.skew_offset(r_i, r_i, r_o, 15.0, "straight") == pytest.approx(-7.5, abs=1e-9)
        line = shapes.centre_line(0.0, 30.0, 130.0, r_i, r_o, 15.0, "straight")
        for r in (r_i, rm, r_o):
            ang = math.radians(shapes.skew_offset(r, r_i, r_o, 15.0, "straight"))
            assert LineString(line).distance(Point(r * math.cos(ang), r * math.sin(ang))) < 1e-9
    assert t0.distance(t1) == pytest.approx(float(p["b_s"]), rel=1e-3)  # the slot width across the slot
    assert t0.is_valid and t1.is_valid


def test_tooth_fillet_and_coil_ring():
    """Rounded corners: the tooth loses its sharp corners, the coil ring is the tooth outline offset by the coil
    width (exact pieces), its end turns lie on R_i − w and R_o + w."""
    p = _p(tooth_fillet=2.0)
    r_i, r_o = float(p["R_i"]), float(p["R_o"])
    w = 4.25
    a = shapes.slot_angles(p, 2)
    sharp = shapes.tooth_outline(_p(), a[0], a[1], 9.0, 0.0, r_i, r_o)
    tiny = shapes.tooth_outline(_p(tooth_skew=1e-6), a[0], a[1], 9.0, 0.0, r_i, r_o)  # (a dense, almost straight line)
    assert tiny.symmetric_difference(sharp).area < 1e-3
    tooth, outer = shapes.tooth_shape(p, a[0], a[1], 9.0, 2.0, r_i, r_o, coil=w)
    assert tooth.area < sharp.area and sharp.area - tooth.area < 4 * 2.0 ** 2
    on_ends = [(x, y) for x, y in np.asarray(sharp.exterior.coords)
               if abs(math.hypot(x, y) - r_i) < 1e-6 or abs(math.hypot(x, y) - r_o) < 1e-6]
    assert any(Point(q).distance(tooth) > 0.1 for q in on_ends)  # the sharp corners are cut away
    assert outer.contains(tooth)
    assert outer.symmetric_difference(tooth.buffer(w, quad_segs=32)).area < 0.01 * (outer.area - tooth.area)
    r = np.hypot(*np.asarray(outer.exterior.coords).T)
    assert r.min() == pytest.approx(r_i - w, abs=1e-9) and r.max() == pytest.approx(r_o + w, abs=1e-9)


def test_single_layer_winding_refused():
    """The winding has two layers: a script that asks for a single layer gets an error (unknown parameter)."""
    from torqueforge3d.afm.params import OWN_PARAMS
    from torqueforge3d.paramcheck import unknown_key_errors

    assert any("winding_layers" in e for e in unknown_key_errors(_p(winding_layers="single"), OWN_PARAMS))
    assert shapes.winding_factor_coils(_p(N_slot=12, Zp=5)) == pytest.approx(0.9330, abs=1e-4)


@pytest.mark.parametrize("over", [SKEW, {"tooth_skew": 10.0, "tooth_skew_shape": "straight", "tooth_fillet": 2.0},
                                  {"magnet_skew": 9.0, "magnet_focus": -200.0, "alpha_m": 0.7},
                                  {"mag_overhang_i": 3.0, "mag_overhang_o": 5.0}])
def test_sector_is_a_part_of_the_whole_machine(over):
    """Faces cut at the sector sides: the sector holds 1/repeats of every material of the whole machine; every coil
    piece has its coil (tooth −1 is the tooth Q − 1 of the machine, with its phase)."""
    p = _p(**over)
    m, full = build_afm(p), build_afm(p, full=True)
    for kind in (TOOTH, COIL, MAGNET, RIRON):
        a = sum(f.poly.area for la in m.layers for f in la.faces if f.kind == kind)
        b = sum(f.poly.area for la in full.layers for f in la.faces if f.kind == kind)
        assert a * m.repeats == pytest.approx(b, rel=1e-4), kind
    pattern = shapes.tooth_coils(p)
    for la_i, la in enumerate(m.layers):
        for f in la.faces:
            if f.kind == COIL:
                c = next(c for c in m.coils if c.layer == la_i and c.tooth == f.coil)
                assert c.phase == pattern[f.coil % 24][0]
    for la in m.layers:  # all faces inside the sector
        for f in la.faces:
            ang = np.degrees(np.arctan2(*np.asarray(f.poly.exterior.coords)[:, ::-1].T))
            assert ang.min() > -1e-6 and ang.max() < m.sector_deg + 1e-6


def test_magnet_focal_point_and_skew():
    """The magnet sides run through the focal point; the width α_m·τ_p at the mean radius is kept; a skewed magnet
    is turned by the skew offset at every radius."""
    p = _p(magnet_focus=-150.0, alpha_m=0.7)
    poly = shapes.magnet_outline(p, 0.0)
    xy = np.asarray(poly.exterior.coords)
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    on = {r: [i for i in range(len(xy)) if abs(math.hypot(*xy[i]) - r) < 1e-6] for r in (60.0, 100.0)}
    inner = xy[min(on[60.0], key=lambda i: ang[i])]  # the corners of the lower side
    outer = xy[min(on[100.0], key=lambda i: ang[i])]
    line = LineString([inner, outer])
    d = outer - inner
    t = (-150.0 - inner[0]) / d[0]  # the side's line at x = −150: y = 0
    assert inner[1] + t * d[1] == pytest.approx(0.0, abs=1e-6)
    (a0, a1), = arc_intervals(poly, 80.0, 0.0)
    assert a1 - a0 == pytest.approx(0.7 * 18.0, rel=1e-4)
    assert line.length > 0
    sk = _p(magnet_skew=9.0)
    pk = shapes.magnet_outline(sk, 0.0)
    for r in (61.0, 80.0, 99.0):
        (b0, b1), = arc_intervals(pk, r, 0.0)
        assert 0.5 * (b0 + b1) == pytest.approx(shapes.skew_offset(r, 60.0, 100.0, 9.0, "curved"), abs=0.02)


def test_overhang_radii():
    p = _p(mag_overhang_i=3.0, mag_overhang_o=5.0)
    m = build_afm(p)
    for la in m.layers:
        for f in la.faces:
            if f.kind in (MAGNET, RIRON):
                r = np.hypot(*np.asarray(f.poly.exterior.coords).T)
                assert r.min() == pytest.approx(57.0, abs=1e-6) and r.max() == pytest.approx(105.0, abs=1e-6)
    from torqueforge3d.afm.slices import slice_radii

    radii, dr = slice_radii(p, 5)  # (the 2.5D slices over the teeth only: the overhang is a 3D effect)
    assert radii[0] - dr / 2 == pytest.approx(60.0) and radii[-1] + dr / 2 == pytest.approx(100.0)


def test_shape_checks():
    assert check(_p(tooth_fillet=20.0))  # larger than half a tooth
    assert check(_p(magnet_focus=70.0))  # beyond R_i
    assert check(_p(magnet_focus=-5000.0, alpha_m=0.95))  # parallel sides: the magnets overlap at R_i
    assert check(_p(tooth_skew=10.0, coil_clearance=0.0, tooth_fillet=0.0)) == []
    assert check(_p(mag_overhang_o=4.25))  # the rotor radius on the coil end turns


def test_slice_of_a_skewed_machine():
    """2.5D: every coil side its own current density with the area of the whole side (a side cut at the sector side
    in two pieces at both ends of the slice); the ampere-turns of every coil are N·i/a."""
    from torqueforge3d.afm.slices import build_slice

    p = _p(tooth_skew=15.0, current=40.0)
    m = build_afm(p)
    sm = build_slice(m, 92.0, 8.0)
    assert sm.coil_groups
    areas = [a for _g, _ph, _s, a in sm.coil_groups]
    assert max(areas) / min(areas) < 1.05
    from torqueforge3d.afm.section import model_section

    li = m.coil_layers()[0]
    pieces = [iv for iv in model_section(m, 92.0)[li] if iv.face is not None and iv.face.kind == COIL]
    k = math.pi / 180 * 92.0
    total = sum((iv.a1 - iv.a0) * k for iv in pieces) * m.layers[li].thickness
    assert total == pytest.approx(sum(areas), rel=0.05)  # (pieces of cut sides: their areas sum to whole sides)


def test_coil_potential_across_the_sector_side():
    """3D: T = 1 on the wound teeth, 0 on the unwound ones and outside, harmonic in the rings – a ring cut at the
    sector side is solved as one (T equal at the identified side points)."""
    pytest.importorskip("ngsolve")
    from torqueforge3d.afm.fem3d import coil_potential, overlay_mesh

    for over in (SKEW, {"tooth_skew": 10.0, "tooth_fillet": 2.0}):
        m = build_afm(_p(**over))
        ov = overlay_mesh(m, 6.0)
        t = coil_potential(m, ov)
        assert t.min() >= -1e-9 and t.max() <= 1 + 1e-9
        for a, b in ov.idents:
            assert t[a] == pytest.approx(t[b], abs=1e-9)
        li = m.coil_layers()[0]
        wound = {c.tooth for c in m.coils if c.layer == li}
        for e, f in enumerate(m.layers[li].faces):
            if f.kind == TOOTH:
                vals = t[ov.tris[ov.entity[li] == e].ravel()]
                assert np.allclose(vals, 1.0 if f.coil in wound else 0.0) or f.coil in wound and vals.max() == 1.0


def test_cad_of_a_skewed_rounded_machine():
    """CAD/STEP of the sector with air: one solid per region, conformal, volumes as the regions."""
    pytest.importorskip("netgen.occ")
    from torqueforge3d.afm import cad

    m = build_afm(_p(tooth_skew=10.0, tooth_fillet=2.0, magnet_skew=5.0))
    shape = cad.build_shape(m, air=True)
    vols = cad.solid_volumes(shape)
    want = {}
    for r in cad.regions(m, air=True):
        want[r["name"]] = want.get(r["name"], 0.0) + r["polygon"].area * (r["z1"] - r["z0"])
    for name, v in want.items():
        assert vols[name] == pytest.approx(v, rel=2e-3), name
    assert any(la.kind == COILS for la in m.layers)


def test_slice_slivers_merged():
    """2.5D: a piece of a few µm (a skewed magnet edge crossing the sector side just beside the slice radius) goes to
    its wider neighbour – FEMM cannot mesh it."""
    from torqueforge3d.afm.section import Interval
    from torqueforge3d.afm.slices import _without_slivers

    k = math.pi / 180 * 80.0
    ivs = [Interval(0.0, 2e-4, "a"), Interval(2e-4, 5.0, "b"), Interval(5.0, 5.000001, "c"), Interval(5.000001, 9.0, None)]
    out = _without_slivers(ivs, k)
    assert [(iv.a0, iv.a1, iv.face) for iv in out] == [(0.0, 5.000001, "b"), (5.000001, 9.0, None)]
    m = build_afm(_p(magnet_skew=3.0, current=0.0), rotor_angle=1.0)
    from torqueforge3d.afm.slices import build_slice

    build_slice(m, 90.667, 2.7)  # (had a magnet piece of 0.3 µm at the sector side)


def test_section_of_a_face_touching_the_circle():
    """A face that meets the circle of a section only in a point (a few nm) is no interval – not the whole circle
    (a skewed magnet cut at the sector side, rotor at 3°, r = 64 mm: the magnet layer must not be all magnet)."""
    from torqueforge3d.afm.section import model_section

    m = build_afm(_p(magnet_skew=3.0), rotor_angle=3.0)
    ivs = model_section(m, 64.0)[m.layers.index(next(la for la in m.layers if la.kind == "magnet"))]
    assert all(iv.a1 - iv.a0 < 20.0 for iv in ivs) and any(iv.face is None for iv in ivs)


@pytest.mark.parametrize("over", [{}, {"tooth_skew": 10.0, "tooth_fillet": 2.0, "magnet_skew": 5.0}])
def test_3d_view_draws_whole_parts(over):
    """3D Model view: coils, teeth, shoes and magnets cut by the sector sides are drawn whole, each once (in the
    sector of its centre) – the sector copies cover the machine exactly once, every part one moving unit."""
    from torqueforge3d.afm.surface import afm_surface_mesh, whole_faces

    p = _p(**over)
    m, full = build_afm(p), build_afm(p, full=True)
    for la, lf in zip(m.layers, full.layers, strict=True):
        drawn = whole_faces(m, la)
        tags = [f.tag for f in drawn if f.tag]
        assert len(tags) == len(set(tags))
        assert sum(f.poly.area for f in drawn) * m.repeats == pytest.approx(sum(f.poly.area for f in lf.faces),
                                                                             rel=1e-6)
    li = m.coil_layers()[0]
    pieces = afm_surface_mesh(m, whole=False)
    whole = afm_surface_mesh(m)
    n_coils = sum(1 for f in whole_faces(m, m.layers[li]) if f.kind == COIL)
    assert n_coils == sum(1 for c in m.coils if c.layer == li and 0 <= c.tooth < m.symmetry.n_slots)
    assert len(whole.triangles) and len(pieces.triangles)


def test_skew_warning_for_the_2_5d_model():
    """2.5D of a skewed machine: a warning with the shift from slice to slice against the cogging period; more slices
    are asked for when the shift exceeds a quarter of the period; none without skew or with the 3D model only."""
    from torqueforge3d.afm.params import skew_warning

    assert skew_warning(_p()) == "" and skew_warning(_p(tooth_skew=3.0, solver="fem3d")) == ""
    w = skew_warning(_p(tooth_skew=15.0, n_slices=5))  # 3° per slice, cogging period 3°
    assert "3.00° from slice to slice" in w and "cogging period of 3.00°" in w and "use about 20 slices" in w
    ok = skew_warning(_p(magnet_skew=3.0, n_slices=15, solver="hybrid"))
    assert ok.startswith("2.5D") and "resolved" in ok and "use about" not in ok
    assert "not radial" in skew_warning(_p(tooth_skew=3.0, tooth_skew_shape="straight", n_slices=20))


def test_multistack_with_stators_at_both_ends():
    """Multi-stack with stators at both ends: stator | rotor | stator (both faces) | rotor | stator; with two stator
    discs the double stator; the coils of every face add up (all of a phase with the magnet direction across their
    gap); no end rotor in the mechanics."""
    from torqueforge3d.afm.points import afm_mechanics

    p = default_params("multistack") | {"stack_ends": "stators", "n_stators": 3}
    assert check(p) == []
    m = build_afm(p)
    assert [e.label for e in m.elements] == ["Stator 1", "Rotor 1", "Stator 2", "Rotor 2", "Stator 3"]
    assert len(m.coil_layers()) == 3 and m.coils_per_phase == 3 * m.Q // 3
    assert not any("end rotor" in part.name for part in afm_mechanics(p).parts)
    two = build_afm(default_params("multistack") | {"stack_ends": "stators", "n_stators": 2})
    ds = build_afm(default_params("double_stator"))
    key = lambda mm: [(la.kind, round(la.z0, 9), la.mag_dir, la.sigma) for la in mm.layers]
    assert key(two) == key(ds)
