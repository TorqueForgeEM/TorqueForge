import math

import numpy as np
import pytest
from shapely.geometry import Point

from torqueforge.geometry import MACHINE_TYPES, default_params, generate_machine
from torqueforge.geometry.shapes import interior_point, polygon

from .legacy import legacy_params


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
@pytest.mark.parametrize("num_poles", [1, 2, 3])
def test_sector_views_are_valid(type_id, num_poles):
    m = generate_machine(type_id, default_params(type_id), num_poles=num_poles)
    assert m.valid
    assert not m.rotor["iron"].is_empty and not m.stator["iron"].is_empty


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
def test_region_points_lie_inside_their_region(type_id):
    m = generate_machine(type_id, default_params(type_id))
    pts = m.rotor_para["region_points"]
    keys = [k for k in ("iron", "shaft", "iron_outer") if k in pts]  # outer rotors have no shaft
    assert "iron" in keys
    for key in keys:
        assert m.rotor[key.removesuffix("_outer")].contains(Point(pts[key])), key
    for key, xy in m.stator_para["region_points"].items():  # "_outer": outer side of a double-rotor stator
        assert m.stator[key.removesuffix("_outer")].contains(Point(xy)), key


def test_rotor_larger_than_bore_is_rejected():
    p = default_params("ipmsm_v")
    p["r_out"] = p["R_in"] + 1
    with pytest.raises(ValueError):
        generate_machine("ipmsm_v", p)


def test_parallel_slot_keeps_slot_width_constant():
    p = default_params("ipmsm_v") | {"slot_type": "parallel_slot", "B_s2": 6.0}
    sp = generate_machine("ipmsm_v", p).stator_para["slot_params"]
    assert sp["B_s1"] == sp["B_s2"] == 6.0


def test_interior_point_of_empty_is_nan():
    assert all(math.isnan(c) for c in interior_point(polygon([], [])))


def test_yokeless_stator_consists_of_separate_tooth_segments():
    p = default_params("double_spmsm")
    p |= {"stator_type": "yokeless", "N_slot": 12, "Zp": 5, "tooth_width": p["tooth_width"] * p["N_slot"] / 12}
    m = generate_machine("double_spmsm", p, full_machine=True)
    assert m.valid
    teeth = m.stator["iron"]
    assert teeth.geom_type == "MultiPolygon" and len(teeth.geoms) == 12
    sp = m.stator_para["slot_params"]
    assert sp["yoke_width"] == 0.0 and sp["B_s2"] > sp["B_s1"]  # parallel teeth: the slot widens outwards
    assert len(m.coil_sides) == 24  # one winding: two coil sides per through-slot


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
def test_default_geometry_valid_with_centred_arrows(type_id):
    """Every template is valid as delivered, and every magnetisation arrow sits inside its magnet."""
    from shapely.ops import unary_union

    from torqueforge.plotting import magnet_layout

    m = generate_machine(type_id, default_params(type_id), num_poles=2)
    assert m.valid
    mags = [g for g in (m.rotor.get("magnets_north"), m.rotor.get("magnets_south")) if g is not None]
    _, arrows = magnet_layout(m)
    if mags:
        body = unary_union(mags).buffer(0.05)
        assert all(body.contains(Point(x, y)) for x, y, _, _ in arrows)


@pytest.mark.parametrize("type_id", ["ipmsm_v", "ipmsm_delta", "outer_ipmsm_v", "outer_ipmsm_delta"])
def test_v_pockets_stay_in_their_pole(type_id):
    """Long barrier tips are cut back at the pole boundary (iron web to the neighbouring pole)."""
    p = default_params(type_id)
    key = "l_barrier_v" if "l_barrier_v" in p else "l_barrier"
    p[key] = 60.0
    m = generate_machine(type_id, p, full_machine=True)
    pitch = math.pi / p["Zp"]
    from shapely.geometry import LineString

    r = 2 * p["r_out"]
    for k in range(2 * p["Zp"]):  # no air pocket on a pole boundary
        th = k * pitch
        assert m.rotor["barriers"].intersection(LineString([(0, 0), (r * math.cos(th), r * math.sin(th))])).length < 1e-6


def test_v_magnet_over_the_pole_boundary_is_invalid():
    p = default_params("ipmsm_v") | {"alpha_v": 170.0, "w_m": 60.0}
    assert not generate_machine("ipmsm_v", p, num_poles=2).valid


def test_every_template_starts_with_54_slots_and_6_poles():
    for type_id in MACHINE_TYPES:
        p = default_params(type_id)
        assert (p["N_slot"], 2 * p["Zp"]) == (54, 6), type_id


@pytest.mark.parametrize("arrangement_type", ["ipmsm_v", "outer_ipmsm_v"])
def test_corner_radius_keeps_the_slot_depth(arrangement_type):
    """The fillet lies inside H_s2: the slot gets no deeper with a larger corner radius, for both bottoms."""
    from torqueforge.geometry import default_params, generate_machine

    p0 = default_params(arrangement_type)
    nominal = p0["H_s0"] + p0["H_s1"] + p0["H_s2"]
    for bottom in ("straight", "curved"):
        areas, depths = [], []
        for r in (0.0, 0.5, 1.0):  # the outer-runner slot narrows towards its bottom
            p = p0 | {"R": r, "slot_bottom": bottom}
            m = generate_machine(arrangement_type, p, num_poles=1, num_slots=4)
            assert m.valid
            depths.append(m.stator_para["slot_depth"])
            areas.append(m.stator["coil_left"].area)
        assert areas[0] > areas[1] > areas[2]  # the fillets take copper area, not depth
        if bottom == "straight":
            assert depths == pytest.approx([nominal] * 3, abs=1e-9)
        else:  # outer slots: the concentric bottom lies slightly deeper at the corners, the fillets trim that
            assert all(nominal - 1e-9 <= d <= nominal + 0.05 for d in depths) and depths == sorted(depths)[::-1]


def test_curved_slot_bottom_is_concentric():
    from torqueforge.geometry import default_params, generate_machine

    p = default_params("ipmsm_v") | {"slot_bottom": "curved", "R": 0.0}
    m = generate_machine("ipmsm_v", p, num_poles=1, num_slots=1)
    # depth measured from the corner of the opening on the bore (as the slot depth everywhere)
    r_bottom = math.sqrt(p["R_in"] ** 2 - (p["B_s0"] / 2) ** 2) + p["H_s0"] + p["H_s1"] + p["H_s2"]
    xy = np.asarray(m.stator["coil_left"].exterior.coords)
    r = np.hypot(xy[:, 0], xy[:, 1])
    assert r.max() == pytest.approx(r_bottom, abs=1e-6)  # never deeper than the bottom circle
    assert np.sum(np.abs(r - r_bottom) < 1e-6) >= 5  # the bottom runs on it


def test_tooth_width_is_absolute():
    from torqueforge.geometry import default_params, generate_machine

    p = default_params("ipmsm_v") | {"tooth_width": 6.0}
    m = generate_machine("ipmsm_v", p, num_poles=1, num_slots=4)
    assert m.stator_para["slot_params"]["tooth_width"] == 6.0
    # parallel slot: B_s2 is the constant slot width, the tooth follows
    ps = generate_machine("ipmsm_v", p | {"slot_type": "parallel_slot", "B_s2": 5.0}, num_poles=1, num_slots=4)
    sp = ps.stator_para["slot_params"]
    assert sp["B_s1"] == sp["B_s2"] == 5.0 and sp["tooth_width"] != 6.0


SALIENT_FIELD_TYPES = ["eesm", "outer_eesm", "hesm_bar", "hesm_spoke", "double_eesm"]


def _corner_radii(type_id, tip, root, **more):
    p = default_params(type_id) | more
    for prefix in ("", "o_") if type_id.startswith("double") else ("",):
        p |= {f"{prefix}r_pole_tip": tip, f"{prefix}r_pole_root": root}
    return p


@pytest.mark.parametrize("type_id", SALIENT_FIELD_TYPES)
def test_pole_corner_radii_move_area_from_the_winding_space_into_the_iron(type_id):
    from torqueforge.geometry.shapes import union

    build = lambda tip, root: generate_machine(type_id, _corner_radii(type_id, tip, root), num_poles=2, num_slots=12)
    m0, tip, root, both = build(0.0, 0.0), build(1.5, 0.0), build(0.0, 1.5), build(1.5, 1.5)
    gain = lambda m: m.rotor["iron"].area - m0.rotor["iron"].area
    assert all(m.valid for m in (tip, root, both))
    assert gain(tip) > 0.1 and gain(root) > 0.1
    assert gain(both) == pytest.approx(gain(tip) + gain(root), rel=1e-3)  # two independent corners
    coil = lambda m: m.rotor["coil_left"].area + m.rotor["coil_right"].area
    assert coil(both) < coil(m0)  # the coil sits in one of the corners (inner rotor: shoe, outer rotor: yoke)
    assert union(*both.rotor.values()).area == pytest.approx(union(*m0.rotor.values()).area, rel=1e-5)
    parts = [g for k, g in both.rotor.items() if k != "air" and not k.startswith("barrier")]
    assert sum(g.area for g in parts) == pytest.approx(union(*parts).area, abs=1e-2)  # no overlaps


@pytest.mark.parametrize("type_id", ["eesm", "outer_eesm"])
def test_pole_tip_radius_is_a_tangent_arc_of_that_radius(type_id):
    """The corner under the shoe: the area cut off a right angle is (1 − π/4)·r² per corner, on both flanks."""
    r = 2.0
    m0 = generate_machine(type_id, _corner_radii(type_id, 0.0, 0.0), num_poles=1, num_slots=12)
    m1 = generate_machine(type_id, _corner_radii(type_id, r, 0.0), num_poles=1, num_slots=12)
    exact = 2 * (1 - math.pi / 4) * r**2
    assert m1.rotor["iron"].area - m0.rotor["iron"].area == pytest.approx(exact, rel=2e-2)  # 12 chords of the arc


@pytest.mark.parametrize("type_id", ["eesm", "outer_eesm"])
def test_pole_radius_clearing_the_coil_leaves_it_untouched(type_id):
    """The root radius lies in the free space below the coil of the inner rotor; a large tip radius is reported."""
    p = _corner_radii(type_id, 0.0, 0.5)
    m0 = generate_machine(type_id, _corner_radii(type_id, 0.0, 0.0), num_poles=1, num_slots=12)
    m1 = generate_machine(type_id, p, num_poles=1, num_slots=12)
    if type_id == "eesm":
        assert m1.rotor["coil_left"].area == pytest.approx(m0.rotor["coil_left"].area, rel=1e-9)
    with pytest.raises(ValueError, match="r_pt|radii"):
        generate_machine(type_id, _corner_radii(type_id, 40.0, 0.0), num_poles=1, num_slots=12)
    with pytest.raises(ValueError, match="r_pr|radii"):
        generate_machine(type_id, _corner_radii(type_id, 0.0, 40.0), num_poles=1, num_slots=12)


@pytest.mark.parametrize("type_id", ["outer_eesm", "double_eesm"])
def test_outer_rotor_coil_does_not_notch_the_yoke(type_id):
    """The flat coil ends on the yoke circle: the yoke keeps its round inside, no sharp corner is cut into it."""
    from torqueforge.geometry.catalog import outer_rotor_geom
    from torqueforge.geometry.shapes import disk, regions, union

    p = default_params(type_id)
    g = outer_rotor_geom(p) if type_id.startswith("double") else p
    m = generate_machine(type_id, p, num_poles=2 * p["Zp"], num_slots=p["N_slot"])
    outer_part = lambda poly: max(math.hypot(x, y) for x, y in poly.exterior.coords) > p["R_out"]
    coils = union(*(q for k in ("coil_left", "coil_right") for q in regions(m.rotor[k]) if outer_part(q)))
    r_y = max(math.hypot(x, y) for q in regions(coils) for x, y in q.exterior.coords)
    assert r_y < g["r_out"] - 2.0
    # every coil corner far from the pole lies on the one circle of the yoke
    assert coils.difference(disk(r_y + 1e-6, 2880)).area < 1e-6
    far = [math.hypot(x, y) for q in regions(coils) for x, y in q.exterior.coords if math.hypot(x, y) > r_y - 0.01]
    assert len(far) > 2 * p["Zp"] and max(far) - min(far) < 0.02


def test_pole_radii_with_a_tilted_flank_and_every_shoe_stay_symmetric():
    for shoe in ("curved", "sinusoidal", "concentric"):
        for angle in (0.0, 5.0):
            m = generate_machine("eesm", _corner_radii("eesm", 1.0, 1.0, pole_shoe_type=shoe, pole_angle=angle),
                                 num_poles=1, num_slots=12)
            assert m.valid and m.rotor["coil_left"].area == pytest.approx(m.rotor["coil_right"].area, rel=1e-6)


@pytest.mark.parametrize("key", ["r_pole_tip", "r_pole_root"])
@pytest.mark.parametrize("type_id", ["eesm", "outer_eesm", "hesm_bar", "double_eesm"])
def test_pole_radii_have_a_dimension_overlay(type_id, key):
    from torqueforge.dimensions import dimensions

    m = generate_machine(type_id, _corner_radii(type_id, 1.0, 1.0), num_poles=1, num_slots=12)
    assert [d.kind for d in dimensions(m, key)] == ["radius"]
    sharp = generate_machine(type_id, _corner_radii(type_id, 0.0, 0.0), num_poles=1, num_slots=12)
    assert [d.kind for d in dimensions(sharp, key)] == ["callout"]
    if type_id == "double_eesm":
        assert [d.kind for d in dimensions(m, "o_" + key)] == ["radius"]


def test_salient_poles_replace_the_cutout_radius():
    for t in ("eesm", "outer_eesm", "double_eesm"):
        assert "r_fillet" not in default_params(t) and "o_r_fillet" not in default_params(t)
        assert "r_pole_tip" in default_params(t)
    assert default_params("eesm")["r_pole_root"] == 0.0
    assert "r_fillet" in default_params("hesm_bar") and "r_fillet" in default_params("eesm_non_salient")

    # hybrid rotor: r_c rounds only the magnet pockets, the winding space stays as the two radii draw it
    p = default_params("hesm_bar")
    m0 = generate_machine("hesm_bar", p, num_poles=2, num_slots=12)
    m1 = generate_machine("hesm_bar", p | {"r_fillet": 1.0}, num_poles=2, num_slots=12)
    assert m1.rotor["coil_left"].area == pytest.approx(m0.rotor["coil_left"].area, rel=1e-9)
    assert m1.rotor["air"].area == pytest.approx(m0.rotor["air"].area, rel=1e-9)
    assert m1.rotor["magnets_north"].area < m0.rotor["magnets_north"].area


@pytest.mark.parametrize("type_id", ["ipmsm_v", "synrm", "synrm_salient", "ipmsm_spoke", "outer_ipmsm_v", "spmsm_cp"])
def test_cutout_corner_radius_rounds_the_iron_corners(type_id):
    """r_c moves area from the cut-outs into the iron (the corners), the rotor footprint and the sharp geometry for
    r_c = 0 stay; every cut-out region keeps fitting into the lamination."""
    from torqueforge.geometry.shapes import union

    p = default_params(type_id)
    m0 = generate_machine(type_id, p, num_poles=2, num_slots=12)
    m1 = generate_machine(type_id, p | {"r_fillet": 0.3}, num_poles=2, num_slots=12)
    assert m1.valid
    gain = m1.rotor["iron"].area - m0.rotor["iron"].area
    assert gain > 1e-3
    cut = lambda m: union(*(g for k, g in m.rotor.items() if k not in ("iron", "shaft"))).area  # keys may overlap
    lost = cut(m0) - cut(m1)
    assert gain == pytest.approx(lost, rel=1e-3)
    assert union(*m1.rotor.values()).area == pytest.approx(union(*m0.rotor.values()).area, rel=1e-6)
    assert generate_machine(type_id, p | {"r_fillet": 0.0}, num_poles=2, num_slots=12).rotor["iron"].equals(
        m0.rotor["iron"])


@pytest.mark.parametrize("type_id", ["synrm_salient", "spmsm_inset", "outer_synrm_salient", "ipmsm_spoke"])
def test_cutout_corner_radius_finds_the_same_corners_at_every_radius(type_id):
    """No corner may get lost at particular values of r_c (it would stay sharp without any notice): the area taken
    grows with r² at every radius. The number of pieces says nothing, hairlines may join corners."""
    from torqueforge.geometry.rotors.fillets import corner_pieces

    p = default_params(type_id)
    full = MACHINE_TYPES[type_id].build_rotor(p, 2 * p["Zp"], 0.0)[0]
    per_r2 = [corner_pieces(full, r).area / r**2 for r in (0.2, 0.3, 0.4, 0.5)]
    assert min(per_r2) > 0 and max(per_r2) == pytest.approx(min(per_r2), rel=0.1), per_r2


def test_cutout_corner_radius_too_large_is_reported():
    p = default_params("ipmsm_spoke") | {"r_fillet": 5.0}
    with pytest.raises(ValueError, match="Corner radius"):
        generate_machine("ipmsm_spoke", p, num_poles=1, num_slots=6)
    assert "r_fillet" not in default_params("spmsm")  # no cut-outs in the lamination


@pytest.mark.parametrize("type_id", [t for t in MACHINE_TYPES if t.startswith("hesm")])
def test_hybrid_rotor_adds_magnets_to_the_eesm(type_id):
    """HESM: the EESM rotor with magnets cut into its lamination; the field winding stays; polarity flips them."""
    from torqueforge.geometry.catalog import HESM_BASE
    from torqueforge.geometry.shapes import union

    p = default_params(type_id)
    m = generate_machine(type_id, p, num_poles=2, num_slots=12)
    base = generate_machine(HESM_BASE[type_id], p, num_poles=2, num_slots=12)
    assert m.valid
    mags = union(m.rotor["magnets_north"], m.rotor["magnets_south"])
    assert mags.area > 10 and m.rotor["iron"].intersection(mags).area < 1e-6
    assert m.rotor["iron"].area + mags.area == pytest.approx(base.rotor["iron"].area, abs=0.05)  # arcs
    coils = [k for k in ("coil_left", "coil_right", "coil") if k in base.rotor]
    assert all(m.rotor[k].equals(base.rotor[k]) for k in coils)
    assert "pm_polarity" not in p


@pytest.mark.parametrize("type_id", ["pmasynrm_u", "outer_pmasynrm_u"])
def test_u_barrier_magnets_are_rectangles_split_into_their_n_and_s_half(type_id):
    from torqueforge.plotting import magnet_layout

    # the thicker outer rotor of 0.1.2: on the thin default rotor the clamped centre magnet meets the side
    # magnets at the bends
    p = legacy_params(type_id) if type_id.startswith("outer") else default_params(type_id)
    for i in range(1, int(p["num_layers"]) + 1):
        p[f"Magnet_{i}"], p[f"MagnetSide_{i}"] = 40.0, 5.0  # centre magnets wider than the straight bottom
    m = generate_machine(type_id, p, num_poles=2)
    assert m.valid
    halves, arrows = magnet_layout(m)
    n_magnets = 2 * 3 * int(p["num_layers"])  # per pole and layer: centre + two side magnets
    assert len(arrows) == n_magnets and len(halves) == 2 * n_magnets
    for piece, _ in halves:  # a rectangle cut across its magnetisation: two rectangles
        assert piece.area == pytest.approx(piece.minimum_rotated_rectangle.area, rel=1e-6)
    _assert_north_halves_ahead(halves, arrows)


def _assert_north_halves_ahead(halves, arrows):
    """Every magnet: its N half (red) lies where the magnetisation arrow points, the S half behind it."""
    for x, y, ang, _ in arrows:
        u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        pt = Point(x, y)
        north = min((q for q, n in halves if n), key=pt.distance)
        south = min((q for q, n in halves if not n), key=pt.distance)
        assert north.distance(pt) < 1.5 and south.distance(pt) < 1.5
        assert (np.array(north.centroid.coords[0]) - south.centroid.coords[0]) @ u > 0


@pytest.mark.parametrize("type_id", ["spmsm", "ipmsm_v", "ipmsm_spoke", "spmsm_halbach", "outer_spmsm_halbach",
                                     "double_spmsm_halbach", "hesm_surface"])
def test_every_magnet_is_drawn_as_n_and_s_half(type_id):
    from shapely.ops import unary_union

    from torqueforge.plotting import magnet_layout

    m = generate_machine(type_id, default_params(type_id), num_poles=2)
    halves, arrows = magnet_layout(m)
    mags = unary_union([m.rotor[k] for k in ("magnets_north", "magnets_south") if k in m.rotor])
    assert unary_union([q for q, _ in halves]).symmetric_difference(mags).area < 1e-3 * mags.area
    _assert_north_halves_ahead(halves, arrows)


def _halbach_rel(m, outer=False):
    """Magnetisation of the Halbach segments relative to the radial direction at their centre, electrical degrees
    (0 = radially outwards / north), sorted by angle."""
    from torqueforge.geometry.rotors.extra import halbach_segments

    p = m.rotor_para["parameters"]
    zp = p["Zp"]
    segs = halbach_segments(p, zp, 2, 0.0, False)
    return [(round(math.degrees(t1 - t0) * zp, 6), rel) for t0, t1, _, rel in segs]


def test_halbach_equal_segments_keep_the_steps_of_180_over_m():
    p = default_params("spmsm_halbach") | {"segments": 2}
    m = generate_machine("spmsm_halbach", p, num_poles=2)
    rel = _halbach_rel(m)
    assert [w for w, _ in rel] == [90.0] * 4
    assert [r for _, r in rel] == [-45.0, 45.0, 135.0, 225.0]


@pytest.mark.parametrize(("extra", "expected"), [
    ({"segments": 2, "halbach_main": 0.6}, [(36.0, -90.0), (108.0, 0.0), (72.0, 90.0), (108.0, 180.0), (36.0, 270.0)]),
    ({"segments": 3, "halbach_main": 0.5}, [(45.0, -60.0), (90.0, 0.0), (45.0, 60.0), (45.0, 120.0), (90.0, 180.0),
                                            (45.0, 240.0)]),
    ({"segments": 3, "halbach_angles": "custom", "halbach_side_angle": 45.0},
     [(45.0, -45.0), (90.0, 0.0), (45.0, 45.0), (45.0, 135.0), (90.0, 180.0), (45.0, 225.0)]),
    ({"segments": 3, "halbach_angles": "law"}, [(45.0, -67.5), (90.0, 0.0), (45.0, 67.5), (45.0, 112.5),
                                                (90.0, 180.0), (45.0, 247.5)]),
])
def test_halbach_main_magnet_with_side_magnets(extra, expected):
    """Radial main magnet on the pole axis (width α_main·τ_p), side magnets in between; the side magnets on the edges
    of a two-pole sector are cut there."""
    p = default_params("spmsm_halbach") | {"halbach_layout": "main"} | extra
    m = generate_machine("spmsm_halbach", p, num_poles=2)
    assert m.valid
    got = _halbach_rel(m)
    assert [w for w, _ in got] == pytest.approx([w for w, _ in expected])
    assert [r for _, r in got] == pytest.approx([r for _, r in expected])
    # the drawn directions: main magnets radial, outwards on the north pole
    zp = p.get("Zp", m.params["Zp"])
    th_c = math.degrees(math.pi / zp / 2)
    near = min(m.rotor_para["magnet_dirs"], key=lambda d: abs(math.degrees(math.atan2(d[0][1], d[0][0])) - th_c))
    assert near[1] == pytest.approx(th_c)


@pytest.mark.parametrize("type_id", ["spmsm_halbach", "outer_spmsm_halbach", "double_spmsm_halbach"])
def test_halbach_main_layout_full_rotor_is_valid(type_id):
    p = default_params(type_id)
    for k in [k for k in p if k.endswith("halbach_layout")]:
        p[k] = "main"
    m = generate_machine(type_id, p, num_poles=2 * int(m_zp(type_id)))
    assert m.valid


def m_zp(type_id):
    return generate_machine(type_id, default_params(type_id)).params["Zp"]


@pytest.mark.parametrize("type_id", ["pmasynrm", "outer_pmasynrm"])
def test_fluid_barriers_have_no_side_magnets(type_id):
    assert not any(k.startswith("MagnetSide_") for k in default_params(type_id))
    p = default_params(type_id)
    base = generate_machine(type_id, p).rotor
    old = generate_machine(type_id, p | {"MagnetSide_1": 5.0, "MagnetSide_2": 5.0}).rotor  # an old project
    for k in ("magnets_north", "magnets_south"):
        assert old[k].equals(base[k])


def test_hybrid_magnets_that_do_not_fit_are_reported():
    with pytest.raises(ValueError, match="do not fit"):
        generate_machine("hesm_bar", default_params("hesm_bar") | {"pm_w": 40.0}, num_poles=1, num_slots=6)


@pytest.mark.parametrize("type_id", ["pmasynrm", "pmasynrm_u", "outer_pmasynrm"])
def test_magnets_split_by_a_centre_web_get_a_direction_each(type_id):
    p = default_params(type_id)
    for i in range(1, int(p["num_layers"]) + 1):
        p[f"Web_{i}"], p[f"MagnetSide_{i}"] = 2.0, 4.0
    m = generate_machine(type_id, p)
    assert m.valid
    labels = [Point(pt) for pt, _ in m.rotor_para["magnet_dirs"]]
    for key in ("magnets_north", "magnets_south"):
        for part in getattr(m.rotor[key], "geoms", [m.rotor[key]]):
            if part.area > 1e-3:
                assert any(part.buffer(1e-6).contains(q) for q in labels), (key, part.centroid)


@pytest.mark.parametrize("type_id", ["spmsm_halbach", "outer_spmsm_halbach"])
def test_halbach_highlight_lies_on_the_magnets(type_id):
    from shapely.ops import unary_union

    from torqueforge.dimensions import dimensions

    p = default_params(type_id) | {"Zp": 4, "segments": 4, "halbach_layout": "main"}
    m = generate_machine(type_id, p, num_poles=1)
    mags = unary_union([m.rotor["magnets_north"], m.rotor["magnets_south"]]).buffer(0.1)
    for key in ("halbach_mode", "halbach_layout"):
        regs = [d.geom for d in dimensions(m, key) if d.kind == "region"]
        assert regs and all(g.difference(mags).area < 1e-3 * g.area for g in regs), key


def test_halbach_segment_cut_at_the_sector_edge_is_one_half():
    """The tangential side magnet on the pole boundary is cut by a one-pole sector: each piece is one whole half."""
    from torqueforge.plotting import magnet_layout

    p = default_params("outer_spmsm_halbach") | {"Zp": 4, "segments": 4, "halbach_layout": "main"}
    m = generate_machine("outer_spmsm_halbach", p, num_poles=1)
    halves, _ = magnet_layout(m)
    edge = [(q, n) for q, n in halves if q.bounds[1] < 1e-6]  # on the sector edge y = 0
    assert len(edge) == 1


@pytest.mark.parametrize(("type_id", "zp"), [("ipmsm_v", 4), ("ipmsm_v", 8), ("ipmsm_double_v", 5), ("ipmsm_delta", 5),
                                             ("synrm_u", 5), ("outer_eesm", 2), ("outer_spmsm_loaf", 2),
                                             ("double_ipmsm_v", 4)])
def test_rotor_is_fitted_to_a_new_pole_count(type_id, zp):
    """A default rotor that overlaps at another pole count: the dimensions tied to the pole pitch shrink as far as
    needed; a valid rotor is left as it is."""
    from torqueforge.geometry.catalog import apply_gap_drives
    from torqueforge.geometry.machine import fit_rotor_to_poles

    p0 = default_params(type_id)
    assert fit_rotor_to_poles(type_id, p0) == {}
    p = p0 | {"Zp": zp}
    p |= apply_gap_drives(type_id, p)
    upd = fit_rotor_to_poles(type_id, p)
    assert upd and all(0 < v < p[k] for k, v in upd.items())
    q = p | upd
    q |= apply_gap_drives(type_id, q)
    assert generate_machine(type_id, q, num_poles=2).valid


def test_slots_deeper_than_the_stator_ring_are_an_error():
    p = default_params("ipmsm_v")
    with pytest.raises(ValueError, match="do not fit into the stator ring"):
        generate_machine("ipmsm_v", p | {"R_in": p["R_out"] - 1.0})


@pytest.mark.parametrize("type_id", ["ipmsm_v", "outer_ipmsm_v", "double_ipmsm_v", "ipmsm_double_v", "ipmsm_delta"])
def test_v_magnets_keep_their_share_of_the_pole(type_id):
    """More poles: magnet widths and the depth of the V apex below the rotor surface at the gap shrink with the chord
    of the pole pitch – the V keeps its shape (a deep, narrow V would short-circuit its own flux)."""
    from torqueforge.geometry.catalog import apply_gap_drives, rotor_for_pole_pairs

    p = default_params(type_id)
    k = math.sin(math.pi / 10) / math.sin(math.pi / 6)  # Z_p 3 -> 5
    upd = rotor_for_pole_pairs(type_id, p, 3, 5)
    apex = "r_apex1" if "r_apex1" in p else "r_apex"
    surface = "r_in" if type_id.startswith("outer_") else "r_out"
    assert upd[apex] - p[surface] == pytest.approx((p[apex] - p[surface]) * k, abs=1e-3)
    width = next(key for key in ("w_m", "w_m1", "w_m_v") if key in p)
    assert upd[width] == pytest.approx(p[width] * k, abs=1e-3)
    q = p | {"Zp": 5} | upd
    q |= apply_gap_drives(type_id, q)
    assert generate_machine(type_id, q, num_poles=2).valid
