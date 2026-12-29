"""A geometry is valid only if it can be built as a FEMM model; clipped inputs are visible."""

import json
import math

import pytest

from torqueforge import api
from torqueforge.dimensions import dimensions
from torqueforge.geometry import default_params, generate_machine
from torqueforge.geometry.catalog import MACHINE_TYPES, rotor_for_pole_pairs
from torqueforge.geometry.shapes import disk


def _r_max(g) -> float:
    return max(math.hypot(x, y) for q in getattr(g, "geoms", [g]) for x, y in q.exterior.coords)


def _error(type_id: str, **changes) -> str:
    """The geometry error ``check()`` reports for the default machine with ``changes`` (from the inputs, no limits)."""
    with pytest.raises(ValueError) as e:
        generate_machine(type_id, default_params(type_id) | changes)
    return str(e.value)


# ---------------------------------------------------------------------- eccentric pole shoe inside r_out
@pytest.mark.parametrize("type_id", ["eesm", "hesm_surface", "hesm_bar", "double_eesm"])
@pytest.mark.parametrize("drop", [None, 0.0, 4.5])
def test_eccentric_pole_shoe_stays_inside_the_rotor(type_id, drop):
    p = default_params(type_id) | ({} if drop is None else {"hps_c": drop})
    m = generate_machine(type_id, p, full_machine=True)
    assert m.valid
    for key in ("iron", "magnets_north", "magnets_south"):
        g = m.rotor.get(key)
        if g is not None and not g.is_empty:
            inner = g.intersection(disk(p["R_in"], 720))  # double rotor: the inner rotor only
            assert _r_max(inner) <= m.params["r_out"] + 1e-6, key
    assert m.rotor["iron"].intersection(m.stator["iron"]).area < 1e-6


def test_eccentric_pole_shoe_drop_is_measured_from_the_rotor_circle():
    p = default_params("eesm")
    m = generate_machine("eesm", p)
    fr = m.rotor_para["frame"]
    x6, y6 = fr["points"]["p6"]
    assert math.sqrt(p["r_out"] ** 2 - x6**2) - y6 == pytest.approx(p["hps_c"])
    # air gap at the tips: about δ + h_ps,c
    assert p["R_in"] - math.hypot(x6, y6) == pytest.approx(p["air_gap"] + p["hps_c"], abs=0.15)
    with pytest.raises(ValueError, match="h_ps,c"):
        generate_machine("eesm", p | {"hps_c": -1.0})


@pytest.mark.parametrize("zp", [2, 4])
def test_eesm_with_other_pole_pairs_keeps_the_shoe_inside(zp):
    m = api.Model("eesm").set("Zp", zp)
    mc = m.machine(full=True)
    assert mc.valid
    assert _r_max(mc.rotor["iron"]) <= mc.params["r_out"] + 1e-6


def test_concentric_pole_tip_must_leave_a_shoe():
    assert "Pole tip depth h_pt" in _error("eesm", pole_shoe_type="concentric", pole_tip_depth=1.0)


# ---------------------------------------------------------------------- stator slots
def test_slot_opening_wider_than_the_slot_pitch_names_b_s0():
    msg = _error("ipmsm_v", B_s0=12.5)
    assert "B_s0 = 12.5" in msg and "slot pitch" in msg
    assert not api.Model("ipmsm_v").set("B_s0", 12.5).valid
    assert any("B_s0" in c for c in api.Model("ipmsm_v").set("B_s0", 12.5).check())


@pytest.mark.parametrize(("type_id", "zp"), [("ipmsm_v", 2), ("outer_spmsm", 2), ("double_spmsm", 2)])
def test_few_slots_leaving_the_stator_ring_are_reported(type_id, zp):
    msg = _error(type_id, Zp=zp, N_slot=3)
    assert "slots reach" in msg and "N_slot = 3" in msg


# ---------------------------------------------------------------------- double V
@pytest.mark.parametrize("changes", [{"R_in": 65.7}, {"r_out": 64.8, "gap_drive": "rotor"}, {"r_apex1": 69.3},
                                     {"w_m1": 60.0}, {"w_bridge1": 7.5}])
def test_double_v_magnets_outside_the_rotor_are_invalid(changes):
    m = api.Model("ipmsm_double_v")
    for k, v in changes.items():
        m.set(k, v)
    assert not m.valid
    assert m.check()


# ---------------------------------------------------------------------- non-salient field-winding rotor
@pytest.mark.parametrize("type_id", ["eesm_non_salient", "hesm_ns_bar", "outer_eesm_non_salient"])
def test_overlapping_rotor_slots_are_reported(type_id):
    assert "rotor slots overlap" in _error(type_id, Zp=6, alpha_pole_head=20.0)
    assert "rotor slots overlap" in _error(type_id, N_r_slots_per_pole=12)


@pytest.mark.parametrize("type_id", ["eesm_non_salient", "hesm_ns_v", "double_eesm_non_salient"])
def test_non_salient_rotor_follows_more_pole_pairs(type_id):
    m = api.Model(type_id).set("Zp", 4)
    assert m.valid, m.check()
    m.femm_model()  # buildable
    upd = rotor_for_pole_pairs("eesm_non_salient", {"alpha_pole_head": 20.0, "B_r2": 5.5, "B_r0": 2.0}, 3, 4)
    assert upd["alpha_pole_head"] == pytest.approx(15.0)
    assert upd["B_r2"] < 5.5


# ---------------------------------------------------------------------- rotor rings
@pytest.mark.parametrize("type_id", ["ipmsm_double_v", "ipmsm_delta", "synrm_arc", "eesm_non_salient"])
def test_shaft_larger_than_the_rotor_is_reported(type_id):
    p = default_params(type_id)
    r_rotor = MACHINE_TYPES[type_id].outer_radius(p)
    assert "Shaft radius r_in" in _error(type_id, r_in=r_rotor + 5)
    p_full = p | {"r_in": r_rotor + 5}
    with pytest.raises(ValueError):  # the sector view and the full machine agree
        generate_machine(type_id, p_full, full_machine=True)


def test_outer_rotor_inside_its_air_gap_radius_is_reported():
    assert "Outside radius r_out" in _error("outer_spmsm", r_out=41.5)
    m = api.Model("outer_ipmsm_v").set("R_out", 140.0)
    assert not m.valid
    assert any("Outside radius r_out" in c for c in m.check())


# ---------------------------------------------------------------------- ratios and angles
@pytest.mark.parametrize(("key", "lo", "hi"), [("alpha_m", 0.05, 1.0), ("alpha_pu", 0.05, 0.95),
                                               ("alpha_v", 10.0, 180.0), ("pole_angle", -45.0, 45.0)])
def test_ratio_and_angle_inputs_have_limits(key, lo, hi):
    types = [t for t, mt in MACHINE_TYPES.items() if any(q.key in (key, "o_" + key) for q in mt.rotor_params)]
    assert types
    for t in types:
        for q in MACHINE_TYPES[t].rotor_params:
            if q.key in (key, "o_" + key):
                assert (q.minimum, q.maximum) == (lo, hi), (t, q.key)
    with pytest.raises(ValueError):
        api.Model(types[0]).set(key, hi + 1.0)


def test_magnets_of_neighbouring_poles_overlapping_are_invalid():
    p = default_params("spmsm") | {"alpha_m": 1.5}  # e.g. from an old project file (no input limits there)
    assert not generate_machine("spmsm", p).valid
    assert generate_machine("spmsm", p | {"alpha_m": 1.0}).valid  # touching magnets


# ---------------------------------------------------------------------- Δ outer rotor
@pytest.mark.parametrize("type_id", ["outer_ipmsm_delta", "double_ipmsm_delta"])
def test_bar_pockets_of_the_outer_delta_rotor_end_at_the_v_magnets(type_id):
    m = generate_machine(type_id, default_params(type_id), num_poles=2)
    mags = m.rotor["magnets_north"].union(m.rotor["magnets_south"])
    assert m.valid
    assert mags.intersection(m.rotor["barriers"]).area < 1e-3


def test_default_outer_double_v_magnets_inside_the_rotor():
    p = default_params("outer_ipmsm_double_v")
    m = generate_machine("outer_ipmsm_double_v", p, full_machine=True)
    mags = m.rotor["magnets_north"].union(m.rotor["magnets_south"])
    assert _r_max(mags) <= p["r_out"] + 1e-6


# ---------------------------------------------------------------------- JSON export
@pytest.mark.parametrize("type_id", ["outer_spmsm", "hesm_surface", "double_eesm", "double_ipmsm_v"])
@pytest.mark.parametrize("full", [False, True])
def test_json_export_of_every_kind_of_rotor(tmp_path, type_id, full):
    path = tmp_path / f"{type_id}.json"
    api.Model(type_id).export_geometry(str(path), full=full)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["type_id"] == type_id
    assert data["rotor"]["iron"]["type"] in ("Polygon", "MultiPolygon")


# ---------------------------------------------------------------------- valid means buildable
@pytest.mark.parametrize(("type_id", "changes"), [
    ("eesm", {"Zp": 2}),
    ("double_eesm", {"outer_shift": 1}),
    ("double_eesm", {"outer_shift": 3}),
    ("double_eesm", {"flux_path": "parallel"}),
    ("spmsm_inset", {"Zp": 1}),
    ("spmsm_cp", {"Zp": 1}),
    ("synrm_salient", {"Zp": 1}),
    ("outer_spmsm_halbach", {"Zp": 1}),
    ("outer_ipmsm_v", {"Zp": 2}),
    ("outer_ipmsm_delta", {"Zp": 2}),
    ("outer_ipmsm_double_v", {"Zp": 2}),
])
def test_valid_geometry_builds_as_femm_model(type_id, changes):
    m = api.Model(type_id)
    for k, v in changes.items():
        m.set(k, v)
    assert m.valid, m.check()
    m.femm_model()


def test_outer_v_rotor_keeps_its_yoke_with_fewer_poles():
    p = default_params("outer_ipmsm_v")
    upd = rotor_for_pole_pairs("outer_ipmsm_v", p, 3, 2)
    assert upd["r_apex"] > p["r_apex"]
    assert upd["r_out"] - upd["r_apex"] == pytest.approx(p["r_out"] - p["r_apex"], abs=1e-3)


def test_neighbouring_pole_check_needs_no_more_than_the_view():
    for t in MACHINE_TYPES:  # every default: sector, two poles and the full machine are valid
        p = default_params(t)
        for kw in ({"num_poles": 1}, {"num_poles": 2}, {"full_machine": True}):
            assert generate_machine(t, p, **kw).valid, (t, kw)


# ---------------------------------------------------------------------- overlays show the built length
def _texts(type_id: str, key: str, **changes) -> list[str]:
    m = generate_machine(type_id, default_params(type_id) | changes, num_poles=1)
    return [d.text for d in dimensions(m, key) if d.text]


def test_spoke_outer_bridge_shows_the_built_bridge():
    (text,) = _texts("ipmsm_spoke", "w_bridge_out")
    assert text.startswith("w_bridge,out = 4.00 mm") and "min. 1.50" in text
    (text,) = _texts("ipmsm_spoke", "l_m", l_m=40.0)  # shortened to keep the bridge
    assert "(input 40.00)" in text


def test_shortened_barriers_and_magnets_show_the_drawn_length():
    assert _texts("ipmsm_v", "l_barrier") == ["l_barrier = 6.00 mm (input 7.00)"]
    assert _texts("ipmsm_v", "h_m") == [f"h_m = {default_params('ipmsm_v')['h_m']:.2f} mm"]  # unchanged: no brackets
    (text,) = _texts("ipmsm_double_v", "w_m1")
    assert "(input 12.00)" in text
    (text,) = _texts("ipmsm_delta", "l_barrier_v")
    assert "(input 26.00)" in text


def test_pole_tip_depth_is_drawn_from_the_apex():
    texts = _texts("eesm", "pole_tip_depth", pole_shoe_type="concentric")
    assert texts[0] == "tip depth = 4.00 mm"
    assert texts[1].startswith("tip thickness = 0.31")


def test_non_salient_rotor_shows_the_drawn_pole_head_and_slot_depth():
    (text,) = _texts("eesm_non_salient", "alpha_pole_head", alpha_pole_head=6.0)  # 10 % of the pole pitch: drawn
    assert text == "pole head = 6.0°"
    (text,) = _texts("eesm_non_salient", "H_r2", H_r2=60.0, B_r2=3.0)  # ends 3 mm above the shaft
    assert "(input 60.00)" in text


def test_v_magnet_that_cannot_be_shortened_is_reported():
    msg = _error("ipmsm_v", r_apex=66.0)
    assert "outer bridge" in msg and "w_m" in msg



# ---------------------------------------------------------------------- full machine: no region split at a pole boundary
@pytest.mark.parametrize("type_id", ["eesm", "hesm_bar", "outer_spmsm", "outer_spmsm_bar", "outer_spmsm_cp", "spmsm_cp",
                                     "double_spmsm", "double_spmsm_cp", "double_eesm"])
@pytest.mark.parametrize("changes", [{}, {"Zp": 4, "N_slot": 48}])
def test_full_machine_keeps_pockets_on_pole_boundaries_whole(type_id, changes):
    from torqueforge.geometry.shapes import regions

    m = generate_machine(type_id, default_params(type_id) | changes, full_machine=True)
    for side in (m.rotor, m.stator):
        for key, g in side.items():
            pieces = regions(g) if g is not None else []
            for i in range(len(pieces)):
                for j in range(i + 1, len(pieces)):
                    shared = pieces[i].buffer(1e-5).intersection(pieces[j].buffer(1e-5))
                    assert shared.is_empty or shared.length < 0.05, (key, i, j)  # touching at a point at most


def test_full_eesm_air_has_one_pocket_set_per_pole():
    from torqueforge.geometry.shapes import regions

    p = default_params("eesm")
    sector = generate_machine("eesm", p)
    full = generate_machine("eesm", p, full_machine=True)
    # per pole: the interpolar pockets are halved by the sector edges, each whole one belongs to two poles
    assert len(regions(full.rotor["air"])) == 2 * p["Zp"] * len(regions(sector.rotor["air"])) // 2


@pytest.mark.parametrize("type_id", ["eesm", "hesm_v", "hesm_surface"])
def test_small_real_pockets_get_a_femm_label(type_id):
    """At Z_p = 4 the EESM/HESM rotor has a 0.03 mm² air pocket between field coil, pole separator and pole
    boundary; it is not hair-thin, so it gets its own label and the FEMM model builds (it failed with "region
    without label")."""
    from torqueforge.api import Model

    m = Model(type_id)
    m.set("Zp", 4)
    m.femm_model()  # raises on a region without label
