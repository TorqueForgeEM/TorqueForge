"""Geometry inputs: zero tooth-tip height, smallest air gap, check() of a rotor that cannot be built, pole head and
slot count of the non-salient rotor, rotor tab and title names, overlapping double-V layers, radial magnetisation of the
outer SPMSM, project-file inputs out of range, magnets without remanence, renamed public names."""

import copy
import math

import pytest

from torqueforge import api
from torqueforge.femm.model import MAGNET_GROUP
from torqueforge.geometry import default_params, generate_machine
from torqueforge.geometry.catalog import MACHINE_TYPES
from torqueforge.geometry.machine import machine_name
from torqueforge.naming import public_name


def _from_inputs(type_id: str, section: str, **values) -> api.Model:
    inp = copy.deepcopy(api.Model(type_id)._inp)
    inp[section].update(values)
    return api.Model.from_inputs(inp)


# ---------------------------------------------------------------------- tooth-tip height 0
@pytest.mark.parametrize("type_id", ["ipmsm_v", "spmsm", "outer_spmsm", "double_spmsm"])
def test_zero_tooth_tip_height_builds_the_femm_model(type_id):
    m = api.Model(type_id).set("H_s1", 0.0)
    assert m.check() == []
    with_tip = len(api.Model(type_id).femm_model().sketch.labels)
    # no wedge region and no wedge label: one label less per drawn slot
    assert len(m.femm_model().sketch.labels) < with_tip


def test_zero_tooth_tip_heights_of_the_yokeless_stator():
    m = api.Model("double_spmsm").set("stator_type", "yokeless").set("H_s1", 0.0).set("so_H_s1", 0.0)
    assert m.check() == []
    m.femm_model()


# ---------------------------------------------------------------------- smallest air gap
@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "outer_spmsm", "double_spmsm"])
def test_air_gap_minimum_builds_and_below_is_refused(type_id):
    assert api.Model(type_id).describe("air_gap")["minimum"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="minimum"):
        api.Model(type_id).set("air_gap", 0.05)
    api.Model(type_id).set("air_gap", 0.1).femm_model()


def test_derived_air_gap_below_the_minimum_is_named():
    p = default_params("ipmsm_v")
    p["r_out"] = p["R_in"] - 0.01  # (the rotor radius drives)
    with pytest.raises(ValueError, match=r"air gap is 0\.01 mm: at least 0\.1 mm"):
        generate_machine("ipmsm_v", p)


# ---------------------------------------------------------------------- rotor that cannot be built
def test_check_lists_a_rotor_that_cannot_be_built():
    problems = _from_inputs("spmsm_bar", "rotor", w_m=140.0).check()  # no exception
    assert any("wider than the back iron" in p for p in problems)
    assert repr(api.Model("spmsm_bar").get("r_iron_out")) == "67.26"


# ---------------------------------------------------------------------- non-salient rotor inputs
@pytest.mark.parametrize("type_id", ["eesm_non_salient", "outer_eesm_non_salient", "hesm_ns_v"])
@pytest.mark.parametrize("head", [1.0, 100.0])
def test_pole_head_outside_its_share_is_named(type_id, head):
    (problem,) = [p for p in api.Model(type_id).set("alpha_pole_head", head).check() if p.startswith("Geometry")]
    assert "outside 10–70 % of the pole pitch" in problem


@pytest.mark.parametrize("type_id", ["eesm_non_salient", "outer_eesm_non_salient"])
def test_odd_rotor_slot_count_is_named(type_id):
    problems = api.Model(type_id).set("N_r_slots_per_pole", 5).check()
    assert any("N_r = 5: use an even number" in p for p in problems)


# ---------------------------------------------------------------------- names
def test_outer_rotor_tabs_name_the_design():
    tabs = {t: mt.rotor_tab for t, mt in MACHINE_TYPES.items() if mt.arrangement == "outer"}
    assert tabs["outer_spmsm"] == "Outer Rotor (SPMSM)"
    assert all(tab.startswith("Outer Rotor (") for tab in tabs.values())


def test_imported_rotor_is_named_in_the_title():
    assert machine_name("ipmsm_v", {}) == MACHINE_TYPES["ipmsm_v"].name
    assert machine_name("ipmsm_v", {"rotor_import": object()}) == "Imported rotor (DXF) + parametric stator"
    assert machine_name("ipmsm_v", {"stator_import": object()}).endswith("+ imported stator (DXF)")


# ---------------------------------------------------------------------- overlapping double-V layers
def test_overlapping_double_v_layers_name_the_inputs():
    (problem,) = api.Model("ipmsm_double_v").set("Zp", 7).check()
    assert "magnet layers overlap" in problem and "r_apex1" in problem and "r_apex2" in problem


# ---------------------------------------------------------------------- outer SPMSM: radial magnetisation
def _magnet_labels(m):
    return [lb for lb in m.femm_model().sketch.labels if lb.group == MAGNET_GROUP]


@pytest.mark.parametrize(("type_id", "key", "extra"), [("outer_spmsm", "magnetization", {}),
                                                       ("double_spmsm", "o_magnetization", {}),
                                                       ("double_spmsm", "o_magnetization", {"flux_path": "parallel"})])
def test_outer_spmsm_radial_magnets_point_radially_everywhere(type_id, key, extra):
    def model(mode):
        m = api.Model(type_id)
        for k, v in extra.items():
            m.set(k, v)
        return m.set(key, mode)

    parallel = {(round(lb.x, 6), round(lb.y, 6)): lb.magdir for lb in _magnet_labels(model("parallel"))}
    radial = [lb for lb in _magnet_labels(model("radial")) if isinstance(lb.magdir, str)]
    assert radial  # the outer rotor's magnets: a FEMM formula, radial at every point
    for lb in radial:
        ang = parallel[(round(lb.x, 6), round(lb.y, 6))]  # along the pole axis: same sense as the radial direction
        outwards = math.cos(math.radians(ang) - math.atan2(lb.y, lb.x)) > 0
        assert lb.magdir == ("theta" if outwards else "theta+180")


# ---------------------------------------------------------------------- inputs of project files out of range
@pytest.mark.parametrize(("type_id", "section", "values", "text"), [
    ("ipmsm_v", "stator", {"B_s0": -1.0}, "slot_opening_width = -1 is outside its range ≥ 0"),
    ("outer_spmsm", "stator", {"R_in": -5.0}, "stator_inner_radius = -5 is outside its range ≥ 0"),
    ("ipmsm_v", "stator", {"Zp": 0}, "pole_pairs = 0 is outside its range 1…24"),
    ("ipmsm_v", "stator", {"R_out": float("nan")}, "stator_outer_radius = nan is not a finite number"),
    ("ipmsm_v", "stator", {"skew_steps": 0}, "rotor_skew_steps = 0 is outside its range 1…12"),
])
def test_project_inputs_out_of_range_are_listed(type_id, section, values, text):
    assert _from_inputs(type_id, section, **values).check() == [text]


def test_default_models_have_no_problems():
    for type_id in ("ipmsm_v", "spmsm_bar", "eesm_non_salient", "outer_spmsm", "double_spmsm", "hesm_ns_v"):
        assert api.Model(type_id).check() == [], type_id


# ---------------------------------------------------------------------- magnets without remanence
def test_magnets_without_remanence_are_a_problem():
    m = api.Model("spmsm").set("magnet_grade", "custom")
    m.set("magnet_remanence_temperature_coefficient", -0.5).set("magnet_temperature", 230.0)
    problems = m.check()
    assert any(p.startswith("Magnets: at 230 °C the remanence B_r drops to 0") for p in problems)
    with pytest.raises(ValueError, match="remanence"):
        m.run("static")  # refused before FEMM starts
    assert not any(p.startswith("Magnets") for p in m.set("magnet_temperature", 120.0).check())


# ---------------------------------------------------------------------- one spelling
def test_center_web_width_has_one_spelling():
    assert public_name("Web_1") == "layer1_center_web_width" == public_name("w_web1")
    m = api.Model("synrm")
    names = m.keys()
    assert "layer1_center_web_width" in names and "layer1_centre_web_width" not in names
    with pytest.raises((KeyError, ValueError)):
        m.set("layer1_centre_web_width", 0.5)


def test_derived_gap_dimension_is_left_to_the_geometry_check():
    m = api.Model("spmsm").set("rotor_iron_outer_radius", 100.0)  # the rotor drives: the air gap follows (< 0)
    problems = m.check()
    assert len(problems) >= 1 and problems[0].startswith("Geometry error") and "R_in" in problems[0]
