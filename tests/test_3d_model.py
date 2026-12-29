"""3D model from the 2D cross-section (package ``torqueforge3d``)."""

import math

import pytest

from torqueforge.api import Model
from torqueforge3d import GAP, ROTOR, STATOR, AxialLayout, build_model3d
from torqueforge3d.layout import regions_2d


@pytest.fixture(scope="module")
def ipm():
    return Model("ipmsm_v").femm_model()


def _area(model2d, material):
    return sum(r.polygon.area for r in regions_2d(model2d) if r.material == material)


# ---------------------------------------------------------------------------------------------- axial layout
def test_axial_layout_rotor_overhang():
    ax = AxialLayout(100.0, 120.0, 0.0, 15.0)
    assert ax.part_range(STATOR) == (-50.0, 50.0)
    assert ax.part_range(ROTOR) == (-60.0, 60.0)
    assert ax.domain == (-75.0, 75.0)
    assert ax.overhang == (10.0, 10.0)
    assert ax.slices() == [(-75.0, -60.0), (-60.0, -50.0), (-50.0, 50.0), (50.0, 60.0), (60.0, 75.0)]


def test_axial_layout_offset_and_half():
    ax = AxialLayout(100.0, 120.0, 5.0, 0.0)
    assert ax.overhang == (5.0, 15.0)
    assert ax.slices() == [(-55.0, -50.0), (-50.0, 50.0), (50.0, 65.0)]
    half = AxialLayout(100.0, 120.0, 0.0, 10.0, half=True)
    assert half.domain == (0.0, 70.0)
    assert half.slices() == [(0.0, 50.0), (50.0, 60.0), (60.0, 70.0)]
    same = AxialLayout(100.0, 100.0)
    assert same.slices() == [(-50.0, 50.0)] and same.overhang == (0.0, 0.0)
    shorter = AxialLayout(100.0, 90.0)  # a rotor shorter than the stator works the same way
    assert shorter.overhang == (-5.0, -5.0)


def test_axial_layout_rejects_bad_input():
    with pytest.raises(ValueError):
        AxialLayout(100.0, 0.0)
    with pytest.raises(ValueError):
        AxialLayout(100.0, 110.0, end_space=-1.0)
    with pytest.raises(ValueError):
        AxialLayout(100.0, 110.0, rotor_offset=5.0, half=True)


# ------------------------------------------------------------------------------------------------ regions
def test_regions_cover_the_cross_section(ipm):
    regs = regions_2d(ipm)
    labelled = [lb for lb in ipm.sketch.labels if lb.material != "<No Mesh>"]
    assert len([r for r in regs if r.part != GAP]) == len(labelled)
    gaps = [r for r in regs if r.part == GAP]
    assert len(gaps) == 1  # the band between the arcs of the air-gap element
    age = ipm.ages[0]
    sector = math.radians(ipm.symmetry.angle_deg)
    assert gaps[0].polygon.area == pytest.approx(sector / 2 * (age["r_out"] ** 2 - age["r_in"] ** 2), rel=1e-4)
    for i, a in enumerate(regs):  # no overlaps
        for b in regs[i + 1:]:
            assert a.polygon.intersection(b.polygon).area < 1e-6


def test_volumes_follow_the_part_lengths(ipm):
    m3 = build_model3d(ipm, rotor_length=130.0, rotor_offset=4.0, end_space=10.0)
    vol = m3.layout.volumes()
    assert vol["Magnet"] == pytest.approx(_area(ipm, "Magnet") * 130.0)
    assert vol["Rotor iron"] == pytest.approx(_area(ipm, "Rotor iron") * 130.0)
    assert vol["Shaft"] == pytest.approx(_area(ipm, "Shaft") * 130.0)
    assert vol["Stator iron"] == pytest.approx(_area(ipm, "Stator iron") * ipm.depth_mm)
    coils = sum(v for k, v in vol.items() if k.startswith("Coil"))
    assert coils == pytest.approx(sum(r.polygon.area for r in regions_2d(ipm) if r.material.startswith("Coil"))
                                  * ipm.depth_mm)
    lo, hi = m3.axial.domain
    assert m3.layout.volume == pytest.approx(sum(r.polygon.area for r in regions_2d(ipm)) * (hi - lo))


def test_overhang_slices_turn_the_stator_into_air(ipm):
    m3 = build_model3d(ipm, rotor_length=120.0, end_space=0.0)
    over = [r for r in m3.regions if r.z0 >= 50.0]  # beyond the stator, inside the rotor
    stator = [r for r in over if r.part == STATOR]
    assert all(not r.active for r in stator)
    # iron, wedges and slot air merged into one air region; the coil sides continue as (inactive) air conductors
    assert len([r for r in stator if r.material == "Air"]) == 1
    assert {r.material for r in stator} - {"Air"} == {r.material for r in m3.layout.regions2d
                                                     if r.material.startswith("Coil ")}
    assert "Magnet" in {r.material for r in over if r.part == ROTOR}
    assert len({r.name for r in m3.regions}) == len(m3.regions)


def test_defaults(ipm):
    m3 = build_model3d(ipm)
    assert m3.axial.stator_length == m3.axial.rotor_length == ipm.depth_mm
    assert m3.axial.end_space > 0
    assert "Rotor overhang: 0 mm" in m3.summary()
