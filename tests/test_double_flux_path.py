"""Yoked double-rotor stator: series / parallel flux of the two sides and the shift of the outer side."""

import pytest

from torqueforge.api import Model
from torqueforge.geometry.catalog import outer_rotor_turn, outer_side_shift


def _outer_coils(m: Model) -> list[tuple]:
    """(drawn slot, side, phase, sign) of the outer-side coil sides of the FEMM model."""
    fm = m.femm_model()
    return sorted((c.slot, c.side, c.phase, c.sign) for c in fm.coil_sides if c.material.endswith(" o"))


def _outer_magnets(m: Model) -> list[float]:
    fm = m.femm_model()
    r_out = m.get("stator_outer_radius")
    return sorted(round(lb.magdir % 360, 3) for lb in fm.sketch.labels
                  if lb.material == "Magnet" and (lb.x**2 + lb.y**2) ** 0.5 > r_out)


def test_shift_and_sign_only_for_the_yoked_stator():
    assert outer_side_shift({"stator_type": "yokeless", "outer_shift": 3, "flux_path": "parallel"}) == (0, 1)
    assert outer_side_shift({"outer_shift": 3, "flux_path": "parallel"}) == (3, -1)
    assert outer_rotor_turn({"outer_shift": 3, "N_slot": 48}) == (22.5, False)
    m = Model("double_spmsm")
    assert m.describe("double_rotor_flux_path")["active"] and m.describe("outer_side_shift_slots")["active"]
    m.set("stator_construction", "yokeless")
    assert not m.describe("double_rotor_flux_path")["active"]


def test_parallel_reverses_outer_winding_and_magnets():
    s, p = Model("double_spmsm"), Model("double_spmsm")
    p.set("double_rotor_flux_path", "parallel")
    cs, cp = _outer_coils(s), _outer_coils(p)
    assert [c[:3] for c in cs] == [c[:3] for c in cp] and all(a[3] == -b[3] for a, b in zip(cs, cp, strict=True))
    ms, mp = _outer_magnets(s), _outer_magnets(p)
    assert len(ms) == len(mp) > 0 and sorted(round((a + 180) % 360, 3) for a in ms) == mp
    # the inner side is untouched
    inner = lambda m: sorted((c.slot, c.side, c.phase, c.sign) for c in m.femm_model().coil_sides
                             if not c.material.endswith(" o"))
    assert inner(s) == inner(p)


def test_shift_by_a_pole_pitch_equals_parallel():
    """54 slots / 6 poles: 9 slots are one pole pitch – the same machine as parallel flux."""
    p, k = Model("double_spmsm"), Model("double_spmsm")
    p.set("double_rotor_flux_path", "parallel")
    k.set("outer_side_shift_slots", 9)
    assert _outer_coils(p) == _outer_coils(k)
    assert _outer_magnets(p) == pytest.approx(_outer_magnets(k), abs=1e-6)
    # two pole pitches: back to series
    s, k2 = Model("double_spmsm"), Model("double_spmsm")
    k2.set("outer_side_shift_slots", 18)
    assert _outer_coils(s) == _outer_coils(k2)


@pytest.mark.parametrize("type_id", ["double_spmsm", "double_eesm_non_salient", "double_eesm"])
def test_half_pole_shift_builds_a_clean_sector_model(type_id):
    m = Model(type_id)
    m.set("outer_side_shift_slots", 4)  # about half a pole pitch (9 slots)
    fm = m.femm_model()  # topology check inside
    assert fm.symmetry.kind == "antiperiodic"
    # preview: the outer winding follows the shift
    mach = m.machine()
    outer = [a for a, cs in zip(mach.coil_assignment(), mach.coil_sides, strict=True) if cs["stator_side"] == "outer"]
    inner = [a for a, cs in zip(mach.coil_assignment(), mach.coil_sides, strict=True) if cs["stator_side"] == "inner"]
    by_slot = {(a["slot"], a["side"]): a["label"] for a in inner}
    assert any(by_slot.get((a["slot"], a["side"])) != a["label"] for a in outer)
