"""Adaptive levels of the flux and loss maps (femm.adaptive): the even levels plus extra levels placed along the
probed characteristics."""

from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge import core
from torqueforge.femm import adaptive
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values

BASE = default_values(ANALYSIS_PARAMS) | {"run_static": False, "run_rotation": False}


def test_extra_levels_go_to_the_knee_of_a_saturating_characteristic():
    x = np.linspace(0.0, 1.0, 17)
    base = np.linspace(0.0, 1.0, 3)
    lv = adaptive.refine_levels(base, x, [np.tanh(12 * x)], 2)  # (saturated early, as a field winding)
    assert len(lv) == 5 and set(base) <= set(lv)
    assert np.sum((lv > 0) & (lv < 0.25)) >= 1  # one extra level in the steep start
    np.testing.assert_array_equal(adaptive.refine_levels(base, x, [np.tanh(12 * x)], 0), base)


def test_a_straight_characteristic_halves_the_widest_intervals():
    x = np.linspace(0.0, 1.0, 17)
    np.testing.assert_allclose(adaptive.refine_levels([0, 0.5, 1], x, [2 * x], 2), [0, 0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(adaptive.refine_levels([0, 1], None, [], 1), [0, 0.5, 1])  # (no probe)
    # a component that hardly changes does not decide the placement (one common scale)
    a = adaptive.refine_levels([0, 0.5, 1], x, [np.tanh(12 * x)], 2)
    b = adaptive.refine_levels([0, 0.5, 1], x, [np.tanh(12 * x), 1e-4 * np.sin(40 * x)], 2)
    np.testing.assert_allclose(a, b, atol=0.01)


def test_extra_levels_keep_a_gap_to_the_levels():
    x = np.linspace(0.0, 1.0, 17)
    lv = adaptive.refine_levels([0, 1], x, [np.where(x < 0.01, 0.0, 1.0)], 3)
    assert np.min(np.diff(lv)) >= adaptive.MIN_GAP - 1e-9


def test_probes_across_zero_include_zero():
    assert 0.0 in adaptive.probe_fractions(-1.0, 1.0)
    lv = adaptive.refine_levels([-1, 0, 1], adaptive.probe_fractions(-1.0, 1.0),
                                [np.tanh(3 * adaptive.probe_fractions(-1.0, 1.0))], 2)
    assert 0.0 in lv and len(lv) == 5


@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm"])
def test_the_plan_counts_the_extra_levels_and_the_probes(type_id):
    p = BASE | {"type_id": type_id, "run_effmap": True, "em_resolution": "fast"}
    even = analysis_plan(p)
    ad = analysis_plan(p | {"em_spacing": "adaptive"})
    field = type_id == "eesm"
    assert even["effmap_adaptive"] is None
    assert (ad["effmap_adaptive"]["add_i"], ad["effmap_adaptive"]["add_f"]) == (1, 1 if field else 0)
    n_i, n_f = len(even["em_current_fractions"]), len(even["em_field_fractions"]) if field else 1
    assert ad["em_points"] == ((n_i) * 9 + 1) * (n_f + (1 if field else 0))  # one current level more, 9 angles
    n_probe = adaptive.probe_count(ad, "effmap")
    assert n_probe == 33 + (34 if field else 0)
    assert ad["counts"]["effmap"] == ad["em_points"] * ad["em_positions"] + n_probe
    custom = analysis_plan(p | {"em_spacing": "adaptive", "em_resolution": "custom", "em_add_i": 3, "em_add_f": 1})
    assert custom["effmap_adaptive"]["add_i"] == 3 and custom["effmap_adaptive"]["add_f"] == (1 if field else 0)
    flux = analysis_plan(BASE | {"type_id": type_id, "run_fluxmap": True, "map_grid": "dq", "map_spacing": "adaptive"})
    assert flux["fluxmap_adaptive"]["grid"] == "dq"
    assert flux["counts"]["fluxmap"] == ((len(flux["id_fractions"]) + 1) * (len(flux["iq_fractions"]) + 1)
                                         * (len(flux["field_fractions"]) + 2 if field else 1)
                                         + adaptive.probe_count(flux, "fluxmap"))


def test_adaptive_and_even_maps_are_different_settings():
    p = BASE | {"run_effmap": True}
    sig = lambda plan: core.part_signature("effmap", plan, {}, p)
    assert sig(analysis_plan(p)) != sig(analysis_plan(p | {"em_spacing": "adaptive"}))
    f = BASE | {"run_fluxmap": True}
    sig_f = lambda plan: core.part_signature("fluxmap", plan, {}, f)
    assert sig_f(analysis_plan(f)) != sig_f(analysis_plan(f | {"map_spacing": "adaptive"}))


class _Study:
    """Probes of a fake machine with an early-saturating field winding (no FEMM)."""

    amplitude, field_value = 100.0, 10.0

    def __init__(self):
        self.said = []

    def say(self, msg):
        self.said.append(msg)

    @staticmethod
    def _psi(i_frac, gamma, f_frac):
        i_d, i_q = -i_frac * np.sin(np.radians(gamma)), i_frac * np.cos(np.radians(gamma))
        return np.tanh(12 * f_frac) + 0.3 * i_d, np.tanh(2 * i_q)

    def flux_map_polar_jobs(self, currents, gammas, field=None):
        c, g = np.asarray(currents), np.asarray(gammas)
        f = 1.0 if field is None else field
        pd = np.array([[self._psi(a, b, f)[0] for b in g] for a in c])
        pq = np.array([[self._psi(a, b, f)[1] for b in g] for a in c])
        return SimpleNamespace(currents=c * self.amplitude, psi_d=pd, psi_q=pq)

    def flux_map_field_jobs(self, fractions, grid, currents, gammas):
        maps = [self.flux_map_polar_jobs(currents, gammas, field=f) for f in fractions]
        return SimpleNamespace(maps=maps, i_f=np.asarray(fractions) * self.field_value)

    def flux_map_jobs(self, id_f, iq_f, field=None):
        d, q = np.asarray(id_f), np.asarray(iq_f)
        f = 1.0 if field is None else field
        pd = np.array([[np.tanh(12 * f) + 0.3 * a for _ in q] for a in d])
        pq = np.array([[np.tanh(2 * b) for b in q] for _ in d])
        return SimpleNamespace(i_d=d * self.amplitude, i_q=q * self.amplitude, psi_d=pd, psi_q=pq)

    def execute(self, parts, label):
        return parts


def test_resolve_adds_the_levels_from_the_probes():
    p = BASE | {"type_id": "eesm", "run_effmap": True, "em_resolution": "fast", "em_spacing": "adaptive",
                "run_fluxmap": True, "map_grid": "dq", "map_spacing": "adaptive"}
    plan = analysis_plan(p)
    st = _Study()
    out = adaptive.resolve(st, plan)
    cur, fld = out["em_current_fractions"], out["em_field_fractions"]
    assert len(cur) == len(plan["em_current_fractions"]) + 1 and len(fld) == len(plan["em_field_fractions"]) + 1
    assert set(plan["em_field_fractions"]) <= set(fld)  # the even levels stay
    assert np.any((fld > 0) & (fld < 1 / 6))  # the field saturates early: an extra level below the first one
    assert len(out["id_fractions"]) == len(plan["id_fractions"]) + 1 and 0.0 in out["id_fractions"]
    assert out["em_points"] == plan["em_points"]  # (counted in the plan already)
    assert any("adaptive levels" in m for m in st.said)
    even = analysis_plan(BASE | {"run_effmap": True})
    assert adaptive.resolve(st, even) is even  # (nothing adaptive: as is)
