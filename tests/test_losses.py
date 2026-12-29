import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.losses import LOSS_PRESETS, LossMaterial, iron_losses
from torqueforge.femm.model import ROTOR_IRON_GROUP, STATOR_IRON_GROUP

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from
from .test_femm_model import _femm_available


def test_material_reproduces_reference_loss():
    for mat in LOSS_PRESETS.values():
        assert mat.specific_loss(1.5, 50.0) == pytest.approx(mat.p_ref)
    m = LOSS_PRESETS["M270-35A"]
    # classical eddy-current coefficient: π² σ d² / (6 ρ)
    assert m.k_c == pytest.approx(math.pi**2 * (1 / 0.52e-6) * 0.35e-3**2 / (6 * 7600))
    # thinner sheets have lower eddy-current losses at high frequency
    assert LOSS_PRESETS["M270-35A"].specific_loss(1.0, 400) < LOSS_PRESETS["M270-50A"].specific_loss(1.0, 400)


def _fake_sweep(bx, by, speed_rpm=3000.0, pole_pairs=4):
    n = len(bx)
    groups = np.array([STATOR_IRON_GROUP, ROTOR_IRON_GROUP])
    model = SimpleNamespace(pole_pairs=pole_pairs, symmetry=SimpleNamespace(repeats=1), depth_mm=1000.0,
                            r_yoke_inner=50.0, slots=48)
    base = SimpleNamespace(element_groups=groups, element_areas=np.array([1.0, 1.0]),  # 1 mm² x 1 m
                           element_centroids=np.array([[60.0, 0.0], [10.0, 0.0]]))
    steps = [np.array([[bx[k], by[k]], [0.0, 0.0]]) for k in range(n)]
    return SimpleNamespace(span_el=360.0, model=model, base=base, b_vec_steps=steps, speed_rpm=speed_rpm)


def test_pulsating_and_rotating_field():
    mat = LOSS_PRESETS["M330-50A"]
    t = np.arange(72) * 2 * np.pi / 72
    f = 3000 / 60 * 4  # 200 Hz
    mass = 1e-6 * 1.0 * 1.0 * mat.density  # 1 mm² x 1 m, stacking factor 1
    puls = iron_losses(_fake_sweep(1.2 * np.cos(t), 0 * t), replace(mat, stacking=1.0))
    assert puls.regions["Stator yoke"] == pytest.approx(mat.specific_loss(1.2, f) * mass, rel=1e-6)
    assert puls.regions["Rotor"] == 0.0
    rot = iron_losses(_fake_sweep(1.2 * np.cos(t), 1.2 * np.sin(t)), replace(mat, stacking=1.0))
    assert rot.total == pytest.approx(mat.specific_loss(1.2 * math.sqrt(2), f) * mass, rel=1e-6)
    # a 5th harmonic adds its own loss at 5 f
    harm = iron_losses(_fake_sweep(1.2 * np.cos(t) + 0.1 * np.cos(5 * t), 0 * t), replace(mat, stacking=1.0))
    expected = (mat.specific_loss(1.2, f) + mat.specific_loss(0.1, 5 * f)) * mass
    assert harm.total == pytest.approx(expected, rel=1e-6)


def test_stacking_factor_flux_density_in_steel():
    """FEMM returns the stack average B; the steel (mass k·ρ·V) carries B/k. Rotation and loss-map paths agree."""
    from torqueforge.femm.losses import CoreLoss, loss_integrals, losses_from_integrals

    mat = replace(LOSS_PRESETS["M330-50A"], stacking=0.9)
    t = np.arange(72) * 2 * np.pi / 72
    f = 3000 / 60 * 4
    mass = 1e-6 * 1.0 * 1.0 * mat.density * 0.9
    res = iron_losses(_fake_sweep(1.2 * np.cos(t), 0 * t), mat)
    assert res.regions["Stator yoke"] == pytest.approx(mat.specific_loss(1.2 / 0.9, f) * mass, rel=1e-6)
    assert res.masses["Stator"] == pytest.approx(mass)
    b = np.zeros((72, 1, 2))
    b[:, 0, 0] = 1.2 * np.cos(t)
    s = loss_integrals(b, np.array([1e-6]), np.array([1]), mat.alpha)  # 1 mm² x 1 m in the yoke
    assert losses_from_integrals(s, CoreLoss.uniform(mat), f).sum() == pytest.approx(res.total, rel=1e-6)


def test_needs_full_period():
    sw = _fake_sweep(np.ones(4), np.zeros(4))
    sw.span_el = 60.0
    with pytest.raises(ValueError):
        iron_losses(sw, LossMaterial("x", 0.5, 2.0, 7650, 3.0))


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_spmsm_iron_losses_with_femm():
    from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model, default_values
    from torqueforge.femm.runner import sweep
    from torqueforge.winding import generate_winding

    m = build_model("spmsm", legacy_params("spmsm"), generate_winding(48, 8, 6),
                    default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"current_peak": 0.0}, default_values(FEMM_PARAMS))
    sw, f = sweep(m, span_el=360, steps_per_60=6, speed_rpm=3000)
    f.close()
    res = iron_losses(sw, LOSS_PRESETS["M330-50A"])
    stator = res.regions["Stator teeth"] + res.regions["Stator yoke"]
    # ~13 kg stator iron at 200 Hz; the narrow teeth of the default design run at ~2 T (~40 W/kg),
    # the yoke at ~1.2 T (~15 W/kg): about 400 W
    assert 200 < stator < 700
    assert res.regions["Rotor"] < 0.1 * stator  # rotor sees only slot harmonics
    # losses scale super-linearly with speed (eddy currents ~ f²)
    sw.speed_rpm = 6000
    assert 2.0 < iron_losses(sw, LOSS_PRESETS["M330-50A"]).total / res.total < 4.0


def test_coefficients_over_b_rotation_and_loss_map_agree():
    """A grade with coefficients over B: the per-element losses (rotation) and the loss-map integrals (LossShape
    instead of α) give the same losses, with stacking factors and a different rotor grade."""
    import pickle

    from torqueforge.femm.efficiency import _alpha_note
    from torqueforge.femm.losses import CoreLoss, LossShape, loss_integrals, losses_from_integrals
    from torqueforge.femm.materials import lamination

    st = lamination({"stator_steel": "m330-35a", "stator_stacking": 0.95}, "stator")[2]
    rot = lamination({"rotor_steel": "cofe50-240-0.35mm", "rotor_stacking": 0.9}, "rotor")[2]
    assert st.kb is not None and rot.kb is not None
    core = CoreLoss(st, rot)
    shape = core.alpha
    assert all(isinstance(a, LossShape) for a in shape) and float(shape[0]) == st.alpha
    assert pickle.loads(pickle.dumps(shape[1])).factors(1.8) == pytest.approx(shape[1].factors(1.8))
    assert "α = " in _alpha_note(shape)  # prints like α
    n = 72
    t = np.arange(n) * 2 * np.pi / n
    sw = _fake_sweep(1.7 * np.cos(t) + 0.2 * np.cos(5 * t), 0.3 * np.sin(t), speed_rpm=6000.0)
    sw.b_vec_steps = [np.array([[1.7 * np.cos(x) + 0.2 * np.cos(5 * x), 0.3 * np.sin(x)],
                                [1.6 * np.cos(x), 1.6 * np.sin(x)]]) for x in t]
    res = iron_losses(sw, core)
    b = np.stack(sw.b_vec_steps)
    vol = np.full(2, 1e-6)  # 1 mm² x 1 m
    s = loss_integrals(b, vol, np.array([1, 2]), shape)
    p = losses_from_integrals(s, core, res.frequency_hz)
    assert p.sum() == pytest.approx(res.total, rel=1e-9)
    assert p[2].sum() == pytest.approx(res.regions["Rotor"], rel=1e-9)
    # the coefficients over B are used: not the same loss as with the constant ones
    flat = CoreLoss(replace(st, kb=None), replace(rot, kb=None))
    assert iron_losses(sw, flat).regions["Rotor"] != pytest.approx(res.regions["Rotor"], rel=1e-4)
