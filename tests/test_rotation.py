import math

import numpy as np
import pytest

from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model, default_values
from torqueforge.femm.analysis import back_emf, harmonic_amplitude, park, reconstruct_full_period
from torqueforge.femm.model import with_phase_angle
from torqueforge.winding import generate_winding

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from
from .test_femm_model import _femm_available


def _balanced(theta_deg: np.ndarray) -> np.ndarray:
    """Three-phase signal with odd non-triplen harmonics; B lags A by 120°."""
    t = np.radians(theta_deg)
    sig = lambda x: np.cos(x) + 0.2 * np.cos(5 * x) - 0.1 * np.cos(7 * x)
    return np.column_stack([sig(t), sig(t - 2 * math.pi / 3), sig(t + 2 * math.pi / 3)])


def test_reconstruct_full_period_from_one_sixth():
    n = 10
    full = _balanced(np.arange(6 * n) * 360 / (6 * n))
    assert np.allclose(reconstruct_full_period(full[:n]), full)


def test_park_of_balanced_sinusoid_is_constant():
    th = np.linspace(0, 360, 37)
    t = np.radians(th)
    abc = np.column_stack([np.cos(t + 0.3), np.cos(t + 0.3 - 2 * math.pi / 3), np.cos(t + 0.3 + 2 * math.pi / 3)])
    d, q = park(abc, th)
    assert np.allclose(d, math.cos(0.3)) and np.allclose(q, math.sin(0.3))


def test_back_emf_amplitude_is_omega_times_flux():
    n = 72
    psi = 0.3 * _balanced(np.arange(n) * 360 / n)
    e = back_emf(psi, pole_pairs=4, speed_rpm=3000)
    omega = 3000 / 60 * 2 * math.pi * 4
    assert harmonic_amplitude(e[:, 0]) == pytest.approx(0.3 * omega, rel=2e-3)


def test_back_emf_harmonics_are_exact():
    """e_n = n·ω·ψ_n for every resolved harmonic – a central difference would scale them by sin(nΔ)/(nΔ)
    (order 11 at 36 positions: −51 %)."""
    from torqueforge.femm.analysis import emf_harmonics

    n = 36
    th = np.arange(n) * 2 * math.pi / n
    amps = {1: 0.3, 5: 0.01, 11: 0.002, 13: -0.003, 17: 0.001}
    psi = sum(a * np.cos(k * th + 0.3 * k) for k, a in amps.items())
    psi = np.column_stack([psi, psi, psi]) + np.cos(n / 2 * th)[:, None] * 0.004  # plus a Nyquist term
    e = back_emf(psi, pole_pairs=4, speed_rpm=3000)
    omega = 3000 / 60 * 2 * math.pi * 4
    h = emf_harmonics(e[:, 0], 17)
    for k, a in amps.items():
        assert h[k] == pytest.approx(k * omega * abs(a), rel=1e-9)
    assert e.shape == psi.shape and np.allclose(e[:, 0], e[:, 2])


def test_current_angle_in_rotor_frame():
    # 48 slots / 8 poles: phase A axis on the first pole -> gamma = 0 is phi = -90°
    w = generate_winding(48, 8, 6)
    exc = with_phase_angle({"angle_ref": "dq", "current_angle": 0.0}, w, 4, 0.0)
    assert exc["phase_angle"] == pytest.approx(-90.0)
    # rotating the rotor by 3° mech. (= 12° el.) moves the current with it
    assert with_phase_angle({"angle_ref": "dq", "current_angle": 0.0}, w, 4, 3.0)["phase_angle"] == pytest.approx(-78.0)
    assert with_phase_angle({"angle_ref": "phase_a", "phase_angle": 17.0}, w, 4, 3.0)["phase_angle"] == 17.0


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_sweep_sixth_matches_full_period_and_dq_torque():
    from torqueforge.femm.runner import sweep

    m = build_model("spmsm", legacy_params("spmsm"), generate_winding(48, 8, 6),
                    default_values(WINDING_PARAMS + EXCITATION_PARAMS), default_values(FEMM_PARAMS))
    sixth, f = sweep(m, span_el=60, steps_per_60=2)
    f.close()
    full, f = sweep(m, span_el=360, steps_per_60=2)
    f.close()
    assert np.abs(sixth.flux_linkage_full_period()[1] - full.flux_linkage_full_period()[1]).max() < 1e-3
    assert np.allclose(sixth.torque, full.torque[:2], atol=1e-3)
    dq = full.dq()
    assert np.allclose(dq["i_d"], 0, atol=1e-6) and np.allclose(dq["i_q"], 50.0)

    # Mean torque vs dq torque needs the ripple (30° el. period) resolved: 8 positions per 60°
    fine, f = sweep(m, span_el=60, steps_per_60=8)
    f.close()
    dq = fine.dq()
    t_dq = 1.5 * 4 * (dq["psi_d"] * dq["i_q"] - dq["psi_q"] * dq["i_d"])
    assert fine.torque.mean() == pytest.approx(t_dq.mean(), rel=0.02)


def test_half_wave_symmetry_needs_whole_slots_per_pole_and_alternating_poles():
    from torqueforge.femm.model import half_wave
    from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan

    assert half_wave(generate_winding(48, 8, 6), antiperiodic=True)
    assert half_wave(generate_winding(72, 8, 7), antiperiodic=True)  # short pitched, double layer
    assert not half_wave(generate_winding(48, 8, 6), antiperiodic=False)  # consequent pole
    assert not half_wave(generate_winding(12, 10, 1), antiperiodic=True)  # fractional slot
    assert not half_wave(generate_winding(12, 8, 1), antiperiodic=True)
    vals = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_rotation": True, "rotation_span": "full", "steps_per_60": 6,
                                             "run_effmap": True, "em_resolution": "fast"}
    full, half = analysis_plan(vals), analysis_plan(vals | {"half_wave": True})
    assert (full["counts"]["rotation"], half["counts"]["rotation"]) == (36, 18)
    assert (full["counts"]["effmap"], half["counts"]["effmap"]) == (888, 444)  # γ = −30 … 90° in 15° steps
    custom = vals | {"em_resolution": "custom", "em_positions": 25, "half_wave": True}  # odd: no halving
    assert analysis_plan(custom)["counts"]["effmap"] == analysis_plan(custom | {"half_wave": False})["counts"]["effmap"]


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_half_period_sweeps_match_the_full_period():
    """Half-wave symmetric machine: the first half of the period plus the symmetry gives the full period;
    H and J of the further positions (from B and the coil currents) agree with FEMM's element values."""
    from torqueforge.femm.losses import LOSS_PRESETS, iron_losses
    from torqueforge.femm.model import ROTOR_IRON_GROUP, STATOR_IRON_GROUP
    from torqueforge.femm.runner import FemmStudy, _Job

    p = legacy_params("ipmsm_v")
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"mode": "turns_current"}
    m = build_model("ipmsm_v", p, generate_winding(p["N_slot"], 2 * p["Zp"]), exc,
                    default_values(FEMM_PARAMS) | {"mesh": "coarse"})
    assert m.half_wave
    st = FemmStudy(m, instances=4)
    try:
        full, half, lm_full, lm_half = st.execute([
            st.rotation_jobs(360.0, 2, half=False), st.rotation_jobs(360.0, 2, half=True),
            st.loss_map_jobs([0.0, 1.0], [0.0, 45.0], 8, half=False),
            st.loss_map_jobs([0.0, 1.0], [0.0, 45.0], 8, half=True)])
        k = 7
        # (at the current of the operating point, as the rotation – not at the drive limit Î_max, scale 1)
        ref = st.execute([([_Job(full.rotor_angle_mech[k], st.phi0 + full.angle_el[k], st.op_scale, st.op_field,
                                 extract="full")],
                           lambda r, s: r[0])])[0]
    finally:
        st.close()
    assert len(half.torque) == len(full.torque) == 12
    np.testing.assert_allclose(half.torque, full.torque, atol=1e-6 * np.abs(full.torque).max())
    np.testing.assert_allclose(half.flux_linkage, full.flux_linkage, atol=1e-6 * np.abs(full.flux_linkage).max())
    np.testing.assert_allclose(np.stack(half.b_vec_steps), np.stack(full.b_vec_steps), atol=1e-4)  # (single small elements within the solver tolerance)
    core = LOSS_PRESETS["M270-35A"]
    assert iron_losses(half, core).total == pytest.approx(iron_losses(full, core).total, rel=1e-6)
    np.testing.assert_allclose(lm_half.integrals, lm_full.integrals, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(lm_half.torque, lm_full.torque, rtol=1e-6, atol=1e-9)

    np.testing.assert_array_equal(full.j_steps[k], ref.j_elements)
    iron = np.isin(full.base.element_groups, (STATOR_IRON_GROUP, ROTOR_IRON_GROUP))
    h, h_ref = np.hypot(*full.h_vec_steps[k].T), np.hypot(*ref.h_vectors.T)
    assert np.all(np.abs(h - h_ref)[iron] <= 0.02 * h_ref[iron] + 1.0)  # B–H interpolation (FEMM: spline)
    np.testing.assert_allclose(h[~iron], h_ref[~iron], rtol=1e-4, atol=1.0)  # linear: exact


def test_sixth_period_symmetry_of_the_winding():
    from torqueforge.femm.model import sixth_period
    from torqueforge.femm.settings import analysis_plan

    for q, poles, y in ((48, 8, 6), (12, 10, 1), (9, 8, 1), (9, 10, 1), (72, 8, 7), (15, 14, 1)):
        assert sixth_period(generate_winding(q, poles, y), antiperiodic=True), (q, poles)
    assert sixth_period(generate_winding(48, 8, 6), antiperiodic=False)  # 60° el. = whole slot shift
    assert not sixth_period(generate_winding(9, 8, 1), antiperiodic=False)  # no slot shift is 60° el.
    vals = {"run_rotation": True, "rotation_span": "sixth", "type_id": "ipmsm_v"}
    assert analysis_plan(vals | {"sixth_period": True})["span_el"] == 60.0
    assert analysis_plan(vals | {"sixth_period": False})["span_el"] == 360.0


def test_field_voltage_differentiates_every_harmonic_exactly():
    """u_ind = dψ_f/dt of the field winding: exact for the resolved harmonics (no central-difference damping)."""
    import types

    from torqueforge.femm.runner import SweepResult

    th = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    psi = 0.1 + 0.01 * np.cos(18 * th) + 0.002 * np.sin(6 * th)
    model = types.SimpleNamespace(field_excitation={"unit": "A", "value": 5.0}, pole_pairs=3)
    sw = types.SimpleNamespace(field_flux_linkage=psi, model=model, speed_rpm=1000.0, span_el=360.0,
                               angle_el=np.degrees(th))
    _, u_r, u = SweepResult.field_voltage(sw, 2.0)
    w = 1000 / 60 * 2 * math.pi * 3
    exact = (-0.01 * 18 * np.sin(18 * th) + 0.002 * 6 * np.cos(6 * th)) * w
    assert u_r == pytest.approx(10.0)
    assert np.allclose(u, exact, atol=1e-9 * np.abs(exact).max())
