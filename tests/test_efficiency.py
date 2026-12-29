import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.efficiency import LossMapResult, efficiency_map, efficiency_maps
from torqueforge.femm.losses import (
    CoreLoss,
    LossMaterial,
    harmonic_amplitudes,
    loss_integrals,
    losses_from_integrals,
)
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values, efficiency_strategies

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from
from .test_femm_model import _femm_available

MAT = LossMaterial("test", 0.35, 2.0, 7600, 2.5, alpha=2.0, k_e=1e-4, stacking=1.0)
CORE = CoreLoss.uniform(MAT)
CORE97 = CoreLoss.uniform(replace(MAT, stacking=0.97))


def test_loss_integrals_scale_with_frequency():
    n, m = 36, 5
    t = np.arange(n) * 2 * np.pi / n
    b = np.zeros((n, m, 2))
    b[:, :, 0] = 1.2 * np.cos(t)[:, None] + 0.1 * np.cos(5 * t)[:, None]
    np.testing.assert_allclose(harmonic_amplitudes(b)[[1, 5], 0], [1.2, 0.1], atol=1e-12)
    vol = np.full(m, 1e-6)
    region = np.array([0, 0, 1, 2, 2])
    s = loss_integrals(b, vol, region, alpha=2.0)
    assert s.shape == (3, 3)
    # hysteresis integral: Σ V·Σ k·B_k² = V·(1·1.2² + 5·0.1²) per element
    assert s[:, 0].sum() == pytest.approx(5e-6 * (1.44 + 5 * 0.01))
    p50 = losses_from_integrals(s, CORE, 50.0).sum(axis=0)
    p100 = losses_from_integrals(s, CORE, 100.0).sum(axis=0)
    np.testing.assert_allclose(p100 / p50, [2.0, 4.0, 2**1.5])
    # same result as the per-element loss formula of the material at the fundamental only
    b1 = np.zeros((n, 1, 2))
    b1[:, 0, 0] = 1.5 * np.cos(t)
    s1 = loss_integrals(b1, np.array([1.0 / MAT.density]), np.array([0]), 2.0)  # 1 kg
    assert losses_from_integrals(s1, CORE, 50.0)[0].sum() == pytest.approx(MAT.specific_loss(1.5, 50.0))


def test_stator_and_rotor_laminations_have_their_own_loss_data():
    n, m = 36, 3
    t = np.arange(n) * 2 * np.pi / n
    b = np.zeros((n, m, 2))
    b[:, :, 0] = 1.5 * np.cos(t)[:, None]
    region = np.array([0, 1, 2])  # teeth, yoke, rotor
    vol = np.full(m, 1.0 / MAT.density)  # 1 kg each
    rotor = replace(MAT, p_ref=5.0, alpha=1.8, stacking=0.95)
    core = CoreLoss(MAT, rotor)
    s = loss_integrals(b, vol, region, alpha=core.alpha)  # α per lamination
    p = losses_from_integrals(s, core, 50.0).sum(axis=1)
    assert p[0] == pytest.approx(MAT.specific_loss(1.5, 50.0)) and p[1] == pytest.approx(p[0])
    # rotor: own grade, α and stacking factor – mass 0.95 kg, the steel carries B/0.95
    assert p[2] == pytest.approx(0.95 * rotor.specific_loss(1.5 / 0.95, 50.0))


def _linear_lossmap(psi_pm=0.1, ld=2e-3, lq=5e-3, i_max=50.0, p=4, s_iron=(0.0, 0.0, 0.0), ni=6, ng=10):
    """Loss map of an ideal IPM; the iron-loss integrals are constant (independent of the current)."""
    cur, gam = np.linspace(0.0, i_max, ni), np.linspace(0.0, 90.0, ng)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psi_d, psi_q = psi_pm + ld * dd, lq * qq
    integ = np.zeros((1, ni, ng, 3, 3))
    integ[..., 0, :] = s_iron
    return LossMapResult(
        model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur, gammas=gam,
        i_f=np.array([math.nan]), field_unit="", torque=(1.5 * p * (psi_d * qq - psi_q * dd))[None],
        torque_ripple=np.zeros((1, ni, ng)), psi_d=psi_d[None], psi_q=psi_q[None], integrals=integ, alpha=2.0,
        positions=24, i_rated=i_max, flux_linkage_per_turn=False, solve_seconds=0.0)


def test_efficiency_map_copper_only_uses_mtpa():
    lm = _linear_lossmap()
    em = efficiency_map(lm, u_dc=400.0, r_phase=0.1, field_coefficient=0.0, core=CORE, n_max=6000,
                        n_speed=30, n_torque=30)
    # below base speed with copper losses only the cheapest point is the MTPA point
    s = 2  # 600 rpm
    for t in (5, 15, 25):
        tq = em.torque[t]
        cur = em.data["current"][t, s]
        dl = 3e-3  # MTPA current for the torque from the analytic MTPA relation (search on I)
        i_grid = np.linspace(0.1, 50, 5001)
        i_d = (0.1 - np.sqrt(0.1**2 + 8 * dl**2 * i_grid**2)) / (4 * dl)
        t_mtpa = 6 * (0.1 * np.sqrt(i_grid**2 - i_d**2) + (2e-3 - 5e-3) * i_d * np.sqrt(i_grid**2 - i_d**2))
        i_needed = np.interp(tq, t_mtpa, i_grid)
        assert cur == pytest.approx(i_needed, rel=0.03)
        w = em.speed_rpm[s] / 60 * 2 * math.pi
        t_c = em.data["p_mech"][t, s] * 1e3 / w
        assert em.data["eta"][t, s] == pytest.approx(100 * t_c * w / (t_c * w + 1.5 * 0.1 * cur**2), rel=1e-9)
        assert em.data["p_fe"][t, s] == 0
    assert np.nanmax(em.data["voltage"]) <= em.v_max * (1 + 1e-6)
    assert np.isnan(em.data["eta"][-1, -1])  # above the envelope at top speed


def test_efficiency_map_iron_losses_scale_with_speed():
    lm = _linear_lossmap(s_iron=(1e-3, 1e-6, 1e-5))
    em = efficiency_map(lm, u_dc=400.0, r_phase=0.0, field_coefficient=0.0, core=CORE, n_max=2000, n_speed=20,
                        n_torque=10)
    j1, j2 = 4, 9  # 500 and 1000 rpm
    ratio = em.speed_rpm[j2] / em.speed_rpm[j1]
    assert ratio == pytest.approx(2.0)
    t = 3
    assert em.data["p_hyst"][t, j2] / em.data["p_hyst"][t, j1] == pytest.approx(ratio)
    assert em.data["p_eddy"][t, j2] / em.data["p_eddy"][t, j1] == pytest.approx(ratio**2)
    assert em.data["p_excess"][t, j2] / em.data["p_excess"][t, j1] == pytest.approx(ratio**1.5)
    assert set(em.quantities()) >= {"eta", "p_fe", "power_factor", "voltage", "i_d"}
    assert "i_f" not in em.quantities()


def test_analysis_plan_efficiency_map():
    base = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_effmap": True}
    plan = analysis_plan(base)
    # the preset keeps its angle step of 15° over γ = −30 … 90°: 9 angles
    # the current levels (default preset Medium): even thirds plus the light-load levels at ½ and ¼ of the first
    # step (⅙, 1/12·Î_max)
    np.testing.assert_allclose(plan["em_current_fractions"], [0, 1 / 12, 1 / 6, 1 / 3, 2 / 3, 1])
    assert plan["effmap"] and plan["em_points"] == 5 * 9 + 1 and plan["em_positions"] == 24
    assert plan["solutions"] == 46 * 24 and plan["em_field_fractions"] is None
    assert plan["em_gammas"][0] == -30.0 and plan["em_gammas"][-1] == 90.0  # default: down to γ = −30° (i_d > 0)
    assert analysis_plan(base | {"em_gamma_min": -45.0})["em_gammas"][0] == -45.0  # γ < 0: field strengthening
    eesm = analysis_plan(base | {"type_id": "eesm", "em_resolution": "accurate"})
    np.testing.assert_allclose(eesm["em_field_fractions"], [0, 1 / 16, *np.arange(1, 9) / 8])  # + light-load level
    np.testing.assert_allclose(eesm["em_current_fractions"], [0, 1 / 12, *np.arange(1, 7) / 6])
    assert eesm["solutions"] == (7 * 9 + 1) * 10 * 36  # 15° steps
    custom = analysis_plan(base | {"em_resolution": "custom", "em_ni": 5})  # custom levels: evenly spaced, no extra
    np.testing.assert_allclose(custom["em_current_fractions"], np.linspace(0, 1, 5))
    assert efficiency_strategies(base) == ("mtpa", "me")
    assert efficiency_strategies(base | {"em_weighted": True, "em_me": False}) == ("mtpa", "weighted")


def test_presets_resolve_the_slot_harmonics():
    """The positions per period of the presets are raised to 4 (standard) / 8 (accurate) per slot pitch (54 slots /
    6 poles: 72 / 144 – 24 / 36 aliased the slot harmonic at order 18, magnet losses −88 / −46 %); the default of
    the rotation to 4 per slot pitch. Custom values and other machines keep theirs."""
    base = default_values(ANALYSIS_PARAMS) | {"run_static": False, "run_effmap": True}
    q54 = {"slots": 54, "pole_pairs": 3}
    assert analysis_plan(base)["em_positions"] == 24 and analysis_plan(base)["resolution_notes"] == []
    std = analysis_plan(base | q54)  # the default preset: Medium
    assert std["em_positions"] == 72 and std["solutions"] == 46 * 72 + 6 * 12
    assert any("72 rotor positions" in n for n in std["resolution_notes"])
    assert analysis_plan(base | q54 | {"em_resolution": "accurate"})["em_positions"] == 144
    assert analysis_plan(base | q54 | {"em_resolution": "custom", "em_positions": 30})["em_positions"] == 30
    assert analysis_plan(base | {"slots": 12, "pole_pairs": 5})["em_positions"] == 24  # 4·2.4 < 24
    assert analysis_plan(base | {"slots": 12, "pole_pairs": 5, "em_resolution": "accurate"})["em_positions"] == 36
    rot = base | {"run_effmap": False, "run_rotation": True}
    assert analysis_plan(rot | q54)["steps_per_60"] == 12  # 72 = 4·18 per period: met
    big = analysis_plan(rot | {"slots": 96, "pole_pairs": 4})  # Q/p = 24: 96 per period
    assert big["steps_per_60"] == 16 and big["counts"]["rotation"] == 96 and big["resolution_notes"]
    assert analysis_plan(rot | {"slots": 96, "pole_pairs": 4, "steps_per_60": 10})["steps_per_60"] == 10  # own value


def test_efficiency_map_warns_below_four_positions_per_slot_pitch():
    from torqueforge.femm.efficiency import positions_note

    lm = _linear_lossmap(ni=4, ng=7)
    lm.model = SimpleNamespace(pole_pairs=3, slots=54)
    assert positions_note(lm).startswith("Warning: ") and "72 positions" in positions_note(lm)
    assert not positions_note(replace(lm, positions=72)).startswith("Warning: ")
    assert positions_note(replace(lm, positions=144)).startswith("144 rotor positions")
    em = efficiency_map(lm, u_dc=400.0, r_phase=0.1, field_coefficient=0.0, core=CORE, n_max=3000, n_speed=10,
                        n_torque=10)
    assert em.notes[1].startswith("Warning: 24 rotor positions")


def test_efficiency_map_notes_an_envelope_above_the_solved_points():
    """A coarse grid whose splines overshoot between the points – the envelope above every solved point."""
    from torqueforge.femm.efficiency import overshoot_note

    lm = _linear_lossmap(ni=3, ng=3)
    best = float(lm.torque.max())
    assert overshoot_note(lm, best * 1.005) == ""
    assert "above the best solved point" in overshoot_note(lm, best * 1.05)


def _linear_eesm_lossmap(m_f=0.03, ld=4e-3, lq=3e-3, i_max=50.0, p=4, levels=(0.0, 5.0, 10.0), ni=6, ng=10):
    """Ideal EESM with reverse saliency: ψ_d = M_f·i_f + L_d·i_d, ψ_q = L_q·i_q (γ = -45 … 90°). Iron loss
    integrals grow with |ψ|² (stator) and with i_f² (rotor)."""
    cur, gam = np.linspace(0.0, i_max, ni), np.linspace(-45.0, 90.0, ng)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psd = np.stack([m_f * f + ld * dd for f in levels])
    psq = np.stack([lq * qq for _ in levels])
    integ = np.zeros((len(levels), ni, ng, 3, 3))
    integ[..., 0, 0] = 2e-3 * (psd**2 + psq**2) / 0.3**2  # stator teeth, hysteresis
    integ[..., 0, 1] = 2e-6 * (psd**2 + psq**2) / 0.3**2  # stator teeth, eddy currents
    integ[..., 2, 0] = np.stack([np.full((ni, ng), 2e-4 * (f / 10) ** 2) for f in levels])  # rotor
    return LossMapResult(
        model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur, gammas=gam,
        i_f=np.array(levels), field_unit="A", torque=1.5 * p * (psd * qq - psq * dd), torque_ripple=0 * psd,
        psi_d=psd, psi_q=psq, integrals=integ, alpha=2.0, positions=24, i_rated=i_max,
        flux_linkage_per_turn=False, solve_seconds=0.0)


def test_operating_strategies_eesm():
    lm = _linear_eesm_lossmap()
    maps = efficiency_maps(lm, u_dc=400.0, r_phase=0.1, field_coefficient=3.0, core=CORE, n_max=6000,
                           strategies=("mtpa", "weighted", "me"), k_rotor=5.0, n_speed=12, n_torque=12, n_field=6)
    assert set(maps) == {"mtpa", "weighted", "me"}
    mt, wt, me = maps["mtpa"], maps["weighted"], maps["me"]
    np.testing.assert_allclose(mt.envelope, me.envelope)  # same limits, same envelope
    both = np.isfinite(mt.data["eta"]) & np.isfinite(me.data["eta"]) & (mt.torque[:, None] > 0)
    assert both.sum() > 50
    copper = lambda m: m.data["p_cu"] + m.data["p_field"]
    tol = 1e-6 + 0.02 * np.nanmax(copper(mt))  # discrete i_f levels and γ samples
    assert np.all(copper(mt)[both] <= copper(me)[both] + tol)  # MTPA: least copper losses
    assert np.all(me.data["p_loss"][both] <= mt.data["p_loss"][both] + 0.02 * np.nanmax(me.data["p_loss"]))
    assert np.nanmean(me.data["eta"][both] - mt.data["eta"][both]) > 0  # ME at least as efficient on average
    ok = both & np.isfinite(wt.data["eta"])
    assert np.nanmean(wt.data["p_rotor"][ok]) < np.nanmean(me.data["p_rotor"][ok])  # k_R > 1: rotor relieved
    # efficiency always with all losses, also for MTPA
    w = mt.speed_rpm[None, :] / 60 * 2 * math.pi
    p_mech = mt.torque[:, None] * w
    np.testing.assert_allclose(mt.data["eta"][both], (100 * p_mech / (p_mech + mt.data["p_loss"]))[both], rtol=1e-9)
    np.testing.assert_allclose(mt.data["p_loss"], mt.data["p_cu"] + mt.data["p_field"] + mt.data["p_fe"])
    assert np.nanmin(mt.data["gamma"]) < 0  # reverse saliency at low field: field strengthening used
    assert mt.torque[0] == 0 and "MTPA" in mt.label


def test_refined_operating_points_are_feasible_better_and_smooth():
    """The continuous refinement (femm/refine.py) keeps every point within the limits, is never worse than the
    discrete choice, and gives a smoother field current in field weakening."""
    lm = _linear_eesm_lossmap()
    args = {"u_dc": 400.0, "r_phase": 0.1, "field_coefficient": 3.0, "core": CORE, "n_max": 8000,
            "strategies": ("mtpa", "me"), "n_speed": 24, "n_torque": 24, "n_field": 11}
    raw = efficiency_maps(lm, **args, refine_points=False)
    ref = efficiency_maps(lm, **args)
    for s in ("mtpa", "me"):
        a, b = raw[s].data, ref[s].data
        both = np.isfinite(a["eta"]) & np.isfinite(b["eta"])
        assert both.sum() > 200
        assert np.all(b["voltage"][both] <= ref[s].v_max * (1 + 1e-6))
        assert np.all(b["current"][both] <= lm.i_rated * (1 + 1e-6))
        objective = (lambda d: d["p_loss"]) if s == "me" else (lambda d: d["p_cu"] + d["p_field"])
        assert np.all(objective(b)[both] <= objective(a)[both] * (1 + 1e-3) + 1e-6)
        rough = lambda z: np.nanmean(np.abs(z[2:] - 2 * z[1:-1] + z[:-2]))
        assert rough(b["i_f"]) <= rough(a["i_f"])


def test_phase_resistance_estimate():
    from torqueforge.femm import EXCITATION_PARAMS, WINDING_PARAMS
    from torqueforge.femm.copper import copper_resistivity, phase_resistance
    from torqueforge.femm.model import coil_excitation
    from torqueforge.geometry.catalog import MACHINE_TYPES
    from torqueforge.winding import generate_winding

    p = legacy_params("spmsm")
    geom = p | {"r_out": MACHINE_TYPES["spmsm"].outer_radius(p)}
    w = generate_winding(48, 8, 6)
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"mode": "turns_current", "turns_per_coil": 10, "parallel_paths": 2}
    r = phase_resistance(geom, w, exc, 100.0, fill=0.5, temp_c=20.0, end_factor=1.5)
    e = coil_excitation(geom, w, exc)
    n_coils = len([c for c in w.coils if c[2] == 0])  # single layer: N_c = N_slot = 10
    a_wire = 0.5 * 2 * e["coil_side_area_mm2"] / 10 * 1e-6  # k_Cu · slot area / N_slot
    expected = copper_resistivity(20.0) * 10 * n_coils * r["turn_length_mm"] * 1e-3 / a_wire / 4
    assert r["R_s"] == pytest.approx(expected)
    assert r["turn_length_mm"] > 2 * 100.0
    r_hot = phase_resistance(geom, w, exc, 100.0, fill=0.5, temp_c=120.0, end_factor=1.5)["R_s"]
    assert r_hot / r["R_s"] == pytest.approx(1 + 0.00393 * 100)


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_loss_map_no_load_equals_rotation_losses():
    from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model
    from torqueforge.femm.losses import iron_losses
    from torqueforge.femm.runner import run_study
    from torqueforge.winding import generate_winding

    p = legacy_params("spmsm")
    w = generate_winding(48, 8, 6)
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"mode": "turns_current"}
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {
        "run_static": False, "run_effmap": True, "em_resolution": "custom", "em_ni": 2, "em_ng": 2,
        "em_positions": 12})
    assert plan["solutions"] == 3 * 12
    res, f = run_study(build_model("spmsm", p, w, exc, default_values(FEMM_PARAMS)), plan)
    f.close()
    lm = res.lossmap
    assert lm.torque.shape == (1, 2, 2)
    assert lm.torque[0, 1, 0] > 10 * abs(lm.torque[0, 0, 0])  # Î at γ = 0 vs no load
    assert abs(lm.torque[0, 1, 1]) < 0.1 * lm.torque[0, 1, 0]  # γ = 90°: pure i_d, (almost) no torque
    p_nl = lm.iron_losses(3000.0, CORE97)[0, 0, 0]

    # the same rotation without current through the classic loss evaluation
    m0 = build_model("spmsm", p, w, exc | {"current_peak": 0.0}, default_values(FEMM_PARAMS))
    plan0 = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_rotation": True, "rotation_span": "full",
                                                             "steps_per_60": 2, "speed_rpm": 3000.0})
    r0, f0 = run_study(m0, plan0)
    f0.close()
    ref = iron_losses(r0.rotation, CORE97)
    np.testing.assert_allclose(p_nl.sum(axis=0), list(ref.components.values()), rtol=1e-6)  # (solver tolerance)
    np.testing.assert_allclose(p_nl.sum(axis=1), list(ref.regions.values()), rtol=1e-6, atol=1e-9)  # (rotor: almost no loss)
    # the no-load point keeps its field and |B| over the period: those of the rotation
    nl = lm.fields.snapshots[0]
    assert nl.label.startswith("No load") and lm.fields.positions == 12
    mean, peak = r0.rotation.b_period_stats()
    np.testing.assert_allclose(nl.b_mean, mean, rtol=1e-5)
    np.testing.assert_allclose(nl.b_max, peak, rtol=1e-6)
    np.testing.assert_allclose(nl.b_vec, r0.rotation.b_vec_steps[0], atol=1e-5)
    assert [s.label.split(":")[0] for s in lm.fields.snapshots] == [
        "No load", "Max. torque up to Î_max", "Strongest field weakening"]
    em = efficiency_map(lm, 400.0, 0.1, 0.0, CORE97, 4000, n_speed=10, n_torque=10)
    assert 80 < em.peak("eta")[0] < 100


def test_alpha_note_accepts_stator_and_rotor_exponents():
    from torqueforge.femm.efficiency import _alpha_note

    assert "α = 2" in _alpha_note(2.0)
    assert "α = 2" in _alpha_note((2.0, 2.0))
    assert "1.8 (stator) / 2 (rotor)" in _alpha_note((1.8, 2.0))


def test_map_ordinate_power():
    from torqueforge.femm.plots import _map_y

    assert _map_y(3000.0, 10.0, "torque") == pytest.approx(10.0)
    assert _map_y(3000.0, 10.0, "power") == pytest.approx(10.0 * 3000.0 * math.pi / 30.0 / 1e3)


def test_light_load_field_weakening_stays_on_the_voltage_limit():
    """Minimum current in field weakening lies on the voltage limit, also at light load near γ = 90°, where
    the iso-torque line runs along i_d (the polar candidates alone jump in large current steps there)."""
    lm = _linear_lossmap(psi_pm=0.1, ld=2e-3, lq=5e-3, i_max=50.0, ni=6, ng=10)
    em = efficiency_map(lm, u_dc=200.0, r_phase=0.0, field_coefficient=0.0, core=CORE, n_max=10000,
                        n_speed=40, n_torque=40)
    v = em.data["voltage"]
    w = em.speed_rpm / 60 * 2 * math.pi * 4
    fw = (w * 0.1 > em.v_max * 1.05)[None, :] & np.isfinite(v)  # the magnets alone exceed the limit
    assert fw.sum() > 100
    assert np.nanmin(v[fw]) > 0.97 * em.v_max
    i_d = em.data["i_d"]
    col = int(np.argmin(np.abs(em.speed_rpm - 8000)))
    light = np.isfinite(i_d[:, col])
    # at constant speed the field-weakening current grows steadily with the torque (no jumps back and forth)
    assert np.all(np.diff(i_d[light, col]) <= 1e-6)


def test_constant_flux_strategy_keeps_id_zero():
    """CF: every operating point at i_d = 0 (torque 1.5·p·ψ_pm·i_q), its own envelope without field weakening."""
    lm = _linear_lossmap()
    maps = efficiency_maps(lm, u_dc=400.0, r_phase=0.1, field_coefficient=0.0, core=CORE, n_max=8000,
                           strategies=("mtpa", "cf"), n_speed=40, n_torque=30)
    cf, mtpa = maps["cf"], maps["mtpa"]
    ok = np.isfinite(cf.data["i_d"])
    assert ok.sum() > 100 and np.nanmax(np.abs(cf.data["i_d"])) < 1e-6
    tq = np.broadcast_to(cf.torque[:, None], ok.shape)[ok]
    np.testing.assert_allclose(cf.data["i_q"][ok], tq / (1.5 * 4 * 0.1), rtol=1e-3, atol=1e-3)  # T = 1.5·p·ψ·i_q
    assert np.all(cf.envelope <= mtpa.envelope + 1e-9) and cf.envelope.max() == pytest.approx(30.0, rel=1e-3)
    # no field weakening: no torque once the no-load voltage ω·ψ_pm reaches the limit (≈ 5513 rpm)
    assert np.all(cf.envelope[cf.speed_rpm > 5600] == 0) and mtpa.envelope[-1] > 0
    assert efficiency_strategies({"em_cf": True}) == ("mtpa", "me", "cf")


def test_fast_preset_keeps_its_positions_and_says_the_rotor_losses_are_underestimated():
    """The Fast (estimate) preset keeps 24 positions whatever the slots (a first estimate of the dominant losses); its
    help and the plan's notes say that the magnet and rotor-iron losses are underestimated when 24 < 4·Q/p."""
    base = default_values(ANALYSIS_PARAMS) | {"run_static": False, "run_effmap": True, "em_resolution": "fast"}
    plan = analysis_plan(base | {"slots": 54, "pole_pairs": 3})
    assert plan["em_positions"] == 24 and plan["counts"]["effmap"] == 37 * 24
    assert any("Fast (estimate)" in n and "rotor-iron losses come out far too small" in n
               for n in plan["resolution_notes"])
    assert analysis_plan(base | {"slots": 12, "pole_pairs": 5})["resolution_notes"] == []  # 24 ≥ 4·2.4: no note
    param = next(p for p in ANALYSIS_PARAMS if p.key == "em_resolution")
    assert param.default == "standard"
    assert dict(param.choices)["fast"] == "Fast (estimate) – 37 points × 24 positions"
    assert "Rotor losses underestimated" in param.help


def test_ultra_fast_preset_is_flux_only_at_one_position_with_mtpa_only():
    """Ultra fast: the grid of Fast at one rotor position, no loss integrals; MTPA is the only strategy (whatever is
    ticked), the strategies that need the losses are hidden, no slot-harmonic note."""
    base = default_values(ANALYSIS_PARAMS) | {"run_static": False, "run_rotation": False, "run_effmap": True,
                                              "em_resolution": "ultra"}
    plan = analysis_plan(base | {"slots": 54, "pole_pairs": 3})
    fast = analysis_plan(base | {"slots": 54, "pole_pairs": 3, "em_resolution": "fast"})
    assert plan["em_flux_only"] and not fast["em_flux_only"]
    assert plan["em_positions"] == 1 and plan["counts"]["effmap"] == 37 and plan["resolution_notes"] == []
    np.testing.assert_allclose(plan["em_current_fractions"], fast["em_current_fractions"])
    np.testing.assert_allclose(plan["em_gammas"], fast["em_gammas"])
    eesm = analysis_plan(base | {"type_id": "eesm"})
    assert eesm["counts"]["effmap"] == 37 * 5  # field levels 0, ⅙, ⅓, ⅔, 1 as Fast
    assert efficiency_strategies(base | {"em_me": True, "em_cf": True, "em_weighted": True}) == ("mtpa",)
    vis = {p.key: p for p in ANALYSIS_PARAMS}
    for key in ("em_me", "em_cf"):
        assert not vis[key].visible(base) and vis[key].visible(base | {"em_resolution": "fast"})
    assert not vis["em_weighted"].visible(base | {"type_id": "eesm"})
    assert vis["em_mtpa"].visible(base)
    # 4 positions over 1/6 period (the d-q values repeat there): the period mean of Fast; without the symmetry over 360°
    four = analysis_plan(base | {"em_flux_positions": 4})
    assert four["em_positions"] == 4 and four["counts"]["effmap"] == 37 * 4 and four["em_flux_span"] == 60.0
    assert analysis_plan(base | {"em_flux_positions": 4, "sixth_period": False})["em_flux_span"] == 360.0
    assert vis["em_flux_positions"].visible(base) and not vis["em_flux_positions"].visible(
        base | {"em_resolution": "fast"})


def test_flux_only_loss_map_gives_the_mtpa_map_with_copper_losses_only():
    lm = replace(_linear_lossmap(s_iron=(1e-3, 1e-6, 1e-5)), flux_only=True, positions=1)
    lm.integrals = np.zeros_like(lm.integrals)
    kw = {"u_dc": 400.0, "r_phase": 0.1, "field_coefficient": 0.0, "core": CORE, "n_max": 6000, "n_speed": 20,
          "n_torque": 20}
    maps = efficiency_maps(lm, strategies=("mtpa", "me", "cf"), **kw)
    assert list(maps) == ["mtpa"]
    em = maps["mtpa"]
    ref = efficiency_map(replace(lm, flux_only=False), **kw)  # the same flux maps, the full machinery: identical
    ok = np.isfinite(ref.data["eta"])
    np.testing.assert_allclose(em.data["eta"][ok], ref.data["eta"][ok], rtol=1e-12)
    assert np.nanmax(np.abs(em.data["p_fe"])) == 0
    assert em.notes[1].startswith("Ultra fast (flux only)")
    assert not any("positions per electrical period" in n for n in em.notes)
