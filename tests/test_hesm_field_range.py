"""The field current range of the maps is I_f,min … I_f,max (Drive Limits). Default
I_f,min = 0. A HESM may set −I_f,max ≤ I_f,min < I_f,max – a negative field current weakens aiding magnets
(4-quadrant field converter) –, every other field-wound machine 0 ≤ I_f,min < I_f,max (a minimum excitation). The field
levels keep their step over the range; the fast torque–speed method sweeps field levels over it, the demagnetisation
check runs at its more demagnetising end. One fixed d-axis frame (the magnet axis). The EESM with I_f,min = 0 is
unchanged. No FEMM run."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge import core
from torqueforge.api import PART_NAMES as API_NAMES
from torqueforge.api import Model
from torqueforge.femm import settings as femm_settings
from torqueforge.femm.efficiency import LossMapResult, efficiency_maps
from torqueforge.femm.fluxmap import CurrentAngleSweep, FieldFluxMaps, PolarFluxMap, torque_speed
from torqueforge.femm.losses import CoreLoss, LossMaterial
from torqueforge.femm.runner import StudyResult
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values, field_fractions
from torqueforge.gui import window_common

CORE = CoreLoss.uniform(LossMaterial("test", 0.35, 2.0, 7600, 2.5, alpha=2.0, k_e=1e-4, stacking=1.0))
BASE = default_values(ANALYSIS_PARAMS) | {"run_rotation": False, "run_static": False}
RANGE = lambda lo: {"field_current_min": 10.0 * lo, "field_current_max": 10.0}  # I_f,max = 10 A


# ---------------------------------------------------------------------------------------------- the input
def test_minimum_field_current_input_and_its_limits():
    p = next(q for q in femm_settings.FIELD_EXCITATION_PARAMS if q.key == "field_current_min")
    assert p.default == 0.0 and "field_current_min" in femm_settings.LIMIT_KEYS
    assert "4-quadrant" in p.help and "minimum excitation" in p.help
    for t in ("hesm_v", "hesm_ns_surface", "eesm", "eesm_non_salient", "double_eesm"):
        assert p.visible({"type_id": t})
    for t in ("spmsm", "ipmsm_v", "synrm"):
        assert not p.visible({"type_id": t})
    assert not any(q.key == "field_converter" for q in femm_settings.FIELD_EXCITATION_PARAMS)
    for t in ("hesm_surface", "eesm"):
        m = Model(t)
        assert m.get("min_field_current") == 0.0 and m.plan()["field_range"] == (0.0, 1.0) and m.check() == []
    h, e = Model("hesm_v"), Model("eesm")
    h.set_field(min_field_current=-10.0)
    assert h.check() == [] and h.plan()["field_range"] == (-1.0, 1.0)
    for m, v in ((h, -10.5), (h, 10.0), (e, -12.5), (e, 12.0)):
        m.set_field(min_field_current=v)
        msg = m.check()[-1]
        assert msg.startswith(f"Minimum field current I_f,min = {v:g} A") and "−I_f,max ≤ I_f,min" in msg
        with pytest.raises(ValueError, match="I_f,min"):
            m.run("flux_map")
    # an EESM may also go negative (4-quadrant field converter, e.g. inverse-flux simulation models over both signs)
    e.set_field(min_field_current=-0.25 * e.get("max_field_current"))
    assert e.check() == [] and e.plan()["field_range"] == (-0.25, 1.0)
    e.set_field(min_field_current=3.0)
    assert e.check() == [] and e.plan()["field_range"] == (0.3, 1.0)


# ---------------------------------------------------------------------------------------------- field levels
def test_field_levels_keep_the_step_over_the_range():
    np.testing.assert_array_equal(field_fractions(5, 0.0), np.linspace(0.0, 1.0, 5))  # the old levels, bit for bit
    np.testing.assert_allclose(field_fractions(5, -1.0), np.linspace(-1.0, 1.0, 9))
    np.testing.assert_allclose(field_fractions(3, -1.0), [-1.0, -0.5, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(field_fractions(5, -0.5), [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(field_fractions(5, -0.3), [-0.3, -0.15, 0.0, 0.25, 0.5, 0.75, 1.0])  # 0, both ends
    np.testing.assert_allclose(field_fractions(5, 0.3), np.linspace(0.3, 1.0, 4))  # fewer levels, the same step
    np.testing.assert_allclose(field_fractions(3, 0.3), [0.3, 0.65, 1.0])
    assert field_fractions(1, -1.0) is None
    for n, want in ((4, 5), (5, 5), (3, 3), (2, 3)):  # custom counts span the range (0 inside: the same step)
        f = field_fractions(n, -1.0, preset=False)
        np.testing.assert_allclose(f, np.linspace(-1.0, 1.0, want))
    np.testing.assert_allclose(field_fractions(4, 0.3, preset=False), np.linspace(0.3, 1.0, 4))


@pytest.mark.parametrize("res", ["fast", "accurate"])
def test_flux_map_field_levels(res):
    """5 levels over 0 … I_f,max (EESM, and HESM by default); I_f,min = −I_f,max: 9; a positive one: fewer."""
    p = BASE | {"run_fluxmap": True, "map_resolution": res}
    eesm = analysis_plan(p | {"type_id": "eesm"})
    for t in ("eesm", "hesm_v"):
        plan = analysis_plan(p | RANGE(0.0) | {"type_id": t})
        np.testing.assert_array_equal(plan["field_fractions"], np.linspace(0.0, 1.0, 5))
        assert plan["counts"]["fluxmap"] == eesm["counts"]["fluxmap"]
        pos = analysis_plan(p | RANGE(0.3) | {"type_id": t})
        assert len(pos["field_fractions"]) == 4 and pos["field_fractions"][0] == pytest.approx(0.3)
    bi = analysis_plan(p | RANGE(-1.0) | {"type_id": "hesm_v"})
    np.testing.assert_allclose(bi["field_fractions"], np.linspace(-1.0, 1.0, 9))
    assert bi["counts"]["fluxmap"] == eesm["counts"]["fluxmap"] // 5 * 9
    eesm_neg = analysis_plan(p | RANGE(-1.0) | {"type_id": "eesm"})  # (an EESM too: −I_f,max … I_f,max)
    np.testing.assert_allclose(eesm_neg["field_fractions"], np.linspace(-1.0, 1.0, 9))


@pytest.mark.parametrize("res, counts", [("fast", (5, 9, 8, 4)), ("standard", (7, 13, 11, 4)),
                                         ("accurate", (10, 19, 15, 7))])
def test_loss_map_field_levels(res, counts):
    """Levels for I_f,min = 0, −I_f,max, −½·I_f,max, 0.3·I_f,max (Fast / Medium / Accurate: the step ⅓ / 0.25 /
    0.125), plus the light-load levels (Fast, Accurate: ½ of the step; Medium: ½ and ¼) on each side of i_f = 0 where 0
    is a level."""
    p = BASE | {"run_effmap": True, "em_resolution": res, "slots": 48, "pole_pairs": 4, "type_id": "hesm_ns_bar"}
    eesm = analysis_plan(p | {"type_id": "eesm"})
    for lo, n in zip((0.0, -1.0, -0.5, 0.3), counts, strict=True):
        plan = analysis_plan(p | RANGE(lo))
        assert len(plan["em_field_fractions"]) == n and plan["em_field_fractions"][0] == pytest.approx(lo)
        assert plan["counts"]["effmap"] * counts[0] == eesm["counts"]["effmap"] * n
    np.testing.assert_array_equal(analysis_plan(p | RANGE(0.0))["em_field_fractions"], eesm["em_field_fractions"])


def test_fast_torque_speed_field_levels():
    """HESM: sweeps at ½·I_f,max steps over the range; EESM: I_f,max only unless I_f,min > 0."""
    p = BASE | {"run_torque_speed": True, "torque_speed_method": "fast", "ts_gamma_steps": 10}
    eesm = analysis_plan(p | {"type_id": "eesm"})
    assert eesm["ts_field_fractions"] is None and eesm["counts"]["angle_sweep"] == 11
    for t, lo, want in (("hesm_v", 0.0, [0.0, 0.5, 1.0]), ("hesm_v", -1.0, [-1.0, -0.5, 0.0, 0.5, 1.0]),
                        ("hesm_v", -0.5, [-0.5, 0.0, 0.5, 1.0]), ("eesm", 0.3, [0.3, 0.65, 1.0])):
        plan = analysis_plan(p | RANGE(lo) | {"type_id": t})
        np.testing.assert_allclose(plan["ts_field_fractions"], want)
        assert plan["counts"]["angle_sweep"] == len(want) * 11


def test_demag_case_list_screens_both_ends_of_the_range():
    p = BASE | {"run_demag": True, "demag_positions": 6}
    pm = analysis_plan(p | {"type_id": "spmsm"})
    assert "field_ends" not in pm["demag_settings"]
    no_sc = analysis_plan(p | {"type_id": "spmsm", "demag_sc": False})
    for lo in (0.0, -1.0, -0.5, 0.3):
        plan = analysis_plan(p | RANGE(lo) | {"type_id": "hesm_bar"})
        assert plan["demag_settings"]["field_ends"] == (lo, 1.0)
        assert not plan["demag_settings"]["short_circuit"]  # (no short circuit with a field winding)
        assert plan["counts"]["demag"] == no_sc["counts"]["demag"] + 2 * 6  # no load + overcurrent at the other end
    no_oc = analysis_plan(p | {"type_id": "hesm_bar", "demag_oc": False})
    assert no_oc["counts"]["demag"] == 2 * 6 + 1 + 6  # no load at both ends, the overcurrent case at the chosen one


PARTS5 = ("fluxmap", "effmap", "angle_sweep", "demag", "demag_map")


def _old_signatures(m, monkeypatch):
    """The fingerprints without the field current range (no HESM-specific plan, I_f,min unknown)."""
    monkeypatch.setattr(femm_settings, "HESM_FIELD_TYPES", ())
    monkeypatch.setattr(femm_settings, "field_range", lambda values: (0.0, 1.0))
    try:
        return core.part_signatures(m._inp, PARTS5)
    finally:
        monkeypatch.undo()


def test_fingerprints_by_range_eesm_unchanged(monkeypatch):
    """EESM with I_f,min = 0: identical to those without the range. HESM with I_f,min = 0: the maps identical, the angle
    sweep and the demagnetisation analyses new (field levels, both ends). Another I_f,min: all of them new.
    I_f,min is not an input of the FEMM model (changing it keeps the rotation)."""
    sig = lambda m: core.part_signatures(m._inp, PARTS5)
    e = Model("eesm")
    assert _old_signatures(e, monkeypatch) == sig(e)
    e.set_field(min_field_current=3.0)
    e_pos = sig(e)
    assert all(e_pos[p] != _old_signatures(e, monkeypatch)[p] for p in ("fluxmap", "effmap", "angle_sweep"))
    h = Model("hesm_v")
    old, zero = _old_signatures(h, monkeypatch), sig(h)
    assert zero["fluxmap"] == old["fluxmap"] and zero["effmap"] == old["effmap"]
    assert all(zero[p] != old[p] for p in ("angle_sweep", "demag", "demag_map"))
    model_sig = core.signature_of(h._inp)
    for v in (-10.0, -5.0, 3.0):
        h.set_field(min_field_current=v)
        assert all(sig(h)[p] != zero[p] for p in PARTS5), v
        assert core.signature_of(h._inp) == model_sig


def test_fingerprints_of_the_bidirectional_converter_are_kept():
    """A project of an earlier version with the bidirectional field converter is −I_f,max … I_f,max:
    the same fingerprints."""
    h = Model("hesm_v").set_field(min_field_current=-10.0)
    plan = core.plan_of(h._inp)
    key = core.part_signature("fluxmap", plan, core.material_values(h._inp), h._inp["analyses"])
    assert core._BIDIRECTIONAL in key


def test_changing_the_minimum_makes_the_maps_stale_not_the_rotation():
    m = Model("hesm_v")
    parts = ("rotation", "fluxmap", "effmap", "angle_sweep")
    sigs = core.part_signatures(m._inp, parts)
    done = core.stamp_currents(dict(sigs), core.current_signatures(core.excitation_values(m._inp)))
    m._study = StudyResult(model=None, fem_file="", rotation="R", fluxmap="F", lossmap="L", angle_sweep="A")
    m._done, m._sig = done, core.signature_of(m._inp)
    assert m.stale == []
    m.set_field(min_field_current=-10.0)
    assert sorted(m.stale) == sorted(API_NAMES[p] for p in ("fluxmap", "effmap", "angle_sweep"))
    assert m._valid()[0].rotation == "R"
    m.set_field(min_field_current=0.0)
    assert m.stale == []


# ---------------------------------------------------------------------------------------------- synthetic machine
def _hesm_polar(psi_f, ld=4e-3, lq=4e-3, i_max=50.0, p=4, ni=5, ng=10):
    cur, gam = np.linspace(0.0, i_max, ni), np.linspace(-30.0, 90.0, ng)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psi_d, psi_q = psi_f + ld * dd, lq * qq
    return PolarFluxMap(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur,
                        gammas=gam, psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * qq - psi_q * dd),
                        psi_abc=np.zeros((ni, ng, 3)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i_max)


def _hesm_maps(levels, psi_pm=0.25, m_f=0.012, **kw):
    """Ideal HESM in the frame of the magnet axis: ψ_d = ψ_PM + M_f·i_f + L_d·i_d (M_f < 0: opposing magnets)."""
    maps = []
    for i_f in levels:
        fm = _hesm_polar(psi_pm + m_f * i_f, **kw)
        fm.field_current, fm.field_unit = i_f, "A"
        maps.append(fm)
    return FieldFluxMaps(maps=maps, i_f=np.array(levels, dtype=float), field_unit="A")


def test_torque_speed_with_negative_field_current_reaches_n_max():
    """With i_f = 0 … I_f,max the curve ends where even i_f = 0 leaves |ψ| too large (characteristic current ψ_PM/L_d
    = 62.5 A > Î); with −I_f,max … I_f,max a negative field current weakens the magnets and the curve goes on."""
    full = _hesm_maps((-10.0, -5.0, 0.0, 5.0, 10.0))
    half = _hesm_maps((0.0, 5.0, 10.0))
    assert full.top is full.maps[-1] and half.top is half.maps[-1]  # strongest excitation: aiding the magnets
    a = torque_speed(full, u_dc=400.0, n_max=20000)
    b = torque_speed(half, u_dc=400.0, n_max=20000)
    assert b.max_speed < 20000 and a.max_speed == 20000
    assert a.field_current[0] == pytest.approx(10.0)  # full field below base speed
    assert a.field_current[-1] < 0  # field weakening by the rotor
    ok = ~np.isnan(b.torque)
    assert np.all(a.torque[ok] >= b.torque[ok] * (1 - 3e-3))
    assert any("a negative field current also weakens the magnet flux" in n for n in a.notes)


def test_strongest_level_is_the_largest_no_load_flux():
    """The reference map is the level of the largest no-load ψ_d (a synthetic rotor whose field current weakens the
    magnets: at −I_f,max), and the torque–speed estimate runs there below base speed."""
    fm = _hesm_maps((-10.0, 0.0, 10.0), m_f=-0.012)
    assert fm.top is fm.maps[0] and fm.top.field_current == -10.0
    ts = torque_speed(fm, u_dc=400.0, n_max=8000)
    assert ts.field_current[0] == pytest.approx(-10.0)


def _sweep(psi_f, ld=4e-3, lq=4e-3, i_max=50.0, p=4, n=19):
    g = np.linspace(0.0, 90.0, n)
    i_d, i_q = -i_max * np.sin(np.radians(g)), i_max * np.cos(np.radians(g))
    psi_d, psi_q = psi_f + ld * i_d, lq * i_q
    return CurrentAngleSweep(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", gammas=g,
                             psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * i_q - psi_q * i_d),
                             psi_abc=np.zeros((n, 3)), psi_d0=psi_f, psi_q0=0.0, torque0=0.0,
                             flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i_max)


def test_fast_method_optimises_the_field_current_over_its_levels():
    """HESM fast method: current angle sweeps at five field levels; the estimate optimises i_f over them (splines along
    i_f) – for the linear machine the same curve as the flux maps; the EESM fast method keeps I_f,max."""
    levels = (-10.0, -5.0, 0.0, 5.0, 10.0)
    sweeps = [_sweep(0.25 + 0.012 * f) for f in levels]
    for s, f in zip(sweeps, levels, strict=True):
        s.field_current, s.field_unit = f, "A"
    main = _sweep(0.25 + 0.012 * 10.0)
    main.field_current, main.field_unit = 10.0, "A"
    main.field_levels = FieldFluxMaps(maps=sweeps, i_f=np.array(levels), field_unit="A")
    fast = torque_speed(main, u_dc=400.0, n_max=20000)
    maps = torque_speed(_hesm_maps(levels), u_dc=400.0, n_max=20000)
    assert fast.max_speed == 20000 and fast.field_current[-1] < 0
    assert "× 5 field levels" in fast.method and fast.method.startswith("fast")
    ok = ~np.isnan(maps.torque) & (maps.speed_rpm > 0)
    np.testing.assert_allclose(fast.torque[ok], maps.torque[ok], rtol=5e-3)
    assert any("5 swept field levels" in n for n in fast.notes)
    assert not any("kept at its maximum" in n for n in fast.notes)
    single = _sweep(0.25 + 0.012 * 10.0)  # without levels (EESM): the field current stays
    single.field_current, single.field_unit = 10.0, "A"
    one = torque_speed(single, u_dc=400.0, n_max=20000)
    assert any("kept at its maximum" in n for n in one.notes) and one.max_speed < 20000


def _hesm_lossmap(levels=(-10.0, -5.0, 0.0, 5.0, 10.0), psi_pm=0.25, m_f=0.012, ld=4e-3, lq=4e-3, i_max=50.0, p=4,
                  ni=6, ng=10):
    cur, gam = np.linspace(0.0, i_max, ni), np.linspace(-30.0, 90.0, ng)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psd = np.stack([psi_pm + m_f * f + ld * dd for f in levels])
    psq = np.stack([lq * qq for _ in levels])
    integ = np.zeros((len(levels), ni, ng, 3, 3))
    integ[..., 0, 0] = 2e-3 * (psd**2 + psq**2) / 0.3**2  # stator hysteresis ∝ |ψ|²
    return LossMapResult(
        model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur, gammas=gam,
        i_f=np.array(levels), field_unit="A", torque=1.5 * p * (psd * qq - psq * dd), torque_ripple=0 * psd,
        psi_d=psd, psi_q=psq, integrals=integ, alpha=2.0, positions=24, i_rated=i_max, flux_linkage_per_turn=False,
        solve_seconds=0.0)


def test_strategies_use_negative_field_current_in_field_weakening():
    """MTPA / maximum efficiency over the whole field current range: in field weakening a negative field current (its
    copper loss c·i_f² is symmetric) extends the envelope beyond that of 0 … I_f,max."""
    kw = {"u_dc": 400.0, "r_phase": 0.1, "field_coefficient": 3.0, "core": CORE, "n_max": 12000,
          "strategies": ("mtpa", "me"), "n_speed": 12, "n_torque": 10, "n_field": 21}
    full = efficiency_maps(_hesm_lossmap(), **kw)
    half = efficiency_maps(_hesm_lossmap(levels=(0.0, 5.0, 10.0)), **kw | {"n_field": 11})
    for s in ("mtpa", "me"):
        em, ref = full[s], half[s]
        i_f = em.data["i_f"]
        assert np.nanmin(i_f) < -1.0  # negative field current used
        neg = np.isfinite(i_f) & (i_f < -1e-6)
        np.testing.assert_allclose(em.data["p_field"][neg], 3.0 * i_f[neg] ** 2, rtol=1e-9)  # symmetric R_f·i_f²
        assert np.all(em.data["p_field"][np.isfinite(i_f)] >= 0)
        assert em.envelope[-1] > ref.envelope[-1] * 1.05  # more torque at n_max
        hi = em.speed_rpm > 8000
        assert np.nanmin(i_f[:, hi]) < 0


def test_loss_map_default_field_levels_keep_the_step(monkeypatch):
    """The interpolated field levels of the efficiency map: 81 over 0 … I_f,max, 161 over −I_f,max … I_f,max."""
    class Chosen(Exception):
        pass

    def spy(self, *a, **kw):  # stop right after the field levels are chosen
        raise Chosen(kw.get("n_field"))

    monkeypatch.setattr(LossMapResult, "fine_grids", spy)
    for lm, n in ((_hesm_lossmap(), 161), (_hesm_lossmap(levels=(0.0, 5.0, 10.0)), 81)):
        with pytest.raises(Chosen) as e:
            efficiency_maps(lm, 400.0, 0.1, 3.0, CORE, n_max=1000, strategies=("mtpa",))
        assert e.value.args[0] == n


# ---------------------------------------------------------------------------------------------- polarity, d-axis
def test_magnets_always_aid_the_field_winding_no_polarity_input():
    """The polarity option is gone – the magnets aid the field winding, the d-axis is the field winding's axis
    for every field current (no d-axis check, no shift); the old input names give a clear error."""
    from torqueforge.femm.model import gamma_of_phase_angle
    from torqueforge.femm.runner import dq_angle
    from torqueforge.geometry.catalog import HESM_TYPES, MACHINE_TYPES

    for t in HESM_TYPES:
        assert all(p.key != "pm_polarity" for p in MACHINE_TYPES[t].rotor_params)
    for name in ("hybrid_magnet_polarity", "pm_polarity"):
        with pytest.raises(KeyError, match="is not an input"):
            Model("hesm_surface").set(name, "aiding")
    for i_f in (-10.0, 0.0, 10.0):
        m = Model("hesm_surface").set_field(min_field_current=-10.0, field_current=i_f)
        m.set_excitation(current_angle=30.0)
        fm = m.femm_model()
        assert not hasattr(fm, "d_axis_shift_el") and not hasattr(fm, "d_axis_info")
        gamma = gamma_of_phase_angle(fm.excitation["phase_angle"], m.winding, fm.pole_pairs, fm.rotor_angle_deg)
        assert gamma == pytest.approx(30.0)
        assert float(dq_angle(fm, fm.rotor_angle_deg)) == pytest.approx(
            fm.pole_pairs * fm.rotor_angle_deg + 90.0 - fm.a_axis_el)


def test_reference_field_level_of_a_study():
    """Single-level parts: I_f,max; the strongest excitation (kept fields, the sweep the results show): the highest
    level."""
    from torqueforge.femm.runner import FemmStudy

    s = FemmStudy.__new__(FemmStudy)
    assert s.ref_field == 1.0 and s.top_field([0.0, 0.5, 1.0]) == 1.0 and s.top_field([-1.0, 0.0, 1.0]) == 1.0


# ---------------------------------------------------------------------------------------------- demagnetisation
def test_field_at_share():
    from torqueforge.femm.demag import field_at_share

    h = np.array([[-5.0, -1.0, 2.0, 3.0], [-4.0, -2.0, 1.0, 4.0]])  # (positions, elements)
    area = np.array([1.0, 1.0, 1.0, 1.0])
    assert field_at_share(h, area, 0.0) == -5.0  # the worst element
    assert field_at_share(h, area, 0.3) == -2.0  # 25 % below −5, 50 % below −2
    assert field_at_share(h, area, 0.9) == 3.0


def _fake_study(h_by_end: dict):
    """A study whose demagnetisation solutions give H_∥ = h at every magnet element, per field end."""
    from torqueforge.femm.demag import DemagCase

    calls = []

    def demag_jobs(name, i_d, i_q, rot, full_first=False, keeper=None, field=None):
        calls.append((name, field))
        return (DemagCase(name, i_d, i_q, np.full((len(rot), 4), h_by_end[field] + (0.0 if name == "noload" else -1e5))),
                "full" if full_first else None)

    return SimpleNamespace(hybrid=True, field_value=10.0, field_unit="A", amplitude=50.0, calls=calls,
                           demag_jobs=demag_jobs, execute=lambda parts, *_: list(parts), say=lambda *_: None,
                           magnet_field_data=lambda: {"areas": np.ones(4)})


@pytest.mark.parametrize("ends, h, worst, why", [
    ((-1.0, 1.0), (-6e5, -2e5), -1.0, "opposes the magnets"),  # −I_f,max weakens the magnets (series)
    ((-1.0, 1.0), (-1e5, -5e5), 1.0, "parallel flux path"),  # a parallel path: +I_f,max is worse
    ((-0.5, 1.0), (-4e5, -2e5), -0.5, "opposes the magnets"),
    ((0.0, 1.0), (-5e5, -1e5), 0.0, "relieves them"),  # I_f,min = 0: no field current is worse
    ((0.3, 1.0), (-5e5, -1e5), 0.3, "relieves them"),
])
def test_demag_runs_at_the_more_demagnetising_end_of_the_range(ends, h, worst, why):
    """Both ends of the allowed range solved (no load and the overcurrent); the end with the lower H_∥ at the tolerated
    share is the field current of every case – the note says which and why."""
    from torqueforge.femm.runner import _demag_field_level

    s = _fake_study(dict(zip(ends, h, strict=True)))
    p = {"field_ends": ends, "overcurrent": True, "k_oc": 2.0, "tol": 0.01}
    solved, note = _demag_field_level(s, p, np.array([0.0, 1.0]))
    assert s.demag_field == worst
    assert sorted(s.calls) == sorted([(n, f) for f in ends for n in ("noload", "overcurrent")])
    assert set(solved) == {"noload", "overcurrent"} and solved["noload"][1] == "full"
    assert f"i_f = {worst * 10:.4g} A" in note and why in note
    assert f"field current range i_f = {ends[0] * 10:.4g} A … 10 A" in note
    assert set(s.demag_screen) == {e * 10.0 for e in ends} == set(s.demag_noload_psi)
    # not a hybrid excitation: nothing screened
    assert _demag_field_level(SimpleNamespace(hybrid=False, field_value=None), p, np.array([0.0])) is None
    assert _demag_field_level(s, {"overcurrent": True}, np.array([0.0])) is None


def test_demag_screens_by_no_load_without_the_overcurrent_case():
    from torqueforge.femm.runner import _demag_field_level

    s = _fake_study({0.0: -3e5, 1.0: -1e5})
    solved, _ = _demag_field_level(s, {"field_ends": (0.0, 1.0), "overcurrent": False, "k_oc": 2.0},
                                   np.array([0.0]))
    assert s.demag_field == 0.0 and set(solved) == {"noload"}
    assert sorted(s.calls) == [("noload", 0.0), ("noload", 1.0)]


# ---------------------------------------------------------------------------------------------- GUI labels
@pytest.fixture
def qapp(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QSettings

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "qsettings"))
    return qt.QApplication.instance() or qt.QApplication([])


def test_field_level_labels_name_the_range():
    params = {p.key: p for p in ANALYSIS_PARAMS}
    for key in ("map_nf", "em_nf"):
        assert params[key].label == "Field current levels i_f = I_f,min … I_f,max"
        assert "I<sub>f,min</sub>" in params[key].help
    assert "I<sub>f,min</sub>" in params["em_resolution"].help and "I<sub>f,min</sub>" in params["map_resolution"].help


# ---------------------------------------------------------------------------------------------- stored results of another range
def _solved_hesm():
    """A HESM model with stored results over the default range 0 … I_f,max."""
    m = Model("hesm_v").set_field(min_field_current=0.0)
    sigs = core.part_signatures(m._inp, ("rotation", "fluxmap", "effmap", "angle_sweep", "demag"))
    done = core.stamp_currents(dict(sigs), core.current_signatures(core.excitation_values(m._inp)))
    m._study = StudyResult(model=None, fem_file="", rotation="R", fluxmap=_hesm_maps((0.0, 5.0, 10.0)),
                           lossmap=_hesm_lossmap(levels=(0.0, 5.0, 10.0)), angle_sweep=_sweep(0.37),
                           demag=SimpleNamespace(field_range=(0.0, 10.0)))
    m._done, m._sig = done, core.signature_of(m._inp)
    return m, done


def test_hesm_results_with_a_negative_minimum_names_the_other_range(tmp_path):
    """I_f,min = −I_f,max: the stored maps of 0 … I_f,max are stale and the notice names both ranges; the project
    loads."""
    from torqueforge import project

    m, done = _solved_hesm()
    assert m.stale == []
    # stale for another reason (e.g. another resolution): no field-range notice for the maps
    assert core.field_range_notice(m.type_id, m._study, ["fluxmap", "effmap"], core.field_range_of(m._inp)) == ""
    m.set_field(min_field_current=-10.0)
    parts = ("fluxmap", "effmap", "angle_sweep", "demag")
    assert sorted(m.stale) == sorted(API_NAMES[p] for p in parts)
    notice = core.field_range_notice(m.type_id, m._study, list(parts), core.field_range_of(m._inp))
    assert "were solved for the field current range i_f = 0 … 10 A" in notice and "-10 … 10 A" in notice
    assert core.field_range_notice("eesm", m._study, list(parts), None) == ""
    m._study.demag = None  # (placeholders that cannot be saved)
    for obj in (*m._study.fluxmap.maps, m._study.angle_sweep, m._study.lossmap):
        obj.model = None
    inp = m.inputs | {"done": {k: v for k, v in done.items() if not k.endswith("demag")}}
    path = str(tmp_path / "old_hesm.tqf")
    project.save(path, inp, m._study)
    loaded = Model.load(path)
    stale = ("fluxmap", "effmap", "angle_sweep")
    assert loaded.get("min_field_current") == -10.0
    assert sorted(loaded.stale) == sorted(API_NAMES[p] for p in stale)
    assert loaded._valid()[0].rotation == "R"  # the rotation stays current
    assert "0 … 10 A" in core.field_range_notice(loaded.type_id, loaded._study, list(stale),
                                                 core.field_range_of(loaded._inp))


def test_eesm_with_a_positive_minimum_names_the_range(monkeypatch):
    e = Model("eesm")
    sigs = core.part_signatures(e._inp, ("fluxmap", "angle_sweep"))
    done = core.stamp_currents(dict(sigs), core.current_signatures(core.excitation_values(e._inp)))
    e._study = StudyResult(model=None, fem_file="", fluxmap=_hesm_maps((0.0, 5.0, 10.0), psi_pm=0.0),
                           angle_sweep=_sweep(0.3))
    e._done, e._sig = done, core.signature_of(e._inp)
    assert e.stale == []
    e.set_field(min_field_current=3.0)
    assert sorted(e.stale) == sorted(API_NAMES[p] for p in ("fluxmap", "angle_sweep"))
    notice = core.field_range_notice(e.type_id, e._study, ["fluxmap", "angle_sweep"], core.field_range_of(e._inp))
    assert "3 … 10 A" in notice and "solved at I_f,max only" in notice


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    from PySide6 import QtCore

    import torqueforge.gui.app as app_mod

    ini = str(tmp_path / "tf.ini")  # never the user's registry
    monkeypatch.setattr(window_common, "_settings", lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    w = app_mod.MainWindow()
    monkeypatch.setattr(w, "_confirm_discard_results", lambda: True)
    yield w
    w.confirm_unsaved = False
    w.close()


def _set_type(w, type_id):
    from PySide6.QtWidgets import QApplication

    w.type_combo.set_type(type_id)
    QApplication.processEvents()
    if w.type_id != type_id:
        w.on_type_changed()


def test_gui_minimum_field_current(win):
    """Drive limits: I_f,min for every field-wound machine (default 0); the range in the info line, the presets'
    field levels, a named error outside the limits, a warning for an operating point below I_f,min."""
    w = win
    combos = lambda key: next(f._widgets[key] for f in w.analysis_form.forms if key in f._widgets)
    hidden = lambda: not w.limits_form._layout.isRowVisible(w.limits_form._rows["field_current_min"])
    _set_type(w, "hesm_v")
    w.limits_form.update_visibility(w.excitation_values() | {"type_id": "hesm_v"})
    assert not hidden() and w.limits_form.values()["field_current_min"] == 0.0
    w.limits_form.set_values({"field_current_max": 10.0})
    w.field_form.set_values({"field_current_drive": "current", "field_current": -5.0})
    w.on_excitation_changed("field_current")
    assert "I<sub>f,min</sub>" not in w.limits_info.text()  # the default range: no extra line
    assert "below the minimum field current I_f,min = 0 A" in w.op_warn.text()
    w.on_analysis_changed()
    assert "5 field levels" in combos("map_resolution").itemText(0).lower()
    assert "5 field levels" in combos("em_resolution").itemText(1).lower()
    w.limits_form.set_values({"field_current_min": -10.0})
    w.field_form.set_values({"field_current": -12.0})
    w.on_excitation_changed("field_current")
    w.on_analysis_changed("field_current_min")
    assert "−10 … 10 A" in w.limits_info.text() or "-10 … 10 A" in w.limits_info.text()
    assert "4-quadrant" in w.limits_info.text()
    assert "I_f = 12 A is above the field current limit" in w.op_warn.text()
    assert "9 field levels" in combos("map_resolution").itemText(0).lower()
    em = combos("em_resolution")
    assert "9 field levels" in em.itemText(1).lower() and "19 field levels" in em.itemText(3).lower()
    assert w.analysis_values()["field_current_min"] == -10.0
    w.limits_form.set_values({"field_current_min": -11.0})
    w.on_excitation_changed("field_current_min")
    assert "it needs −I_f,max ≤ I_f,min < I_f,max" in w.op_warn.text()
    _set_type(w, "eesm")
    w.limits_form.set_values({"field_current_min": -1.0})
    w.on_excitation_changed("field_current_min")
    assert "Minimum field current" not in w.op_warn.text()  # (an EESM may go negative too)
    w.limits_form.set_values({"field_current_min": 3.0})
    w.on_excitation_changed("field_current_min")
    w.on_analysis_changed("field_current_min")
    assert "minimum excitation" in w.limits_info.text()
    assert "4 field levels" in combos("map_resolution").itemText(0).lower()
    _set_type(w, "spmsm")
    w.limits_form.update_visibility(w.excitation_values() | {"type_id": "spmsm"})
    assert hidden()
