import math
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.fluxmap import CurrentAngleSweep, FieldFluxMaps, FluxMapResult, PolarFluxMap, torque_speed
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from
from .test_femm_model import _femm_available


def _linear_machine(psi_pm=0.1, ld=2e-3, lq=5e-3, i_max=50.0, p=4, n=5):
    """Flux map of an ideal (unsaturated) IPM: ψ_d = ψ_pm + L_d i_d, ψ_q = L_q i_q."""
    i_d = np.linspace(-i_max, 0.0, n)
    i_q = np.linspace(0.0, i_max, n)
    dd, qq = np.meshgrid(i_d, i_q, indexing="ij")
    psi_d, psi_q = psi_pm + ld * dd, lq * qq
    return FluxMapResult(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", i_d=i_d,
                         i_q=i_q, psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * qq - psi_q * dd),
                         psi_abc=np.zeros((n, n, 3)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i_max)


def test_mtpa_inductances_and_characteristic_current():
    psi, ld, lq, i = 0.1, 2e-3, 5e-3, 50.0
    fm = _linear_machine(psi, ld, lq, i)
    dl = lq - ld  # analytic MTPA: i_d = (ψ - sqrt(ψ² + 8 ΔL² I²)) / (4 ΔL)
    id_opt = (psi - math.sqrt(psi**2 + 8 * dl**2 * i**2)) / (4 * dl)
    r = fm.mtpa_at(i)
    assert r["gamma"] == pytest.approx(math.degrees(math.asin(-id_opt / i)), abs=0.1)
    assert r["L_d"] == pytest.approx(ld) and r["L_q"] == pytest.approx(lq)
    assert np.nanmax(np.abs(fm.L_d - ld)) < 1e-12 and np.nanmax(np.abs(fm.L_q - lq)) < 1e-12
    assert fm.psi_d0 == pytest.approx(psi)
    assert fm.characteristic_current() == pytest.approx(psi / ld)
    traj = fm.mtpa()
    assert traj["torque"][0] == 0 and np.all(np.diff(traj["torque"]) > 0)  # torque grows with current
    assert np.all(np.diff(traj["gamma"][1:]) >= -1e-9)  # MTPA angle grows with current (reluctance)


@pytest.mark.parametrize("lq", [2e-3, 2.1e-3])
def test_mtpa_l_d_with_cross_saturation_near_i_d_0(lq):
    """SPM with cross saturation ψ_d = ψ_pm − c·i_q² + L_d·i_d: the MTPA point has i_d ≈ 0, where
    (ψ_d − ψ_d0)/i_d is the cross-saturation term divided by ≈ 0 (×11 or negative before). L_d with the magnet flux
    at the same i_q is exact – also for i_d = 0 exactly (lq = ld), and for the polar map and the angle sweep."""
    from torqueforge.femm.fluxmap import angle_sweep_from_maps

    psi, ld, c, i, p = 0.1, 2e-3, 4e-6, 50.0, 4
    ids, iqs = np.linspace(-i, i, 9), np.linspace(0.0, i, 6)
    dd, qq = np.meshgrid(ids, iqs, indexing="ij")
    psi_d, psi_q = psi - c * qq**2 + ld * dd, lq * qq
    fm = FluxMapResult(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", i_d=ids, i_q=iqs,
                       psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * qq - psi_q * dd),
                       psi_abc=np.zeros(dd.shape + (3,)), flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i)
    r = fm.mtpa_at(i)
    assert abs(r["i_d"]) < 0.1 * i and r["L_d"] == pytest.approx(ld, rel=1e-6)
    assert r["L_q"] == pytest.approx(lq, rel=1e-6)
    assert angle_sweep_from_maps(fm, n=91).mtpa_at()["L_d"] == pytest.approx(ld, rel=2e-2)


def test_torque_speed_of_linear_ipm():
    psi, ld, lq, i, p = 0.1, 2e-3, 5e-3, 50.0, 4
    fm = _linear_machine(psi, ld, lq, i, p)
    ts = torque_speed(fm, u_dc=400.0, n_max=10000, n_points=1001)
    r = fm.mtpa_at(i)
    n_base = 400 / math.sqrt(3) / math.hypot(r["psi_d"], r["psi_q"]) / (2 * math.pi * p) * 60
    assert ts.base_speed == pytest.approx(n_base, rel=0.01)
    assert ts.base_torque == pytest.approx(r["torque"], rel=0.005)
    assert ts.max_speed == pytest.approx(10000)  # I_ch = ψ/L_d = 50 A = Î: constant power
    assert np.all(np.diff(np.nan_to_num(ts.torque)) <= 1e-6)
    assert np.nanmax(ts.voltage) <= ts.v_max * (1 + 1e-6)


def test_torque_speed_mtpv_reduces_current():
    # I_ch = 0.1 / 4e-3 = 25 A < Î = 50 A: at high speed the current must drop (MTPV)
    ts = torque_speed(_linear_machine(0.1, 4e-3, 8e-3, 50.0), u_dc=400.0, n_max=15000)
    high = ts.speed_rpm > 3 * ts.base_speed
    assert np.nanmax(ts.current[high]) < 0.9 * 50.0


def test_torque_speed_needs_absolute_currents():
    fm = _linear_machine()
    fm.current_unit = "A/mm²"
    with pytest.raises(ValueError):
        torque_speed(fm, 400)


def _linear_sweep(psi_pm=0.1, ld=2e-3, lq=5e-3, i_max=50.0, p=4, n=10):
    """Constant-current angle sweep of the same ideal IPM as ``_linear_machine``."""
    g = np.linspace(0.0, 90.0, n)
    i_d, i_q = -i_max * np.sin(np.radians(g)), i_max * np.cos(np.radians(g))
    psi_d, psi_q = psi_pm + ld * i_d, lq * i_q
    return CurrentAngleSweep(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", gammas=g,
                             psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * i_q - psi_q * i_d),
                             psi_abc=np.zeros((n, 3)), psi_d0=psi_pm, psi_q0=0.0, torque0=0.0,
                             flux_linkage_per_turn=False, solve_seconds=0.0, i_rated=i_max)


@pytest.mark.parametrize("ld, lq", [(2e-3, 5e-3), (4e-3, 8e-3)])  # without / with MTPV
def test_fast_torque_speed_matches_flux_map_for_linear_machine(ld, lq):
    # fluxes are linear in the current along every γ: the fast method's interpolation is exact here
    fast = torque_speed(_linear_sweep(0.1, ld, lq, n=19), u_dc=400.0, n_max=15000)
    acc = torque_speed(_linear_machine(0.1, ld, lq), u_dc=400.0, n_max=15000)
    assert fast.base_speed == pytest.approx(acc.base_speed, rel=1e-3)
    np.testing.assert_allclose(np.nan_to_num(fast.torque), np.nan_to_num(acc.torque), rtol=2e-3, atol=1e-3)
    assert fast.method.startswith("fast") and acc.method.startswith("flux maps")
    assert _linear_sweep(0.1, ld, lq).mtpa_at()["gamma"] == pytest.approx(
        _linear_machine(0.1, ld, lq).mtpa_at(50.0)["gamma"], abs=0.1)


def _linear_polar(psi_pm=0.1, ld=2e-3, lq=5e-3, i_max=50.0, p=4, ni=5, ng=7):
    """Polar flux map of the same ideal IPM as ``_linear_machine``."""
    cur, gam = np.linspace(0.0, i_max, ni), np.linspace(0.0, 90.0, ng)
    ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
    dd, qq = -ii * np.sin(gg), ii * np.cos(gg)
    psi_d, psi_q = psi_pm + ld * dd, lq * qq
    return PolarFluxMap(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", currents=cur,
                        gammas=gam, psi_d=psi_d, psi_q=psi_q, torque=1.5 * p * (psi_d * qq - psi_q * dd),
                        psi_abc=np.zeros((ni, ng, 3)), flux_linkage_per_turn=False, solve_seconds=0.0,
                        i_rated=i_max)


@pytest.mark.parametrize("ld, lq", [(2e-3, 5e-3), (4e-3, 8e-3)])
def test_polar_flux_map_matches_cartesian(ld, lq):
    pol, cart = _linear_polar(0.1, ld, lq, ng=10), _linear_machine(0.1, ld, lq)
    assert pol.psi_d0 == pytest.approx(0.1) and pol.torque0 == 0
    assert np.nanmax(np.abs(pol.L_d - ld)) < 1e-9 and np.nanmax(np.abs(pol.L_q - lq)) < 1e-9
    assert np.isnan(pol.L_d[:, 0]).all() and np.isnan(pol.L_q[:, -1]).all()  # i_d = 0 resp. i_q = 0
    assert pol.characteristic_current() == pytest.approx(cart.characteristic_current(), rel=1e-6)
    assert pol.mtpa_at(50.0)["gamma"] == pytest.approx(cart.mtpa_at(50.0)["gamma"], abs=0.2)
    tp = torque_speed(pol, u_dc=400.0, n_max=15000)
    tc = torque_speed(cart, u_dc=400.0, n_max=15000)
    assert tp.base_speed == pytest.approx(tc.base_speed, rel=2e-3)
    np.testing.assert_allclose(np.nan_to_num(tp.torque), np.nan_to_num(tc.torque), rtol=5e-3, atol=1e-2)
    assert "polar" in tp.method
    for name, dd, qq, ll, *_ in pol.inductance_surfaces():  # smooth, physically sensible surfaces
        assert np.allclose(ll, ld if name == "L_d" else lq, rtol=1e-6)
        assert np.all(np.hypot(dd, qq) <= 50.0 + 1e-9)  # inside the current circle



@pytest.mark.parametrize("basis", ["cartesian", "polar", "sweep"])
def test_field_weakening_current_is_continuous(basis):
    """Ideal SynRM (ψ_d = L_d i_d, ψ_q = L_q i_q, R = 0): once the voltage limits the current, the best angle is
    constant, tan γ = L_q/L_d, with T = 1.5·p·(L_q − L_d)·(U/ω)²/(2·L_d·L_q). The current is not restricted to
    the 121 grid levels – no steps in I and no saw tooth in γ."""
    ld, lq, i_max, p = 2e-3, 8e-3, 50.0, 4
    fm = {"cartesian": lambda: _linear_machine(0.0, ld, lq, i_max, p),
          "polar": lambda: _linear_polar(0.0, ld, lq, i_max, p, ng=19),
          "sweep": lambda: _linear_sweep(0.0, ld, lq, i_max, p, n=19)}[basis]()
    ts = torque_speed(fm, u_dc=400.0, n_max=20000)
    weak = ~np.isnan(ts.torque) & (ts.current < 0.95 * i_max)
    assert weak.sum() > 100
    assert ts.gamma[weak] == pytest.approx(math.degrees(math.atan(lq / ld)), abs=0.1)
    assert np.abs(np.diff(ts.gamma[weak])).max() < 0.05
    w = ts.speed_rpm[weak] / 60 * 2 * math.pi * p
    np.testing.assert_allclose(ts.torque[weak], 1.5 * p * (lq - ld) * (ts.v_max / w) ** 2 / (2 * ld * lq), rtol=2e-3)
    level = ts.current[weak] / (i_max / 120)
    assert np.mean(np.abs(level - np.round(level)) > 1e-3) > 0.9  # between the grid levels
    assert np.nanmax(ts.voltage) <= ts.v_max * (1 + 1e-6)

def test_analysis_plan_flux_map_presets():
    base = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_rotation": True, "rotation_span": "full", "steps_per_60": 6}
    fast = analysis_plan(base | {"run_torque_speed": True})
    assert fast["rotation"] and fast["span_el"] == 360  # a full period: with the losses
    assert fast["losses"]
    assert fast["angle_sweep"] and not fast["fluxmap"]  # default: fast method, γ-sweep at Î only
    assert fast["torque_speed_source"] == "angle_sweep"
    assert fast["solutions"] == 36 + 10 + 1  # 10 angles + no load
    # medium / accurate torque–speed: flux maps of its own, polar coarse / fine, fixed rotor, map range 1
    plan = analysis_plan(base | {"run_torque_speed": True, "torque_speed_method": "medium", "map_grid": "dq",
                                 "map_range": 2.0, "map_rotor": "full"})
    assert plan["fluxmap"] and not plan["angle_sweep"] and plan["map_grid"] == "polar"
    assert (len(plan["current_fractions"]), len(plan["map_gammas"])) == (5, 13)  # coarse
    assert plan["current_fractions"][-1] == 1.0 and plan["map_span_el"] == 0.0  # medium: fixed rotor
    assert plan["map_gammas"][0] == -90.0 and plan["map_gammas"][-1] == 90.0  # γ = −90 … 90°
    assert plan["solutions"] == 36 + 4 * 13 + 1  # no load solved once
    acc = analysis_plan(base | {"run_torque_speed": True, "torque_speed_method": "accurate"})
    assert acc["map_span_el"] == 60.0 and acc["solutions"] == 36 + (4 * 13 + 1) * 6  # averaged over 1/6 rotation
    # ticked flux maps: the estimate uses them with their settings, whatever its method
    plan = analysis_plan(base | {"run_torque_speed": True, "torque_speed_method": "accurate", "run_fluxmap": True,
                                 "map_grid": "dq"})
    assert plan["torque_speed_source"] == "fluxmap" and plan["map_grid"] == "dq" and plan["solutions"] == 36 + 45
    acc = analysis_plan(base | {"run_fluxmap": True, "map_grid": "dq", "map_resolution": "accurate",
                                "map_range": 1.5})
    assert acc["map_grid"] == "dq" and acc["solutions"] == 36 + 17 * 9
    assert acc["id_fractions"][0] == -1.5 and acc["id_fractions"][-1] == 1.5 and 0.0 in acc["id_fractions"]
    assert analysis_plan(base | {"run_fluxmap": True, "map_resolution": "accurate"})["solutions"] == 36 + 8 * 19 + 1
    custom = analysis_plan(base | {"run_fluxmap": True, "map_grid": "dq", "map_resolution": "custom", "map_nd": 4,
                                   "map_nq": 7})
    assert (len(custom["id_fractions"]), len(custom["iq_fractions"])) == (5, 7)  # i_d = 0 added
    custom = analysis_plan(base | {"run_fluxmap": True, "map_resolution": "custom", "map_ni": 4, "map_ng": 6})
    assert (len(custom["current_fractions"]), len(custom["map_gammas"])) == (4, 6)
    assert custom["solutions"] == 36 + 3 * 6 + 1
    # rotor position: every grid point rotated over 1/6 or a full period (half of it with half-wave symmetry)
    sixth = analysis_plan(base | {"run_fluxmap": True, "map_rotor": "sixth", "map_steps_per_60": 4})
    assert sixth["map_span_el"] == 60.0 and sixth["solutions"] == 36 + (4 * 13 + 1) * 4
    full = analysis_plan(base | {"run_fluxmap": True, "map_rotor": "full", "map_steps_per_60": 4, "half_wave": True})
    assert full["map_span_el"] == 360.0 and full["map_positions"] == 12


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_flux_map_spmsm_with_femm():
    from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model
    from torqueforge.femm.runner import run_study
    from torqueforge.winding import generate_winding

    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS)
    exc["current_max"] = exc["current_peak"]  # Î_max = Î: the static solution is the grid point (0, Î_max)
    m = build_model("spmsm", legacy_params("spmsm"), generate_winding(48, 8, 6), exc, default_values(FEMM_PARAMS))
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": True, "run_fluxmap": True,
                                                            "map_grid": "dq", "map_resolution": "custom",
                                                            "map_nd": 3, "map_nq": 3,
                                                            "run_torque_speed": True, "ts_gamma_steps": 4})
    assert not plan["angle_sweep"]  # ticked flux maps are the torque–speed basis
    res, f = run_study(m, plan)
    f.close()
    fm = res.fluxmap
    assert res.angle_sweep is None and res.torque_speed_basis is fm
    np.testing.assert_allclose(fm.i_d, [-fm.i_rated, 0.0, fm.i_rated])  # field weakening and strengthening
    assert fm.psi_d0 == pytest.approx(0.315, rel=0.02)  # magnet flux at i_d = i_q = 0 (N42 of the database)
    assert fm.psi_d[-1, 0] > fm.psi_d0 > fm.psi_d[0, 0]  # i_d > 0 strengthens the field
    assert abs(fm.mtpa_at(fm.i_rated)["gamma"]) < 5  # surface magnets: MTPA at γ ≈ 0
    # grid point (i_d = 0, i_q = Î) is the static solution (γ = 0 at Î)
    assert fm.torque[1, -1] == pytest.approx(res.static.torque_nm, rel=1e-6)
    # the fields kept for the Fields tab (no extra solution): on the mesh of the static solution; the largest torque
    # up to Î is that grid point – its field is the static one
    fs = fm.fields
    assert fs.base is res.static and fs.snapshots[0].label.startswith("No load")
    rated = next(s for s in fs.snapshots if s.label.startswith("Max. torque up to Î"))
    assert (rated.i_d, rated.i_q) == pytest.approx((0.0, fm.i_rated))
    np.testing.assert_array_equal(rated.b_vec, res.static.b_vectors)
    np.testing.assert_array_equal(rated.a, res.static.a_elements)
    np.testing.assert_allclose(rated.j, res.static.j_elements, atol=1e-5)
    weak = fs.snapshots[-1]
    assert weak.label.startswith("Strongest field weakening") and weak.i_d == pytest.approx(-fm.i_rated)


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_polar_flux_map_spmsm_with_femm():
    from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model
    from torqueforge.femm.runner import run_study
    from torqueforge.winding import generate_winding

    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS)
    exc["current_max"] = exc["current_peak"]  # Î_max = Î: the static solution is the grid point (0, Î_max)
    m = build_model("spmsm", legacy_params("spmsm"), generate_winding(48, 8, 6), exc, default_values(FEMM_PARAMS))
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {
        "run_static": True, "run_fluxmap": True, "run_torque_speed": True, "map_resolution": "custom",
        "map_ni": 3, "map_ng": 5})
    assert plan["map_grid"] == "polar" and plan["solutions"] == 1 + 2 * 5 + 1
    res, f = run_study(m, plan)
    f.close()
    fm = res.fluxmap
    assert fm.kind == "polar" and fm.psi_d.shape == (3, 5)
    np.testing.assert_allclose(fm.gammas, [-90.0, -45.0, 0.0, 45.0, 90.0])
    assert np.all(fm.psi_d[0] == fm.psi_d0)  # one no-load solution shared by all angles
    assert fm.psi_d0 == pytest.approx(0.315, rel=0.02)
    assert fm.torque[-1, 2] == pytest.approx(res.static.torque_nm, rel=1e-6)  # (Î, γ = 0) = static point
    assert abs(fm.mtpa_at(fm.i_rated)["gamma"]) < 5


def _linear_eesm(levels=(0.0, 5.0, 10.0), m_f=0.012, ld=4e-3, lq=8e-3):
    """Ideal EESM: ψ_d = M_f·i_f + L_d i_d, ψ_q = L_q i_q, one polar map per field current."""
    maps = []
    for i_f in levels:
        fm = _linear_polar(m_f * i_f, ld, lq, ng=10)
        fm.field_current, fm.field_unit = i_f, "A"
        maps.append(fm)
    return FieldFluxMaps(maps=maps, i_f=np.array(levels), field_unit="A")


def test_field_flux_maps_eesm():
    # non-salient: at very high speed |ψ| → 0 forces i_d → -M_f·i_f/L and i_q → 0; the torque
    # 1.5·p·M_f·i_f·i_q is then largest when the characteristic current M_f·i_f/L equals Î, i.e. at
    # i_f* = Î·L/M_f = 6.7 A < I_f,max = 10 A
    fmf = _linear_eesm(m_f=0.03, ld=4e-3, lq=4e-3)
    c = fmf.field_curves()
    np.testing.assert_allclose(c["psi_d0"], [0.0, 0.15, 0.3], atol=1e-12)
    assert np.all(np.diff(c["torque"]) > 0)  # more field, more torque at Î
    assert fmf.mtpa_at(50.0) == fmf.top.mtpa_at(50.0)
    assert "× i_f 3" in fmf.label
    ts = torque_speed(fmf, u_dc=400.0, n_max=20000)
    top = torque_speed(fmf.top, u_dc=400.0, n_max=20000)
    assert ts.field_current is not None and ts.field_unit == "A"
    assert ts.field_current[0] == pytest.approx(10.0)  # full field below base speed
    assert ts.base_torque == pytest.approx(top.base_torque, rel=2e-3)
    ok = ~np.isnan(top.torque)
    assert np.all(ts.torque[ok] >= top.torque[ok] * (1 - 3e-3))  # i_f is an extra degree of freedom
    assert ts.field_current[-1] < 9.0  # field weakening with i_f
    far = torque_speed(fmf, u_dc=400.0, n_max=200000)  # ψ → 0: asymptotic optimum
    assert far.field_current[-1] == pytest.approx(50.0 * 4e-3 / 0.03, abs=0.3)
    assert top.max_speed < 15000 and ts.max_speed == 20000  # full field: I_ch = 75 A > Î limits the speed
    assert any("Field current optimised" in n for n in ts.notes)


@pytest.mark.parametrize("lq", [4e-3, 8e-3])  # non-salient / salient
def test_eesm_field_current_is_continuous_in_field_weakening(lq):
    """i_f, I and γ are optimised continuously: no staircase of the 41 coarse field levels, no jitter of i_f
    between neighbouring speeds and no saw tooth of γ."""
    fmf = _linear_eesm(m_f=0.03, ld=4e-3, lq=lq)
    ts = torque_speed(fmf, u_dc=400.0, n_max=20000)
    high = ~np.isnan(ts.torque) & (ts.speed_rpm > 5000)  # deep field weakening, away from the corner
    assert np.abs(np.diff(ts.field_current[high], 2)).max() < 0.02  # [A] (levels with tie-break: 0.175)
    assert np.abs(np.diff(ts.gamma[high], 2)).max() < 0.05  # [deg] (0.15 … 0.65)
    if lq != 4e-3:
        return
    weak = ~np.isnan(ts.torque) & (ts.field_current < 9.99)
    f = ts.field_current[weak]
    step = 10.0 / 40  # spacing of the coarse field levels
    off_grid = np.abs(f / step - np.round(f / step)) > 1e-6
    assert off_grid.mean() > 0.5  # i_f is not restricted to the coarse levels any more
    assert ts.field_current[-1] == pytest.approx(50.0 * 4e-3 / 0.03, abs=0.1)  # asymptotic optimum, finer than before
    assert np.abs(np.diff(ts.gamma[weak], 2)).max() < 1.5  # [deg] no jumps (the 41 coarse levels gave 2.45°)


def test_fast_torque_speed_eesm_keeps_max_field():
    sw = _linear_sweep(0.12, 4e-3, 8e-3)
    sw.field_current, sw.field_unit = 10.0, "A"
    ts = torque_speed(sw, u_dc=400.0)
    assert np.all(ts.field_current[~np.isnan(ts.torque)] == 10.0)
    assert any("maximum I_f" in n for n in ts.notes)


def test_analysis_plan_eesm_field_levels():
    base = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_fluxmap": True}
    assert analysis_plan(base | {"type_id": "spmsm"})["field_fractions"] is None
    fast = analysis_plan(base | {"type_id": "eesm"})
    np.testing.assert_allclose(fast["field_fractions"], [0.0, 0.25, 0.5, 0.75, 1.0])
    assert fast["solutions"] == 5 * (4 * 13 + 1)
    acc = analysis_plan(base | {"type_id": "eesm_non_salient", "map_resolution": "accurate", "map_grid": "dq"})
    assert len(acc["field_fractions"]) == 5 and acc["solutions"] == 5 * 17 * 9
    custom = analysis_plan(base | {"type_id": "eesm", "map_resolution": "custom", "map_ni": 3, "map_ng": 3,
                                   "map_nf": 1})
    assert custom["field_fractions"] is None and custom["solutions"] == 2 * 3 + 1


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_field_flux_maps_eesm_with_femm():
    from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model
    from torqueforge.femm.runner import run_study
    from torqueforge.winding import generate_winding

    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"mode": "turns_current"}
    exc["current_max"] = exc["current_peak"]  # Î_max = Î: the static solution is the grid point (Î_max, γ = 0)
    m = build_model("eesm", legacy_params("eesm"), generate_winding(48, 8, 6), exc, default_values(FEMM_PARAMS))
    plan = analysis_plan(default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {
        "type_id": "eesm", "run_static": True, "run_fluxmap": True, "run_torque_speed": True,
        "ts_gamma_steps": 4, "map_resolution": "custom", "map_ni": 2, "map_ng": 3, "map_nf": 2})
    assert plan["solutions"] == 1 + 2 * (1 * 3 + 1)  # the estimate uses the maps: no angle sweep
    res, f = run_study(m, plan)
    f.close()
    fmf = res.fluxmap
    i_f_max = exc["field_current"]
    np.testing.assert_allclose(fmf.i_f, [0.0, i_f_max])
    assert abs(fmf.maps[0].psi_d0) < 0.05 * abs(fmf.top.psi_d0)  # no field, no no-load flux
    assert fmf.top.psi_d0 > 0
    assert res.angle_sweep is None and res.torque_speed_basis is fmf
    assert fmf.top.torque[-1, 1] == pytest.approx(res.static.torque_nm, rel=1e-6)  # (Î, γ = 0) at I_f,max
    # fields at the highest field current (one set for all levels)
    assert fmf.fields is not None and all(m.fields is None for m in fmf.maps)
    assert all(s.field_current == pytest.approx(i_f_max) for s in fmf.fields.snapshots)
    rated = next(s for s in fmf.fields.snapshots if s.label.startswith("Max. torque up to Î"))
    np.testing.assert_array_equal(rated.b_vec, res.static.b_vectors)

def test_torque_speed_delta_raises_voltage_limit():
    """Delta: the phase winding gets U_dc instead of U_dc/√3 – √3 times the base speed, same torque."""
    fm = _linear_machine(0.1, 2e-3, 5e-3, 50.0, 4)
    star = torque_speed(fm, u_dc=400.0, n_max=10000, n_points=1001)
    delta = torque_speed(fm, u_dc=400.0, n_max=10000, n_points=1001, connection="delta")
    assert delta.v_max == pytest.approx(400.0)
    assert star.v_max == pytest.approx(400.0 / math.sqrt(3))
    assert delta.base_speed == pytest.approx(math.sqrt(3) * star.base_speed, rel=0.01)
    assert delta.base_torque == pytest.approx(star.base_torque)
    assert delta.connection == "delta"


def test_open_circuit_plan():
    """The open circuit is its own part: a rotation without stator current, counted separately."""
    base = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_open_circuit": True, "oc_span": "full",
                                              "oc_steps_per_60": 6}
    plan = analysis_plan(base)
    assert plan["open_circuit"] and not plan["rotation"]
    assert plan["oc_span_el"] == 360.0 and plan["counts"]["open_circuit"] == 36 and plan["solutions"] == 36
    half = analysis_plan(base | {"half_wave": True})
    assert half["counts"]["open_circuit"] == 18


def test_angle_sweep_range_from_gamma_min_max():
    base = default_values(ANALYSIS_PARAMS) | {"run_rotation": False} | {"run_static": False, "run_torque_speed": True,
                                              "ts_gamma_min": 15.0, "ts_gamma_max": 75.0, "ts_gamma_steps": 5}
    assert analysis_plan(base)["gammas"] == pytest.approx([15, 30, 45, 60, 75])
    swapped = analysis_plan(base | {"ts_gamma_min": 75.0, "ts_gamma_max": 15.0})["gammas"]
    assert swapped[0] == pytest.approx(15.0) and swapped[-1] == pytest.approx(75.0)


def test_constant_flux_torque_speed():
    """CF (i_d = 0): T = 1.5·p·ψ_pm·Î below base speed ω_b·√(ψ_pm² + (L_q Î)²) = U_max, no field weakening."""
    fm = _linear_machine(0.1, 2e-3, 5e-3, 50.0, 4)
    u_max = 400.0 / math.sqrt(3)
    for basis in (fm, _linear_sweep(0.1, 2e-3, 5e-3)):
        ts = torque_speed(basis, 400.0, n_max=12000, strategy="cf")
        assert ts.torque[0] == pytest.approx(30.0, rel=1e-4) and np.nanmax(np.abs(ts.gamma)) == 0.0
        n_b = u_max / math.hypot(0.1, 5e-3 * 50) / (2 * math.pi * 4) * 60
        assert ts.base_speed == pytest.approx(n_b, rel=1e-3)
        assert ts.max_speed <= u_max / 0.1 / (2 * math.pi * 4) * 60 and "constant flux" in ts.method
    with pytest.raises(ValueError, match="strategy"):
        torque_speed(fm, 400.0, strategy="xy")


@pytest.mark.parametrize("kind", ["cartesian", "polar"])
def test_angle_sweep_from_flux_maps(kind):
    """The current angle sweep at Î taken from flux maps: torque and fluxes of the ideal IPM on the current circle."""
    from torqueforge.femm.fluxmap import angle_sweep_from_maps

    psi_pm, ld, lq, i = 0.1, 2e-3, 5e-3, 50.0
    fm = _linear_polar(psi_pm, ld, lq, ng=10) if kind == "polar" else _linear_machine(psi_pm, ld, lq)
    sw = angle_sweep_from_maps(fm)
    assert sw.source == "flux maps" and sw.i_rated == i
    g = np.radians(sw.gammas)
    i_d, i_q = -i * np.sin(g), i * np.cos(g)
    # the polar map interpolates sin γ / cos γ with splines: agreement to the spline accuracy
    np.testing.assert_allclose(sw.psi_d, psi_pm + ld * i_d, atol=1e-5)
    np.testing.assert_allclose(sw.psi_q, lq * i_q, atol=1e-5)
    np.testing.assert_allclose(sw.torque, 1.5 * 4 * (sw.psi_d * i_q - sw.psi_q * i_d), rtol=1e-3, atol=1e-3)
    assert sw.mtpa_at()["gamma"] == pytest.approx(fm.mtpa_at(i)["gamma"], abs=0.2)


def test_mtpa_graph_has_the_flux_map_symbol():
    from torqueforge.gui.analysis_style import analysis_of

    assert analysis_of("MTPA: torque and angle vs. current") == "fluxmap"
    assert analysis_of("Current angle sweep at Î_max (from the flux maps)") == "torque_speed"
