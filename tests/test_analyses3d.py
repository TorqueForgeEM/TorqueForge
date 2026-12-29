"""The analyses of the 3D machine classes without iron losses (torqueforge3d.analyses3d): flux maps, current angle
sweep, torque–speed, demagnetisation and mechanics – on a linear reference machine (fake backend: exact values known)
and on the geometry of the AFM / TFM models (sample points of the magnets, positions). No FEMM / NGSolve solve."""

import math

import numpy as np
import pytest

from torqueforge3d import analyses3d as a3

PSI_PM, L_D, L_Q, P = 0.08, 2e-3, 3e-3, 5
N_SAMPLES = 50


class LinearBackend:
    """ψ_d = ψ_PM + L_d·i_d, ψ_q = L_q·i_q; H_∥ = −H_0 + k·i_d at the sample points (linear in the current)."""

    label = "linear test machine"
    pole_pairs = P
    rotor_angle = 0.0

    def __init__(self):
        self.calls = []
        self.h0 = np.linspace(400e3, 700e3, N_SAMPLES)
        self.k = np.linspace(2e3, 6e3, N_SAMPLES)  # [A/m per A]

    def span_of(self, mode):
        return float(mode.get("span_el", 0.0))

    def solve(self, points, mode, hpar=False, progress=None, should_stop=None):
        self.calls.append((list(points), dict(mode), hpar))
        n = int(mode.get("positions", 1)) if mode["kind"] == "demag" else 1
        out = []
        for cur, g in points:
            i_d, i_q = -cur * math.sin(math.radians(g)), cur * math.cos(math.radians(g))
            pd, pq = PSI_PM + L_D * i_d, L_Q * i_q
            h = np.tile(-self.h0 + self.k * i_d, (n, 1)) if hpar else None
            out.append(a3.PointResult(cur, g, 1.5 * P * (pd * i_q - pq * i_d), pd, pq, np.zeros(3), n, h))
        return out

    def magnet_samples(self):
        return a3.MagnetSamples(np.zeros((N_SAMPLES, 3)), np.ones(N_SAMPLES), np.zeros(N_SAMPLES, int), "test")

    def magnet_data(self):
        return 900e3, 1.05

    def demag_angles(self, n):
        return np.arange(n) * 1.0


def _plan(**kw):
    v = {"run_fluxmap": True, "map_grid": "polar", "map_resolution": "fast", "run_torque_speed": True,
         "run_demag": True, "demag_positions": 2, "demag_sc_method": "maps", "demag_map": True, "demag_map_ni": 3,
         "demag_map_ng": 5} | kw
    return a3.plan3d(v)


LIVE = {"u_dc": 400.0, "connection": "star", "r_phase": 0.05, "n_max": 8000.0, "temp": 20.0, "strategy": "mtpa"}


@pytest.mark.parametrize("grid", ["polar", "dq"])
def test_flux_map_of_a_linear_machine(grid):
    b = LinearBackend()
    plan = _plan(map_grid=grid)
    fm = a3.flux_map(b, plan, 100.0)
    assert fm.i_rated == 100.0 and fm.current_unit == "A" and fm.model.pole_pairs == P
    assert fm.psi_d0 == pytest.approx(PSI_PM)
    r = fm.mtpa_at(100.0)
    # (polar grid: the spline along γ interpolates sin / cos – exact to about 1e-5)
    assert r["L_d"] == pytest.approx(L_D, rel=1e-4) and r["L_q"] == pytest.approx(L_Q, rel=1e-4)
    # MTPA of the linear machine: i_d = ψ_PM/(4ΔL) − √(ψ_PM²/(16ΔL²) + I²/2), ΔL = L_q − L_d
    dl = L_Q - L_D
    i_d = PSI_PM / (4 * dl) - math.sqrt(PSI_PM**2 / (16 * dl**2) + 100.0**2 / 2)
    assert r["i_d"] == pytest.approx(i_d, abs=0.3)
    assert fm.rotor_span_el == 0.0 and b.calls[-1][1] == {"kind": "fixed"}


def test_flux_map_over_a_rotation_uses_the_rotation_mode():
    b = LinearBackend()
    plan = _plan(map_rotor="full", map_steps_per_60=4)
    fm = a3.flux_map(b, plan, 50.0)
    assert b.calls[-1][1] == {"kind": "rotation", "span_el": 360.0, "steps_per_60": 4}
    assert fm.rotor_span_el == 360.0 and "averaged" in fm.rotor_note


def test_extras_chain_sweep_torque_speed_demag():
    b = LinearBackend()
    plan = _plan(run_fluxmap=False, torque_speed_method="fast")
    parts = a3.requested_parts(plan)
    assert parts == ["angle_sweep", "demag", "demag_map"]
    ex = a3.run_extras(b, plan, parts, current=100.0, live=LIVE)
    sw = ex.angle_sweep
    assert sw.psi_d0 == pytest.approx(PSI_PM) and sw.mtpa_at()["L_q"] == pytest.approx(L_Q, rel=1e-4)
    ts, err = a3.torque_speed_of(ex, plan, LIVE)
    assert not err and ts.base_speed > 0 and ts.base_torque == pytest.approx(sw.mtpa_at()["torque"], rel=1e-3)
    # the short circuit from the sweep (no maps: linear) and its solution
    res = ex.demag
    assert set(res.cases) == {"noload", "overcurrent", "short_circuit", "q_axis"}
    assert res.short_circuit.method == "linear"
    assert res.cases["overcurrent"].i_d == pytest.approx(-2.0 * 100.0)
    ev = a3.demag_evaluation(ex, {"magnet": "custom", "magnet_hcj": 955.0, "magnet_knee": 0.9}, {"demag_tol": 1.0})
    # H_∥ = −H_0 + k·i_d: the critical factor of the overcurrent case is exact for the linear field
    oc = next(c for c in ev.cases if c.name == "overcurrent")
    hk = ev.hk
    s_el = (-hk + b.h0) / (-b.k * 200.0)  # factor on i_d = −200 A where each point reaches −H_k
    assert oc.crit_factor == pytest.approx(np.sort(s_el)[0], rel=1e-9)  # one point of 50 is 2 % > 1 %
    assert ex.demag_map.hpar_min.shape == (3, 5, N_SAMPLES) and ev.map_share is not None


def test_short_circuit_uses_the_flux_maps():
    b = LinearBackend()
    plan = _plan(demag_map=False)
    ex = a3.run_extras(b, plan, a3.requested_parts(plan), current=100.0, live=LIVE)
    sc = ex.demag.short_circuit
    assert sc.method == "maps"
    # the linear machine from its MTPA point: the undamped peak of the closed form bounds the damped one (R_s)
    from torqueforge.femm.short_circuit import linear_peak

    undamped = linear_peak(PSI_PM, L_D, L_Q, sc.i_d0, sc.i_q0)
    assert undamped < sc.peak_id < 0.85 * undamped


def test_part_keys_follow_the_settings():
    plan = _plan()
    k1 = a3.part_keys(plan, LIVE)
    k2 = a3.part_keys(_plan(map_resolution="accurate"), LIVE)
    assert k1["fluxmap"] != k2["fluxmap"] and k1["demag"] == k2["demag"]
    k3 = a3.part_keys(plan, LIVE | {"u_dc": 500.0})  # the short-circuit speed depends on the voltage limit
    assert k3["demag"] != k1["demag"] and k3["fluxmap"] == k1["fluxmap"]


def test_stop_raises():
    b = LinearBackend()
    b.solve = lambda points, mode, **kw: []
    with pytest.raises(InterruptedError):
        a3.flux_map(b, _plan(), 10.0)


# ------------------------------------------------------------------------------------------------ mechanics
def test_lame_free_disc_matches_the_closed_form():
    a, b, rho, nu, e = 0.05, 0.1, 7650.0, 0.29, 200e9
    part = a3.RingPart("disc", a * 1e3, b * 1e3, e, nu, rho, rho)
    mr = a3.MechRotor("disc", [part], 350e6, 1.0, b * 1e3, False)
    n = 10000.0
    w2 = (n * math.pi / 30) ** 2
    pr = mr.profile(part, n)
    # free annulus: σ_θ(a) = (3+ν)/4·ρω²·(b² + (1−ν)/(3+ν)·a²), σ_r = 0 at both edges
    s_ta = (3 + nu) / 4 * rho * w2 * (b * b + (1 - nu) / (3 + nu) * a * a)
    assert pr["sigma_t"][0] == pytest.approx(s_ta, rel=1e-9)
    assert abs(pr["sigma_r"][0]) < 1e-6 * s_ta and abs(pr["sigma_r"][-1]) < 1e-6 * s_ta
    ev = mr.evaluate(n)
    assert ev["max"] == pytest.approx(s_ta, rel=1e-9) and ev["yield_speed"] == pytest.approx(
        n * math.sqrt(350e6 / s_ta))


def test_ring_with_magnet_pressure():
    """A thin ring with an inner pressure q: σ_θ ≈ ρω²r² + q·r/t."""
    r0, r1 = 0.100, 0.102
    part = a3.RingPart("ring", r0 * 1e3, r1 * 1e3, 200e9, 0.3, 7800.0, 7800.0, surface_load=("in", 10.0, 99.0))
    mr = a3.MechRotor("ring", [part], 350e6, 1.0, r0 * 1e3, True, outer=True)
    n = 3000.0
    w2 = (n * math.pi / 30) ** 2
    q = 10.0 * w2 * 0.099
    rm, t = 0.5 * (r0 + r1), r1 - r0
    pr = mr.profile(part, n)
    assert pr["sigma_r"][0] == pytest.approx(-q, rel=1e-9)
    assert float(np.mean(pr["sigma_t"])) == pytest.approx(7800.0 * w2 * rm**2 + q * rm / t, rel=0.01)


def test_afm_and_tfm_mechanics_build():
    from torqueforge3d.afm import default_params as afm_defaults
    from torqueforge3d.afm.points import afm_mechanics
    from torqueforge3d.tfm.params import default_params as tfm_defaults
    from torqueforge3d.tfm.points import tfm_mechanics

    for top in ("sssr", "double_rotor", "double_stator", "multistack"):
        p = afm_defaults(top) | {"rotor_core": "iron"}
        mr = afm_mechanics(p)
        ev = mr.evaluate(6000.0)
        assert mr.parts and ev["max"] > 0 and ev["bond"][0][1] == "shear", top
    for side in ("inner", "outer"):
        mr = tfm_mechanics(tfm_defaults("ui", side))
        ev = mr.evaluate(3000.0)
        assert mr.outer == (side == "inner") and ev["max"] > 0
        assert ev["bond"][0][1] == ("pressure" if side == "inner" else "tension")


# ------------------------------------------------------------------------------------------------ geometry
def test_afm_magnet_samples_cover_the_magnets():
    from torqueforge3d.afm import default_params
    from torqueforge3d.afm.geometry import MAGNET, build_afm
    from torqueforge3d.afm.points import AfmBackend

    p = default_params("sssr")
    m = build_afm(p)
    vol = sum(f.poly.area * la.thickness for la in m.layers for f in la.faces if f.kind == MAGNET)
    ms = AfmBackend(p, "fem3d").magnet_samples()
    assert ms.volumes.sum() == pytest.approx(vol, rel=1e-9)
    ms25 = AfmBackend(p, "slices").magnet_samples()
    # the slices cover R_i … R_o: the magnet volume in the sector (without the arc/chord difference of the slices)
    assert ms25.volumes.sum() == pytest.approx(vol, rel=0.03)


def test_afm_positions_of_the_modes():
    from torqueforge3d.afm import default_params
    from torqueforge3d.afm.points import AfmBackend

    p = default_params("sssr") | {"rotor_angle": 1.0}
    b = AfmBackend(p, "slices")
    a, maps = b.positions({"kind": "fixed"})
    assert list(a) == [1.0] and maps is None
    a, maps = b.positions({"kind": "rotation", "span_el": 360.0, "steps_per_60": 4})
    assert len(a) == 12 and a[1] - a[0] == pytest.approx(180.0 / 12 / int(p["Zp"]))
    assert len({m.source for m in maps}) < 12  # the winding symmetry gives positions
    a, maps = b.positions({"kind": "rotation", "span_el": 60.0, "steps_per_60": 4})
    assert len(a) == 4 and a[-1] - a[0] == pytest.approx(45.0 / int(p["Zp"]))
    assert maps is None or all(m.source < 4 for m in maps)
    a = b.demag_angles(3)
    assert a[1] - a[0] == pytest.approx(360.0 / int(p["N_slot"]) / 3)


def test_tfm_magnet_samples_cover_the_magnets():
    from torqueforge.femm.materials import magnet_density
    from torqueforge3d.tfm.geometry import build_tfm, masses
    from torqueforge3d.tfm.params import default_params
    from torqueforge3d.tfm.points import TfmBackend

    p = default_params("ui", "inner")
    b = TfmBackend(p)
    ms = b.magnet_samples()
    m = build_tfm(p, theta_el=0.0)
    whole = masses(p)["magnet"] / magnet_density(p) * 1e9 / int(p["p"])  # one pole pair [mm³]
    assert ms.volumes.sum() == pytest.approx(whole / (2 if m.half else 1), rel=0.02)
    assert len(b.demag_angles(4)) == 6

