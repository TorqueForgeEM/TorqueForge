"""Rotor mechanics: shaft–hub joint, sleeve retention of surface magnets,
failed checks, failure speeds above 200 000 rpm and the memory-lean exact factorisation.
All against closed-form solutions on small meshes – no FEMM."""

import math
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.mechanics import (
    MAGNET_E,
    MechMaterial,
    MechResult,
    _crossing_speed,
    default_materials,
    mech_alerts,
    shaft_joint,
    solve_centrifugal,
    solve_mech_model,
)

W = MechResult.omega


def _rings(radii, regions, sector_deg: float, n_disc: int = 24, n_ring: int = 5):
    """Delaunay mesh of a disc sector made of the disc r < radii[0] and rings radii[k-1] … radii[k] (nodes exactly on
    every interface circle); ``regions`` names the disc and every ring."""
    from scipy.spatial import Delaunay

    rs = list(np.linspace(0.0, radii[0], n_disc + 1)[1:])
    for r0, r1 in pairwise(radii):
        rs += list(np.linspace(r0, r1, n_ring + 1)[1:])
    pts, prev = [(0.0, 0.0)], 0.0
    for r in rs:
        h = r - prev
        prev = r
        n = max(2, math.ceil(math.radians(sector_deg) * r / h))
        th = np.radians(np.linspace(0.0, sector_deg, n + 1))
        pts += list(zip(r * np.cos(th), r * np.sin(th), strict=True))
    pts = np.array(pts)
    tri = Delaunay(pts).simplices
    e1, e2 = pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]
    tri = tri[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-9]
    rc = np.hypot(*pts[tri].mean(axis=1).T)
    region = np.array([regions[int(np.searchsorted(radii, x))] for x in rc], dtype=object)
    return pts, tri, region


def _mm(materials, sector, r_out, joint="free", d_shaft=0.0, r_sleeve_in=0.0, delta=0.0, sleeve=None):
    return SimpleNamespace(materials=materials, sector_deg=sector, repeats=round(360 / sector), yield_strength=400e6,
                           r_out=r_out, air_gap=1.0, outer=False, r_gap=r_out, label="", geom={"Zp": 4}, h=0.5,
                           r_sleeve_in=r_sleeve_in, interference=delta, sleeve=sleeve, shaft_joint=joint,
                           shaft_interference=d_shaft, shaft_strength=300e6)


def _bore_hoop(res, speed, a, band=1.0):
    """Mean hoop stress of the lamination elements within ``band`` of the bore and their mean centroid radius [mm]."""
    sel = np.flatnonzero(res.region == "iron")
    rc = np.hypot(*res.nodes[res.tri[sel]].mean(axis=1).T)
    near = rc < a + band
    return float(res._polar(res.stress_at(speed), sel[near])[1].mean()), float(rc[near].mean())


def _ring_hoop(r, a, b, nu, rho, w2, p=0.0):
    """Hoop stress at r of a rotating ring a … b [m] with the pressure p at its bore (plane stress, Lamé)."""
    k = (3 + nu) / 8 * rho * w2
    c2 = (p + k * (b**2 - a**2)) * a**2 * b**2 / (b**2 - a**2)
    return k * b**2 + c2 / b**2 + c2 / r**2 - (1 + 3 * nu) / 8 * rho * w2 * r**2


HUB = MechMaterial(200e9, 0.3, 7800.0)
SHAFT = MechMaterial(210e9, 0.3, 7850.0)


def test_shaft_joint_choice_respects_a_non_magnetic_shaft():
    assert shaft_joint({}) == "none"  # default: shaft 'Air', free bore -> no shaft in the mechanics
    assert shaft_joint({"shaft": "1010 Steel"}) == "free"
    assert shaft_joint({"shaft": "Air", "mech_shaft": "press"}) == "press"
    assert shaft_joint({"mech_shaft": "bonded"}) == "bonded"
    assert default_materials({})["shaft"].E == pytest.approx(210e9)


@pytest.mark.parametrize("sector", [45.0, 360.0])
def test_free_bore_is_a_free_ring_and_a_free_disc(sector):
    """Free bore: the lamination is a free rotating ring (Lamé), the shaft a free solid disc – the bonded model gives a
    far lower bore stress."""
    a, b, n = 20.0, 60.0, 10000.0
    nodes, tri, region = _rings([a, b], ["shaft", "iron"], sector, n_ring=40)
    mats = {"iron": HUB, "shaft": SHAFT}
    res = solve_mech_model(_mm(mats, sector, b, "free"), nodes, tri, region)
    am, bm, w2 = a * 1e-3, b * 1e-3, W(n) ** 2
    hoop, rc = _bore_hoop(res, n, a)
    assert hoop == pytest.approx(_ring_hoop(rc * 1e-3, am, bm, 0.3, 7800.0, w2), rel=0.01)
    ev = res.evaluate(n)
    sh = ev["shaft"]
    disc = (3 + 0.3) / 8 * 7850.0 * w2 * am**2  # centre of a free solid disc (σ_r = σ_θ, von Mises equals it)
    assert sh["max"] == pytest.approx(disc, rel=0.04) and sh["joint"] == "free"
    assert sh["safety"] == pytest.approx(300e6 / sh["max"]) and "p_mean" not in sh
    # no shaft at all ('Air'): the same lamination
    none = solve_mech_model(_mm(mats, sector, b, "none"), nodes, tri, region)
    assert "shaft" not in set(none.region)
    assert none.evaluate(n)["iron_max"] == pytest.approx(ev["iron_max"], rel=1e-6)
    # bonded (one piece): the shaft holds the bore – much lower, not conservative
    bonded = solve_mech_model(_mm(mats, sector, b, "bonded"), nodes, tri, region).evaluate(n)
    assert ev["iron_max"] > 1.5 * bonded["iron_max"]
    assert bonded["shaft"]["p_mean"] < 0  # the bonded joint carries tension (a real joint would open)


def test_press_fit_shaft_matches_lame():
    """Press fit δ: contact pressure at standstill (Lamé, plane stress) and the lift-off speed, at which the free radial
    growths of the hub's bore and of the shaft differ by δ."""
    a, b, delta, sector = 20.0, 60.0, 0.01, 45.0
    nodes, tri, region = _rings([a, b], ["shaft", "iron"], sector, n_ring=40)
    res = solve_mech_model(_mm({"iron": HUB, "shaft": SHAFT}, sector, b, "press", d_shaft=delta), nodes, tri, region)
    am, bm, dm = a * 1e-3, b * 1e-3, delta * 1e-3
    p = dm / (am * (((bm**2 + am**2) / (bm**2 - am**2) + 0.3) / 200e9 + (1 - 0.3) / 210e9))
    ev = res.evaluate(0.0)
    assert ev["shaft"]["p0_mean"] == pytest.approx(p, rel=0.03)
    hoop, rc = _bore_hoop(res, 0.0, a)
    assert hoop == pytest.approx(_ring_hoop(rc * 1e-3, am, bm, 0.3, 7800.0, 0.0, p), rel=0.03)
    hub = am / 200e9 * (3 + 0.3) / 4 * 7800.0 * (bm**2 + (1 - 0.3) / (3 + 0.3) * am**2)
    shaft = 7850.0 * am**3 * (1 - 0.3) / (4 * 210e9)
    n_lift = math.sqrt(dm / (hub - shaft)) * 60 / (2 * math.pi)
    assert ev["shaft"]["liftoff_speed"] == pytest.approx(n_lift, rel=0.03)
    assert ev["shaft"]["liftoff_local"] <= ev["shaft"]["liftoff_speed"] * (1 + 1e-9)
    # above the (local) lift-off the joint opens: flagged
    above = res.evaluate(1.1 * n_lift)
    assert any("press fit" in x for x in above["alerts"])
    # the press fit raises the bore stress above the free bore at a speed where it still holds
    free = solve_mech_model(_mm({"iron": HUB, "shaft": SHAFT}, sector, b, "free"), nodes, tri, region)
    assert res.evaluate(0.5 * n_lift)["iron_max"] > free.evaluate(0.5 * n_lift)["iron_max"]


def _spm(sector=30.0, delta=0.0, magnet_e=1e9, composite=True):
    """Lamination disc r < 40, magnet ring 40 … 44 (no gaps), sleeve 44 … 45 mm (one ring of each)."""
    nodes, tri, region = _rings([40.0, 44.0, 45.0], ["iron", "magnet", "sleeve"], sector, n_disc=30, n_ring=4)
    sl = SimpleNamespace(strength_mpa=1500.0 if composite else 880.0, composite=composite,
                         density=1600.0 if composite else 4430.0, nu=0.3 if composite else 0.34)
    E_s = 140e9 if composite else 114e9
    mats = {"iron": HUB, "magnet": MechMaterial(magnet_e, 0.24, 7600.0), "sleeve": MechMaterial(E_s, sl.nu, sl.density)}
    mm = _mm(mats, sector, 45.0, "none", r_sleeve_in=44.0, delta=delta, sleeve=sl)
    return solve_mech_model(mm, nodes, tri, region), sl


def test_sleeve_safety_is_governed_by_the_retention_of_the_magnets():
    """With δ = 0 the bonded model hangs the magnets on the lamination (adhesive in tension); the sleeve must
    hold them alone: Lamé ring under the magnet pressure p = ρ_m·ω²·(r₂³ − r₁³)/(3·r₂)."""
    res, _ = _spm()
    assert res.surface_magnets and res.materials["magnet"].E == MAGNET_E  # pressed magnets: real stiffness
    n = 12000.0
    w2 = W(n) ** 2
    r1, r2, b = 0.040, 0.044, 0.045
    p = 7600.0 * w2 * (r2**3 - r1**3) / (3 * r2)
    hoop = _ring_hoop(r2, r2, b, 0.3, 1600.0, w2, p)
    ev = res.evaluate(n)["sleeve"]
    assert ev["retention_pressure"] == pytest.approx(p, rel=0.01)
    assert ev["retention_hoop"] == pytest.approx(hoop, rel=0.01)
    assert ev["governing"] == "retention" and ev["fe_checked"] < 0.5 * ev["retention_checked"]
    assert ev["safety"] == pytest.approx(1500e6 / hoop, rel=0.01)
    assert ev["failure_speed"] == pytest.approx(n * math.sqrt(1500e6 / hoop), rel=0.01)
    assert ev["fe_failure_speed"] > 1.5 * ev["failure_speed"]  # the bonded model alone would claim far more


def test_sleeve_interference_prestress_enters_the_governing_check():
    """A large interference pre-stresses the sleeve beyond the retention value – the bonded model (with the
    pre-stress) governs at low speed; the failure speed stays that of the retention (the magnets lift off, the
    pre-stress is lost) unless the pre-stress alone breaks the sleeve."""
    res, _ = _spm(delta=0.03, composite=False)
    ev = res.evaluate(6000.0)["sleeve"]
    assert ev["governing"] == "bonded model" and ev["fe_checked"] > ev["retention_checked"]
    assert ev["checked"] == pytest.approx(ev["fe_checked"])
    assert ev["p0_mean"] > 0
    assert ev["failure_speed"] == pytest.approx(min(ev["fe_failure_speed"], ev["retention_failure_speed"]), rel=1e-6)


def test_no_retention_check_for_buried_magnets():
    """Magnets that do not touch the sleeve (IPM) are held by the lamination – no retention row."""
    nodes, tri, region = _rings([30.0, 34.0, 44.0, 45.0], ["iron", "magnet", "iron", "sleeve"], 30.0, n_disc=24,
                                n_ring=4)
    sl = SimpleNamespace(strength_mpa=1500.0, composite=True, density=1600.0, nu=0.3)
    mats = {"iron": HUB, "magnet": MechMaterial(1e9, 0.24, 7600.0), "sleeve": MechMaterial(140e9, 0.3, 1600.0)}
    res = solve_mech_model(_mm(mats, 30.0, 45.0, "none", r_sleeve_in=44.0, sleeve=sl), nodes, tri, region)
    assert not res.surface_magnets and res.materials["magnet"].E == 1e9
    ev = res.evaluate(10000.0)["sleeve"]
    assert "retention_hoop" not in ev and ev["governing"] == "bonded model"


def test_failed_checks_are_flagged():
    """A safety factor below 1 is an alert (lamination, sleeve, wedges, shaft)."""
    nodes, tri, region = _rings([20.0, 60.0], ["shaft", "iron"], 45.0)
    res = solve_mech_model(_mm({"iron": HUB, "shaft": SHAFT}, 45.0, 60.0, "free"), nodes, tri, region)
    ok = res.evaluate(5000.0)
    assert ok["alerts"] == [] and ok["safety"] > 1
    bad = res.evaluate(1.2 * ok["yield_speed"])
    assert bad["safety"] < 1 and any(a.startswith("Lamination: safety factor") for a in bad["alerts"])
    weak = res.evaluate(5000.0, shaft_strength=0.5 * ok["shaft"]["max"])
    assert any(a.startswith("Shaft: safety factor") for a in weak["alerts"])
    assert mech_alerts({"speed_rpm": 1.0, "safety": 2.0, "sleeve": {"safety": 0.5, "failure_speed": 10.0},
                        "wedge": {"safety": 0.3, "failure_speed": 5.0}}) == [
        "Sleeve: safety factor 0.50 < 1 – it reaches its strength at 10 rpm.",
        "Wedges: safety factor 0.30 < 1 – they reach their strength at 5 rpm."]


def test_failure_speed_above_200000_rpm_is_found():
    """n_max may be up to 10⁶ rpm – the search does not stop at 200 000 rpm."""
    k = 1.0 / W(282500.0) ** 2
    assert _crossing_speed(lambda n: k * W(n) ** 2, 1.0) == pytest.approx(282500.0, rel=1e-6)
    assert _crossing_speed(lambda n: k * W(n) ** 2 / 100, 1.0) == pytest.approx(2825000.0, rel=1e-6)


def test_multigrid_solver_matches_the_direct_solve(monkeypatch):
    """Large systems are solved by multigrid-preconditioned CG with refinement to the backward error of a direct
    solver – the same displacements and stresses as the exact LU (forced here on a small rotor with a magnet ring
    of 1 GPa and a sleeve, cyclic sector)."""
    import torqueforge.femm.mechanics as mech

    nodes, tri, region = _rings([20.0, 40.0, 44.0, 45.0], ["iron", "iron", "magnet", "sleeve"], 45.0, n_disc=30,
                                n_ring=12)
    mats = {"iron": HUB, "magnet": MechMaterial(1e9, 0.24, 7600.0), "sleeve": MechMaterial(140e9, 0.3, 1600.0)}
    eigen = {"sleeve": -0.05 / 44.0}
    ref = solve_centrifugal(nodes, tri, region, mats, 45.0, eigen=eigen)  # direct (small system)
    used = {}
    orig = mech._AMG.__init__

    def spy(self, *a, **k):
        orig(self, *a, **k)
        used["amg"] = self

    monkeypatch.setattr(mech, "DIRECT_NNZ_MAX", 0)
    monkeypatch.setattr(mech._AMG, "__init__", spy)
    monkeypatch.setattr(mech, "_direct", lambda *a, **k: pytest.fail("fell back to the direct solver"))
    it = solve_centrifugal(nodes, tri, region, mats, 45.0, eigen=eigen)
    assert len(used["amg"].levels) >= 1  # a real multigrid hierarchy, not just the coarse direct solve
    for k in (3, 4, 5, 6):  # u, stress, u0, stress0
        assert np.abs(it[k] - ref[k]).max() <= 1e-9 * np.abs(ref[k]).max()
