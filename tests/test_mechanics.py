import math

import numpy as np
import pytest

from torqueforge.femm.mechanics import STRESS_NOTE, MechMaterial, MechResult, solve_centrifugal

from .test_femm_model import _femm_available

STEEL = {"iron": MechMaterial(200e9, 0.3, 7800.0)}


def _sector_mesh(radius: float, sector_deg: float, rings: int = 40):
    """Delaunay mesh of a disk sector (node at the origin, nodes exactly on both edges)."""
    from scipy.spatial import Delaunay

    pts = [(0.0, 0.0)]
    for k in range(1, rings + 1):
        r = radius * k / rings
        n = max(2, math.ceil(math.radians(sector_deg) * r / (radius / rings)))
        th = np.radians(np.linspace(0.0, sector_deg, n + 1))
        pts += list(zip(r * np.cos(th), r * np.sin(th), strict=True))
    pts = np.array(pts)
    tri = Delaunay(pts).simplices
    e1, e2 = pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]
    a = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    return pts, tri[a > 1e-9]


@pytest.mark.parametrize("sector", [45.0, 90.0, 360.0])
def test_rotating_disk_matches_analytical_solution(sector):
    b, rho, E, nu = 80.0, 7800.0, 200e9, 0.3  # mm, kg/m³, Pa
    nodes, tri = _sector_mesh(b, sector)
    region = np.full(len(tri), "iron", dtype=object)
    xy, t, _reg, u, stress = solve_centrifugal(nodes, tri, region, STEEL, sector)
    w2 = MechResult.omega(10000.0) ** 2
    bm = b * 1e-3
    # plane stress, solid disk: u_r(b) = ρω²b(1-ν)(3+ν - (1+ν))b²/(8E) = ρω²b³(1-ν)/(4E)
    r = np.hypot(xy[:, 0], xy[:, 1])
    ur = (u[:, 0] * xy[:, 0] + u[:, 1] * xy[:, 1]) / np.where(r > 0, r, 1) * w2
    ur_exact = rho * w2 * bm**3 * (1 - nu) / (4 * E)
    assert ur[r > b - 1e-6].mean() == pytest.approx(ur_exact, rel=0.01)
    # centre: σ_r = σ_θ = (3+ν)/8·ρω²b² (von Mises equals it there)
    c = xy[t].mean(axis=1)
    near = np.hypot(c[:, 0], c[:, 1]) < 0.12 * b
    sx, sy, _ = (stress[near] * w2).T
    s0 = (3 + nu) / 8 * rho * w2 * bm**2
    assert ((sx + sy) / 2).mean() == pytest.approx(s0, rel=0.03)
    # rim: σ_θ(b) = (1-ν)/4·ρω²b², σ_r(b) = 0
    rim = np.hypot(c[:, 0], c[:, 1]) > 0.97 * b
    th = np.arctan2(c[rim, 1], c[rim, 0])
    s = stress[rim] * w2
    s_theta = s[:, 0] * np.sin(th) ** 2 + s[:, 1] * np.cos(th) ** 2 - 2 * s[:, 2] * np.sin(th) * np.cos(th)
    assert s_theta.mean() == pytest.approx((1 - nu) / 4 * rho * w2 * bm**2, rel=0.05)


def test_stress_scales_with_speed_squared():
    nodes, tri = _sector_mesh(50.0, 60.0, rings=12)
    region = np.full(len(tri), "iron", dtype=object)
    xy, t, reg, u, stress = solve_centrifugal(nodes, tri, region, STEEL, 60.0)
    res = MechResult(nodes=xy, tri=t, region=reg, u=u, stress=stress, sector_deg=60.0, repeats=6,
                     yield_strength=300e6, r_out=50.0, air_gap=1.0, pole_pairs=3, h=1.0)
    a, b = res.evaluate(5000.0), res.evaluate(10000.0)
    assert b["iron_max"] == pytest.approx(4 * a["iron_max"])
    assert b["growth_max"] == pytest.approx(4 * a["growth_max"])
    # at the yield speed the maximum stress reaches the yield strength
    assert res.evaluate(a["yield_speed"])["iron_max"] == pytest.approx(300e6, rel=1e-9)


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_centrifugal_stresses_of_real_rotors(tmp_path):
    from torqueforge.femm.mechanics import build_mech_model, run_mechanics
    from torqueforge.femm.runner import open_session
    from torqueforge.geometry import default_params

    s = open_session(True)
    try:
        out, mass, free = {}, {}, {}
        for tid in ("spmsm", "ipmsm_v", "eesm", "spmsm_cp", "eesm_non_salient"):
            # bonded steel shaft (one piece): the model of earlier versions
            r = run_mechanics(build_mech_model(tid, default_params(tid), {"mech_shaft": "bonded"}), s, str(tmp_path))
            out[tid], mass[tid] = r.evaluate(10000.0), r.mass_kg_per_m
            assert r.warnings == [STRESS_NOTE]  # every part is connected to the shaft (coils via their slot liners)
            assert {"iron", "shaft"} <= set(out[tid]["regions"])
            assert 1.0 < out[tid]["growth_max"] * 1e3 < 50.0  # µm: a few micrometres at 10000 rpm
            # default: non-magnetic shaft ('Air') in a free bore – no shaft, the lamination still holds together
            r = run_mechanics(build_mech_model(tid, default_params(tid), {}), s, str(tmp_path))
            free[tid] = r.evaluate(10000.0)
            assert r.warnings == [STRESS_NOTE] and "shaft" not in free[tid]["regions"] and r.shaft_joint == "none"
    finally:
        s.close()
    # free bore: the bore carries the full hoop stress (spmsm ≈ 2.8 × the bonded value, analytically 56.2 MPa at
    # 12 000 rpm for the lamination disc a = 35, b = 68 mm with the magnet pull 2.8 MPa, ∝ n²)
    assert free["spmsm"]["iron_max"] == pytest.approx(56.2e6 * (10 / 12) ** 2, rel=0.06)
    assert free["spmsm"]["iron_max"] > 2.5 * out["spmsm"]["iron_max"]
    # thin bridges / centre web of the IPM rotor carry far more than the solid SPM back iron
    assert out["ipmsm_v"]["iron_max"] > 5 * out["spmsm"]["iron_max"]
    assert 150e6 < out["ipmsm_v"]["iron_max"] < 800e6
    # SPMSM mass: steel disk r = 68 mm (π·0.068²·7650…7850 ≈ 112 kg/m) plus the magnet ring
    assert 112 < mass["spmsm"] < 130
    # the field coils of the cylindrical rotor hang in their liners: small stresses, no singular parts
    assert out["eesm_non_salient"]["regions"]["coil"]["max"] < 50e6


def _disk_with_sleeve(a: float, b: float, sector_deg: float):
    """Mesh of a disk sector of radius ``a`` with a ring ``a … b`` (nodes exactly on r = a)."""
    from scipy.spatial import Delaunay

    radii = np.concatenate([np.linspace(0.0, a, 26)[1:], np.linspace(a, b, 5)[1:]])
    pts = [(0.0, 0.0)]
    prev = 0.0
    for r in radii:
        h = r - prev
        prev = r
        n = max(2, math.ceil(math.radians(sector_deg) * r / h))
        th = np.radians(np.linspace(0.0, sector_deg, n + 1))
        pts += list(zip(r * np.cos(th), r * np.sin(th), strict=True))
    pts = np.array(pts)
    tri = Delaunay(pts).simplices
    e1, e2 = pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]
    tri = tri[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-9]
    c = pts[tri].mean(axis=1)
    region = np.where(np.hypot(c[:, 0], c[:, 1]) > a, "sleeve", "iron").astype(object)
    return pts, tri, region


def test_sleeve_interference_fit_matches_lame():
    """Steel disk with a titanium ring shrunk on (radial interference δ): contact pressure and hoop stress at
    standstill (Lamé, plane stress) and the lift-off speed, where the free radial growths differ by δ."""
    from types import SimpleNamespace

    a, b, delta, sector = 50.0, 54.0, 0.05, 45.0  # mm
    mats = {"iron": MechMaterial(200e9, 0.3, 7800.0), "sleeve": MechMaterial(114e9, 0.34, 4430.0)}
    nodes, tri, region = _disk_with_sleeve(a, b, sector)
    xy, t, reg, u, stress, u0, s0 = solve_centrifugal(nodes, tri, region, mats, sector,
                                                      eigen={"sleeve": -delta / a})
    sl = SimpleNamespace(strength_mpa=880.0, composite=False)
    res = MechResult(nodes=xy, tri=t, region=reg, u=u, stress=stress, sector_deg=sector, repeats=8,
                     yield_strength=400e6, r_out=b, air_gap=1.0, pole_pairs=4, h=0.5, u0=u0, stress0=s0,
                     r_sleeve_in=a, interference=delta, sleeve=sl, materials=mats)
    Eh, nh, rh = 200e9, 0.3, 7800.0
    Es, ns, rs = 114e9, 0.34, 4430.0
    am, bm, dm = a * 1e-3, b * 1e-3, delta * 1e-3
    p = dm / (am * ((bm**2 + am**2) / (bm**2 - am**2) / Es + ns / Es + (1 - nh) / Eh))
    ev = res.evaluate(0.0)
    assert ev["sleeve"]["p0_mean"] == pytest.approx(p, rel=0.03)
    assert ev["sleeve"]["hoop_max"] == pytest.approx(p * (bm**2 + am**2) / (bm**2 - am**2), rel=0.05)
    # lift-off: free growth of the ring's bore minus that of the disk rim equals δ
    ring = am / Es * (3 + ns) / 4 * rs * (bm**2 + (1 - ns) / (3 + ns) * am**2)
    disk = rh * am**3 * (1 - nh) / (4 * Eh)
    n_lift = math.sqrt(dm / (ring - disk)) * 60 / (2 * math.pi)
    assert ev["sleeve"]["liftoff_speed"] == pytest.approx(n_lift, rel=0.03)
    assert res.evaluate(n_lift)["sleeve"]["p_mean"] == pytest.approx(0.0, abs=0.03 * p)


def test_report_formats_infinite_values():
    """A sleeve that never lifts off (∞) or a speed that is never reached must not break the results table."""
    from torqueforge.femm.report import _f

    assert _f(math.inf) == "∞"
    assert _f(-math.inf) == "−∞"
    assert _f(math.nan) == "–"
    assert _f(np.float64(12345.6)) == "12346"



def _plate_result(h: float, field: str = "smooth") -> MechResult:
    """Square plate 0…2 mm of triangles (spacing ``h``), element stress σ_x at the centroid: ``smooth`` = 100 MPa·
    (1 + x/10 mm), ``hot`` = the same with the element nearest the corner (2, 2) at 1000 MPa, ``singular`` =
    100 MPa·(d/1 mm)^-0.4 with d the distance from the corner (2, 2), as at a sharp re-entrant corner."""
    from scipy.spatial import Delaunay

    g = np.arange(0.0, 2.0 + h / 2, h)
    nodes = np.array([(x, y) for x in g for y in g])
    tri = Delaunay(nodes).simplices
    c = nodes[tri].mean(axis=1)
    d = np.hypot(c[:, 0] - 2, c[:, 1] - 2)
    stress = np.zeros((len(tri), 3))
    stress[:, 0] = 100e6 * d**-0.4 if field == "singular" else 100e6 * (1 + c[:, 0] / 10)
    if field == "hot":
        stress[int(np.argmin(d)), 0] = 1000e6
    return MechResult(nodes=nodes, tri=tri, region=np.full(len(tri), "iron", dtype=object), u=np.zeros_like(nodes),
                      stress=stress, sector_deg=90.0, repeats=4, yield_strength=350e6, r_out=2.0, air_gap=1.0,
                      pole_pairs=2, h=h)


def test_peak_stress_is_not_decided_by_a_single_corner_element():
    smooth = _plate_result(0.02)
    peak_smooth, _ = smooth.peak_von_mises(smooth.stress, "iron")
    assert peak_smooth == pytest.approx(smooth.von_mises.max(), rel=0.01)  # smooth field: the element value
    hot = _plate_result(0.02, "hot")
    assert hot.von_mises.max() == pytest.approx(1000e6)
    peak_hot, _ = hot.peak_von_mises(hot.stress, "iron")
    assert peak_hot < 1.25 * peak_smooth  # one 0.0002 mm² element in a (quarter) disc of 0.1 mm radius


def test_peak_stress_of_a_singular_corner_does_not_depend_on_the_mesh():
    """The element value at a singular corner grows with every refinement, the averaged peak converges."""
    coarse, fine = _plate_result(0.04, "singular"), _plate_result(0.01, "singular")
    assert fine.von_mises.max() > 1.5 * coarse.von_mises.max()
    p_coarse = coarse.peak_von_mises(coarse.stress, "iron")[0]
    p_fine = fine.peak_von_mises(fine.stress, "iron")[0]
    assert p_fine == pytest.approx(p_coarse, rel=0.1)
    assert coarse.evaluate(1000.0)["regions"]["iron"]["max"] == pytest.approx(
        p_coarse * (1000 / 60 * 2 * math.pi) ** 2, rel=1e-9)
