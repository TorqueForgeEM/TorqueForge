"""Axial-flux machines: layered geometry, 2.5D FEMM slices, 3D NGSolve model."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from torqueforge3d.afm import build_afm, default_params
from torqueforge3d.afm.geometry import COIL, COILS, GAP, MAG, SYOKE, TOOTH
from torqueforge3d.afm.params import check
from torqueforge3d.afm.section import model_section

VARIANTS = [
    {"topology": "sssr"},
    {"topology": "double_rotor", "stator_yoke": "yokeless"},
    {"topology": "double_rotor", "stator_yoke": "yoked"},
    {"topology": "double_stator", "rotor_core": "coreless"},
    {"topology": "double_stator", "rotor_core": "iron"},
    {"topology": "multistack", "n_stators": 3, "stator_yoke": "yokeless", "rotor_core": "coreless"},
    {"topology": "multistack", "n_stators": 2, "stator_yoke": "yoked", "rotor_core": "iron"},
]


def _p(**over):
    p = default_params()
    p.update(over)
    return p


def _femm_available() -> bool:
    try:
        from torqueforge.femm.materials import library

        return bool(library())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.parametrize("over", VARIANTS, ids=lambda v: "-".join(str(x) for x in v.values()))
def test_stack(over):
    m = build_afm(_p(**over))
    kinds = [la.kind for la in m.layers]
    # contiguous layers, one gap between neighbouring discs
    for a, b in zip(m.layers, m.layers[1:], strict=False):
        assert abs(a.z1 - b.z0) < 1e-12
    assert kinds.count(GAP) == len(m.elements) - 1
    assert abs(sum(m.z_range)) < 1e-9  # centred
    # every gap: a rotor on exactly one side; its magnet layer next to it
    for i in m.gap_layers():
        la = m.layers[i]
        mag = i - 1 if la.gap_rotor > 0 else i + 1
        assert m.layers[mag].kind == MAG
    # flux continuity rule: yoked stators / iron cores mirror the magnets, yokeless stators / coreless rotors pass
    mags = [i for i, la in enumerate(m.layers) if la.kind == MAG]
    for a, b in itertools.pairwise(mags):
        between = {m.layers[k].kind for k in range(a + 1, b)}
        mirror = SYOKE in between or "rotor_core" in between
        assert m.layers[b].mag_dir == (-m.layers[a].mag_dir if mirror else m.layers[a].mag_dir)
    # coils: Q/3 coils per phase and stator face, phases balanced in the sector
    assert m.coils_per_phase == len(m.coil_layers()) * m.Q // 3
    counts = np.bincount([c.phase for c in m.coils], minlength=3)
    assert counts[0] == counts[1] == counts[2]


def test_phase_axes_and_currents():
    m = build_afm(_p())
    a = np.array(m.phase_axes_el)
    assert np.allclose(np.diff(np.unwrap(np.radians(a))) % (2 * np.pi), 2 * np.pi / 3)  # B 120° after A
    i = np.array(m.currents)
    assert abs(i.sum()) < 1e-9
    d, q = m.dq(i)
    assert abs(d) < 1e-9 and q == pytest.approx(float(m.params["current"]))


def test_invalid_parameters():
    assert check(_p(R_i=120.0))
    assert check(_p(N_slot=20, Zp=10))  # unbalanced
    with pytest.raises(ValueError):
        build_afm(_p(b_s=40.0))


def test_section_covers_sector_and_coil_sides():
    m = build_afm(_p(topology="double_rotor"))
    r = 80.0
    for la, ivs in zip(m.layers, model_section(m, r), strict=True):
        assert ivs[0].a0 == 0.0 and ivs[-1].a1 == pytest.approx(m.sector_deg)
        for x, y in itertools.pairwise(ivs):
            assert x.a1 == pytest.approx(y.a0, abs=1e-9)
        if la.kind == COILS:
            sides = [iv for iv in ivs if iv.face is not None and iv.face.kind == COIL]
            teeth = [iv for iv in ivs if iv.face is not None and iv.face.kind == TOOTH]
            assert len(sides) == 2 * len(teeth) == 2 * m.symmetry.n_slots
            widths = [(iv.a1 - iv.a0) for iv in sides]
            assert np.ptp(widths) < 1e-6
            # the coil side width at r: w_c along the chord, slightly more along the arc
            assert math.radians(widths[0]) * r == pytest.approx(m.coil_width, rel=0.01)


@pytest.mark.parametrize("over", VARIANTS, ids=lambda v: "-".join(str(x) for x in v.values()))
def test_surface_mesh(over):
    from torqueforge3d.afm.surface import afm_surface_mesh
    from torqueforge3d.surface import explode_offsets

    m = build_afm(_p(**over))
    sm = afm_surface_mesh(m, sectors=2, magnet_segments=(2, 2))
    assert len(sm.triangles) and len(sm.units)
    cats = {u.category for u in sm.units}
    assert {"stator", "coils", "magnets"} <= cats <= {"stator", "coils", "rotor", "magnets"}
    off = explode_offsets(sm.units, 1.0)
    assert np.abs(off).max() > 1.0
    assert np.allclose(explode_offsets(sm.units, 0.0), 0.0)


@pytest.mark.parametrize("over", [*VARIANTS, {"topology": "multistack", "n_stators": 3, "h_s0": 2.0},
                                  {"topology": "double_stator", "stator_yoke": "yoked", "h_s0": 2.0}],
                         ids=lambda v: "-".join(str(x) for x in v.values()))
def test_exploded_view_without_collisions(over):
    """Exploded view: no part passes through another at any stage (multistack: every air gap opened by what moves
    into it; coils off their teeth axially, beneath the shoes; magnet segments apart without closing in)."""
    from torqueforge3d.afm.surface import afm_surface_mesh
    from torqueforge3d.surface import explode_collisions

    sm = afm_surface_mesh(build_afm(_p(**over)), sectors=2, magnet_segments=(3, 2))
    assert sm.bodies and explode_collisions(sm, steps=41) == []


def test_exploded_view_ends_radially():
    """The last stage: magnets, coils and teeth move radially outwards (only then), the back irons stay."""
    from torqueforge3d.afm.surface import afm_surface_mesh
    from torqueforge3d.surface import explode_offsets

    sm = afm_surface_mesh(build_afm(_p(topology="multistack", n_stators=2, h_s0=2.0)), sectors=3)
    before, after = explode_offsets(sm.units, 0.75), explode_offsets(sm.units, 1.0)
    for i, u in enumerate(sm.units):
        moved = after[i] - before[i]
        assert moved[2] == pytest.approx(0.0, abs=1e-9)
        if u.category == "rotor":
            assert not np.any(moved)
        elif u.category in ("magnets", "coils"):
            box = sm.triangles[sm.unit == i].reshape(-1, 3)
            centre = 0.5 * (box.min(axis=0) + box.max(axis=0))[:2]
            assert moved[:2] @ centre > 0  # outwards


def test_exploded_view_ends_in_terraces():
    """The last stage, level by level in every stator (a multi-stack repeats it): the teeth out least and first, the
    coils further and later, the shoes in front of them furthest and last."""
    from torqueforge3d.afm.surface import RADIAL_BASE, RADIAL_STEP, afm_surface_mesh

    m = build_afm(_p(topology="multistack", n_stators=2, h_s0=2.0))
    sm = afm_surface_mesh(m)
    last = 3  # (ranks 0 … 3 in a yokeless stator with shoes: teeth, shoe opposite, coils, shoe in front)
    levels = {}  # (disc lift, category, direction of the lift-off, of the slide) -> {delay}
    for i, u in enumerate(sm.units):
        if not any(u.radial):
            continue
        box = sm.triangles[sm.unit == i].reshape(-1, 3)
        centre = 0.5 * (box.min(axis=0) + box.max(axis=0))[:2]
        growth = np.hypot(*u.radial[:2]) / np.hypot(*centre)
        assert growth == pytest.approx(RADIAL_BASE + RADIAL_STEP * u.delay * last, abs=0.08)  # further, the later
        levels.setdefault((u.lift[2], u.category, int(np.sign(u.spread[2])), int(np.sign(u.last[2]))), set()).add(
            u.delay)
    for seen in levels.values():
        assert len(seen) == 1  # a level moves as one
    stators = {lift for lift, cat, _s, _l in levels if cat == "coils"}
    assert len(stators) == 2
    for lift in stators:
        rank = {key[1:]: next(iter(v)) for key, v in levels.items() if key[0] == lift}
        side = next(s for c, _s, s in rank if c == "coils")  # the coils slide to this side
        # teeth (neither lifted nor slid) < coils < the shoes in front of them
        assert rank["stator", 0, 0] < rank["coils", 0, side] < rank["stator", side, 0]


def test_explosion_checker_finds_coils_through_teeth():
    """The check itself: coils moved radially (through their teeth) and magnets thrown too far collide."""
    import dataclasses

    from torqueforge3d.afm.surface import afm_surface_mesh
    from torqueforge3d.surface import explode_collisions

    sm = afm_surface_mesh(build_afm(_p(topology="multistack", n_stators=2, h_s0=2.0)))
    radial = [dataclasses.replace(u, spread=(80.0, 0.0, 0.0), last=(0.0, 0.0, 0.0)) if u.category == "coils" else u
              for u in sm.units]
    cats = {(sm.units[a].category, sm.units[b].category)
            for _t, a, b in explode_collisions(dataclasses.replace(sm, units=radial), steps=41)}
    assert cats & {("coils", "stator"), ("stator", "coils")}
    far = [dataclasses.replace(u, spread=tuple(4 * v for v in u.spread)) for u in sm.units]
    assert explode_collisions(dataclasses.replace(sm, units=far), steps=41)


def test_views(tmp_path):
    from torqueforge3d.afm.views import overview

    overview(build_afm(_p(topology="multistack")), str(tmp_path / "ms.png"))
    assert (tmp_path / "ms.png").stat().st_size > 10_000


# ------------------------------------------------------------------------------------------------ 2.5D FEMM
femm = pytest.mark.skipif(not _femm_available(), reason="FEMM not installed")


@femm
def test_slices_torque_matches_dq_and_sign():
    from torqueforge3d.afm.slices import solve_slices

    p = _p()
    nl = solve_slices(p, current=0.0, n_slices=2, instances=2)[0]
    assert abs(nl.psi_dq[1]) < 1e-3 * nl.psi_dq[0]  # no load at the d-axis: ψ_q = 0
    r = solve_slices(p, n_slices=2, instances=2)[0]
    t_dq = 1.5 * int(p["Zp"]) * nl.psi_dq[0] * float(p["current"])
    assert r.torque == pytest.approx(t_dq, rel=0.03)
    r2 = solve_slices(p, n_slices=2, instances=2, gamma=180.0)[0]
    assert r2.torque == pytest.approx(-r.torque, rel=0.02)


@femm
def test_slices_sector_equals_full_machine():
    from torqueforge3d.afm import geometry
    from torqueforge3d.afm.slices import FemmPool, _solve_slice, build_slice, slice_radii

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0)
    out = []
    for full in (False, True):
        m = geometry.build_afm(p, full=full)
        radii, dr = slice_radii(p, 1)
        sm = build_slice(m, float(radii[0]), dr, "coarse")
        res = FemmPool(1).run([(0, lambda f, fem, sm=sm, m=m: _solve_slice(f, sm, m, fem))])[0]
        out.append(res)
    assert out[0].force_x == pytest.approx(out[1].force_x, rel=0.02)
    assert np.allclose(out[0].psi, out[1].psi, rtol=0.01, atol=1e-4)


# the double rotor of a user project: at rotor positions 1.25° + k·2.5° the slices beyond r ≈ 91 mm did not mesh
# ("Solver failed: meshing failed") – long layer-interface segments between the magnet and tooth-shoe corners
MESH_CASE = {"topology": "double_rotor", "stator_yoke": "yokeless", "N_slot": 18, "Zp": 8, "g": 1.7,
             "alpha_m": 0.68, "h_ry": 9.5, "n_slices": 3}


def test_slice_interfaces_in_short_segments():
    from torqueforge3d.afm.slices import MAX_SEGMENT_MM, build_slice, slice_radii

    p = _p(**MESH_CASE)
    m = build_afm(p, rotor_angle=1.25)
    radii, dr = slice_radii(p, 3)
    sm = build_slice(m, float(radii[-1]), dr)
    horizontal = [s for s in sm.sketch.segments if abs(s.a[1] - s.b[1]) < 1e-12]
    assert horizontal and max(abs(s.b[0] - s.a[0]) for s in horizontal) <= MAX_SEGMENT_MM + 1e-9
    assert min(abs(s.b[0] - s.a[0]) for s in horizontal) > 0.2  # no slivers from the extra nodes


@femm
def test_slices_mesh_at_every_rotor_position():
    from torqueforge3d.afm.slices import solve_slices

    p = _p(**MESH_CASE)
    angles = [1.25, 3.75, 6.25]  # positions of the rotation (36 per half period) that did not mesh
    res = solve_slices(p, angles, instances=3)
    assert len(res) == 3 and all(np.isfinite(r.torque) for r in res)


@femm
def test_slices_without_a_fixed_potential():
    """Periodic slices have no boundary with A = 0: the own solver holds one node, the field is that of FEMM."""
    from torqueforge3d.afm.slices import solve_slices

    p = _p(**MESH_CASE)
    own, femm5 = (solve_slices(p | {"field_solver": k, "precision": 1e-9}, [1.25, 6.25], instances=2) for k in ("own", "femm"))
    for a, b in zip(own, femm5, strict=True):
        assert a.torque == pytest.approx(b.torque, rel=1e-5)
        np.testing.assert_allclose(a.psi, b.psi, atol=1e-6 * np.abs(b.psi).max())


@femm
def test_slice_field_pictures():
    from torqueforge3d.afm.field_view import interpolate
    from torqueforge3d.afm.study import run_study

    p = _p(n_slices=2)
    r = run_study(p, "slices", "rotation", positions=2, field=True)
    f = r.fields
    assert f["data"].shape[:3] == (2, 2, 3) and f["data"].dtype == np.float16
    assert len(f["u"]) == f["data"].shape[4] and len(f["z"]) == f["data"].shape[3]
    b = np.hypot(f["data"][:, :, 0].astype(float), f["data"][:, :, 1].astype(float))
    assert np.isfinite(b).all() and 0.5 < np.percentile(b, 99) < 3.0
    assert np.nanmax(np.abs(f["data"][:, :, 2].astype(float))) > 1e-4  # flux lines
    lo, hi = f["radii"]
    mid, how = interpolate(f, 1, 0.5 * (lo + hi))
    assert "interpolated" in how
    assert np.allclose(mid, 0.5 * (f["data"][1, 0].astype(float) + f["data"][1, 1].astype(float)), atol=1e-2)
    assert interpolate(f, 0, lo)[1] == "solved slice" and "nearest" in interpolate(f, 0, float(p["R_i"]))[1]
    nodes, tri = f["meshes"][1][0]  # the FEMM mesh of every slice and position, for the mesh display
    assert nodes.shape[1] == 2 and tri.shape[1] == 3 and tri.max() < len(nodes)
    assert nodes[:, 1].min() >= f["z"][0] - 1 and nodes[:, 0].max() <= 0.5 * np.pi * f["radii"][-1] * 4
    assert run_study(p, "slices", "static").fields is None  # only on request


def test_colours_of_the_2d_cross_section():
    from torqueforge.plotting import DEFAULT_COLORS, negative_color
    from torqueforge3d.afm.surface import afm_surface_mesh
    from torqueforge3d.afm.views import COLORS, PHASE_COLORS, face_color

    assert COLORS["N"] == DEFAULT_COLORS["magnetNorth"] and COLORS["S"] == DEFAULT_COLORS["magnetSouth"]
    assert PHASE_COLORS == tuple(DEFAULT_COLORS[f"phase{x}"] for x in "ABC")
    m = build_afm(_p())
    li = m.coil_layers()[0]
    coil = next(f for f in m.layers[li].faces if f.kind == "coil")
    c = next(c for c in m.coils if c.layer == li and c.tooth == coil.coil)
    expected = PHASE_COLORS[c.phase] if c.sign > 0 else negative_color(PHASE_COLORS[c.phase])
    assert face_color(m, coil, li) == expected
    assert face_color(m, coil, li, sign=-c.sign) != expected  # the other coil side in a section
    own = dict(DEFAULT_COLORS, magnetNorth="#123456")
    sm = afm_surface_mesh(m, colors=own)
    assert sm.legend["Magnet N"] == "#123456" and sm.legend["Coil A"] == DEFAULT_COLORS["phaseA"]


# ------------------------------------------------------------------------------------------------ 3D NGSolve
def test_coil_potential():
    from torqueforge3d.afm.fem3d import coil_potential, overlay_mesh

    m = build_afm(_p())
    ov = overlay_mesh(m, h=8.0)
    t = coil_potential(m, ov)
    assert t.min() >= -1e-9 and t.max() <= 1 + 1e-9
    ent = ov.entity[m.coil_layers()[0]]
    faces = m.layers[m.coil_layers()[0]].faces
    tooth_tris = [k for k, e in enumerate(ent) if e >= 0 and faces[e].kind == TOOTH]
    assert np.allclose(t[ov.tris[tooth_tris]], 1.0)
    ring = [k for k, e in enumerate(ent) if e >= 0 and faces[e].kind == COIL]
    assert 0.2 < t[ov.tris[ring]].mean() < 0.8


def test_overlay_no_slivers():
    """A 0.2° strip of a magnet at the sector side (sssr, rotor at 2°) must not give degenerate elements: arcs of two
    points would be chords 1e-4 mm beside the true arcs of the other layers (NaN in the 3D solve)."""
    from torqueforge3d.afm.fem3d import overlay_mesh

    ov = overlay_mesh(build_afm(default_params("sssr"), rotor_angle=2.0), h=3.0)
    p = ov.pts[ov.tris]
    area = 0.5 * np.abs((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    assert area.min() > 1e-5


def test_snap_rotor_corners():
    import shapely

    from torqueforge3d.afm.fem3d import _snap

    stator = shapely.box(0.0, 0.0, 10.0, 10.0)
    rotor = shapely.box(10.01, 0.0, 20.0, 10.0)
    (moved,) = _snap([stator], [rotor])
    assert {(10.0, 0.0), (10.0, 10.0)} <= set(moved.exterior.coords)
    assert _snap([stator], [shapely.box(10.5, 0.0, 20.0, 10.0)])[0].equals(shapely.box(10.5, 0.0, 20.0, 10.0))


@femm
def test_3d_matches_25d_coarse():
    """Coarse 3D model vs. 2.5D: the magnet flux linkage and the torque within a few per cent (the difference is
    the radial edge effect)."""
    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.geometry import operating_currents
    from torqueforge3d.afm.slices import solve_slices

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0)
    ref = solve_slices(p, n_slices=3, instances=3)[0]
    m = build_afm(p)
    m.currents = operating_currents(m)
    s = solve3d(m, build_mesh(m, h=6.0, dz_max=6.0))
    assert s.torque() == pytest.approx(ref.torque, rel=0.06)
    psi_d, psi_q = m.dq(s.flux_linkage())
    assert psi_d == pytest.approx(ref.psi_dq[0], rel=0.04)
    # the closed coil rings add the leakage of the end turns: more q-axis flux linkage than the 2.5D slices
    assert ref.psi_dq[1] < psi_q < 2 * ref.psi_dq[1]


def test_field_smoothing_per_region_and_point_location():
    from torqueforge3d.afm.fieldmath import corner_average, locate

    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [2.0, 1.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]])
    vals = np.array([[1.0], [3.0], [10.0], [20.0]])
    area = np.full(4, 0.5)
    c = corner_average(tris, np.array([0, 0, 1, 1]), vals, area)
    # node 1 and 2 are shared by both groups: every group keeps its own mean, the jump stays sharp
    assert c[0, 1, 0] == pytest.approx(1.0) and c[2, 0, 0] == pytest.approx(15.0)
    assert c[0, 2, 0] == pytest.approx(2.0) and c[3, 2, 0] == pytest.approx(20.0)
    assert corner_average(tris, None, vals, area)[0, 2, 0] == pytest.approx(8.0)  # one region: the three at node 2
    q = np.array([[0.7, 0.2], [0.2, 0.7], [1.5, 0.1], [3.0, 0.5]])
    t, lam, inside = locate(pts, tris, q, k=3)
    assert list(t[:3]) == [0, 1, 2] and list(inside) == [True, True, True, False]
    assert np.allclose(np.einsum("ni,nij->nj", lam[:3], pts[tris[t[:3]]]), q[:3])


def test_3d_field_of_every_prism_and_cuts():
    """B per prism in the order of the prism layers and triangles (NGSolve numbers the elements by domain), and the
    cuts in the three directions consistent with the point evaluation."""
    import ngsolve as ngs

    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.field3d import Field3d, components

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0)
    m = build_afm(p)
    s = solve3d(m, build_mesh(m, h=6.0, dz_max=6.0))
    f = s.element_field()
    nt = len(f["tris"])
    assert f["B"].shape == (len(f["levels"]) - 1, nt, 3) and f["B"].dtype == np.float16
    vol = np.asarray(ngs.Integrate(ngs.CoefficientFunction(1.0), s.ngmesh, element_wise=True))
    cz = np.asarray(ngs.Integrate(ngs.z, s.ngmesh, element_wise=True)) / vol * 1e3
    k = s.mesh.order // nt
    assert np.allclose(cz, 0.5 * (f["levels"][k] + f["levels"][k + 1]), atol=1e-6)
    fld = Field3d(f)
    gap = m.layers[m.gap_layers()[0]]
    z_gap = 0.5 * (gap.z0 + gap.z1)
    for cut in (fld.cut_z(z_gap), fld.cut_theta(0.4 * fld.theta_range[1]), fld.cut_r(55.0)):
        assert len(cut.xyz)
        b_pt, _kind = fld.at(cut.xyz.mean(axis=1))
        inner = np.isfinite(b_pt).all(axis=1)
        diff = np.linalg.norm(b_pt[inner] - cut.b.mean(axis=1)[inner], axis=1)
        assert np.median(diff) < 0.02
    bz = components(fld.cut_z(z_gap).b, fld.cut_z(z_gap).xyz)["bz"]
    assert 0.4 < np.percentile(np.abs(bz), 90) < 1.6  # air-gap field of the magnets


def test_3d_body_surfaces_and_clipping():
    """The body surfaces of the prism mesh (faces between solid and air) and their clipping at a cut."""
    from torqueforge3d.afm.field3d import Field3d, clip, kept, refine

    tri = np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    fine, val, parent = refine(tri, tri.copy(), h=1.0)
    assert np.linalg.norm(fine[:, [1, 2, 0]] - fine, axis=2).max() <= 1.0 and (parent == 0).all()
    assert np.allclose(val, fine)  # linear values: exact at the new corners
    assert np.isclose(np.abs(np.cross(fine[:, 1] - fine[:, 0], fine[:, 2] - fine[:, 0])[:, 2]).sum(), 10.0)
    from torqueforge3d.afm.fem3d import build_mesh

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0)
    m = build_afm(p)
    mesh = build_mesh(m, h=6.0, dz_max=6.0)
    nl, nt = len(mesh.levels) - 1, len(mesh.overlay.tris)
    b = np.zeros((nl, nt, 3), dtype=np.float16)
    b[..., 2] = 1.0
    f = Field3d({"pts": mesh.overlay.pts, "tris": mesh.overlay.tris, "levels": mesh.levels, "owner": mesh.owner,
                 "dom": mesh.dom_of, "domains": mesh.domains, "B": b})
    surf, bs = f.surface()
    assert len(surf) and np.allclose(bs[..., 2], 1.0)
    # the discs are covered: the outermost surfaces lie at the ends of the rotor discs
    z = surf[..., 2]
    assert z.min() == pytest.approx(m.layers[1].z0) and z.max() == pytest.approx(m.layers[-2].z1)
    cuts = {"r": (55.0, False)}
    inner, _ = clip(surf, bs, cuts, h=1.0)
    assert np.hypot(*inner.mean(axis=1)[:, :2].T).max() <= 55.0 and kept(inner.mean(axis=1), cuts).all()


def _area(tri: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def test_hidden_components():
    """Components (disc × part) hidden in the 3D views: the model surface leaves them out; the field surface closes
    over the shown neighbours exactly as if the hidden bodies were air – for the mirrored half with the components of
    the other disc; cuts and arrows carry the domain of every triangle / point."""
    from torqueforge3d.afm.components import components, domain_component, domain_visibility
    from torqueforge3d.afm.fem3d import build_mesh
    from torqueforge3d.afm.field3d import Field3d, Machine, _kind
    from torqueforge3d.afm.surface import afm_surface_mesh

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0, topology="double_rotor", stator_yoke="yokeless")
    m = build_afm(p)
    comps = components(m)
    assert [c.label for c in comps] == ["Rotor 1 – back iron", "Rotor 1 – magnets", "Stator 1 – iron",
                                        "Stator 1 – coils", "Rotor 2 – back iron", "Rotor 2 – magnets"]
    keys = {c.key for c in comps}
    coils = {c.key for c in comps if c.kind == "coils"}
    full = afm_surface_mesh(m)
    assert 0 < len(afm_surface_mesh(m, hidden=coils).triangles) < len(full.triangles)
    assert len(afm_surface_mesh(m, hidden=keys).triangles) == 0

    mesh = build_mesh(m, h=6.0, dz_max=6.0)
    assert mesh.mirror  # yokeless: only z ≥ 0 solved – the upper rotor is Rotor 2, its mirror image Rotor 1
    rng = np.random.default_rng(1)
    b = rng.normal(size=(len(mesh.levels) - 1, len(mesh.overlay.tris), 3)).astype(np.float16)
    f = {"pts": mesh.overlay.pts, "tris": mesh.overlay.tris, "levels": mesh.levels, "owner": mesh.owner,
         "dom": mesh.dom_of, "domains": mesh.domains, "B": b, "mirror": mesh.mirror}
    fld = Field3d(f)
    hide = {"Rotor 2/magnets", "Stator 1/coils"}
    up, low = domain_visibility(m, mesh.domains, hide)
    solid = fld.solid_domains()
    tri, _b, _seg = Machine(fld).surface(shown=(up & solid, low & solid))

    def as_air(mirrored: bool):
        names = [("air" + n[n.index("/"):]) if domain_component(m, n, mirrored) in hide else n for n in mesh.domains]
        return Machine(Field3d(dict(f, domains=names))).surface()[0]

    zc = tri[..., 2].mean(axis=1)
    ref_up, ref_low = as_air(False), as_air(True)
    assert len(tri[zc > 1e-9]) == len(ref_up[ref_up[..., 2].mean(axis=1) > 1e-9])
    assert _area(tri[zc > 1e-9]) == pytest.approx(_area(ref_up[ref_up[..., 2].mean(axis=1) > 1e-9]), rel=1e-9)
    assert _area(tri[zc < -1e-9]) == pytest.approx(_area(ref_low[ref_low[..., 2].mean(axis=1) < -1e-9]), rel=1e-9)
    # the lower half keeps its magnets (Rotor 1), the upper one shows the back iron under the hidden magnets
    assert _area(tri[zc < -1e-9]) != pytest.approx(_area(tri[zc > 1e-9]), rel=1e-3)
    # cuts and arrows: the domain of every triangle, consistent with its kind (also for the copies)
    names = ["none", *mesh.domains]
    for key, value in (("z", -0.5 * (m.layers[m.gap_layers()[0]].z0 + m.layers[m.gap_layers()[0]].z1)),
                       ("theta", 10.0), ("r", 55.0)):
        for whole in (False, True):
            cut = Machine(fld).cut(key, value, whole)
            assert len(cut.dom) == len(cut.kind) and len(cut.mesh_dom) == len(cut.mesh_kind)
            assert all(_kind(names[d]) == k for d, k in zip(cut.dom, cut.kind, strict=True) if d)
        _xyz, _bb, kind, dom = fld.arrows(key, value, n=8, with_domain=True)
        assert all(_kind(names[d]) == k for d, k in zip(dom, kind, strict=True) if d)


def test_coils_wound_round_the_tooth():
    """The coil has the same width all the way round: along the tooth sides and in the end turns, with round outer
    corners about the tooth corners (radius = coil width)."""
    import shapely

    from torqueforge3d.afm.params import coil_width

    p = _p()
    m = build_afm(p)
    li = m.coil_layers()[0]
    coil = next(f for f in m.layers[li].faces if f.kind == "coil")
    tooth = next(f for f in m.layers[li].faces if f.kind == "tooth" and f.coil == coil.coil)
    w = coil_width(p)
    outer = shapely.Polygon(coil.poly.exterior)
    assert coil.poly.is_valid and shapely.Polygon(coil.poly.interiors[0]).area == pytest.approx(tooth.poly.area)
    # every point of the outer outline is the coil width away from the tooth (round corners, no square ones)
    ring = np.asarray(outer.exterior.coords)
    d = np.array([tooth.poly.distance(shapely.Point(x, y)) for x, y in ring])
    assert np.allclose(d, w, atol=1e-3 * w)
    assert outer.area == pytest.approx(tooth.poly.buffer(w, quad_segs=64).area, rel=2e-3)


@pytest.mark.parametrize("q, zp", [(24, 7), (18, 8)])
def test_3d_overlay_meshes_at_every_rotor_position(q, zp):
    """Rotor arcs on the circles of the stator layers (R_i, R_o) split at other corners gave OCC two curves 1e-7 mm
    apart at some positions (24 slots / 14 poles): a sliver face the mesher could not mesh. The rotor is then shifted
    by ≤ 0.03°."""
    from torqueforge3d.afm.fem3d import NUDGES_DEG, overlay_mesh
    from torqueforge3d.afm.study import study_angles

    p = _p(**MESH_CASE) | {"N_slot": q, "Zp": zp}
    for a in study_angles(p, "rotation", 36):
        ov = overlay_mesh(build_afm(p, rotor_angle=float(a)), 3.0)
        assert ov.nudge_deg in NUDGES_DEG and len(ov.tris)


def test_3d_mesh_settings_from_the_parameters():
    """The 3D mesh inputs (element size, prism layers across the gap, largest prism height): "normal" are the
    defaults; the mesh takes them from the parameters, explicit arguments win; values without a
    preset name get the matching preset or Custom."""
    pytest.importorskip("ngsolve")
    from torqueforge3d.afm.fem3d import RYOKE, build_mesh, mesh_settings
    from torqueforge3d.afm.params import MESH3D_KEYS, MESH3D_PRESETS, mesh3d_preset, with_mesh_preset

    d = default_params()
    assert d["mesh3d_quality"] == "normal" and {k: d[k] for k in MESH3D_KEYS} == MESH3D_PRESETS["normal"]
    assert mesh_settings({}) == {"h": 3.0, "gap_layers": 2, "dz_max": 4.0} == mesh_settings(d)
    assert all(mesh3d_preset(v) == k for k, v in MESH3D_PRESETS.items())
    assert with_mesh_preset({"mesh3d": 7.0})["mesh3d_quality"] == "custom"
    assert with_mesh_preset({"mesh3d": 3.0})["mesh3d_quality"] == "normal"
    assert with_mesh_preset({"mesh3d_quality": "fine"} | MESH3D_PRESETS["normal"])["mesh3d_quality"] == "normal"
    assert with_mesh_preset({"mesh3d_quality": "custom"} | MESH3D_PRESETS["normal"])["mesh3d_quality"] == "custom"
    assert "mesh3d_quality" not in with_mesh_preset({"R_o": 100.0})

    p = _p(**MESH_CASE) | {"mesh3d": 7.0, "mesh3d_gap_layers": 3, "mesh3d_dz": 7.0, "mesh3d_quality": "custom"}
    m = build_afm(p)
    gap = m.gap_layers()[-1]  # (the upper one: with the axial mirror symmetry only z ≥ 0 is meshed)
    mesh = build_mesh(m)
    assert int(np.sum(mesh.owner == gap)) == 3
    assert (mesh.info["h_mm"], mesh.info["gap_layers"], mesh.info["dz_max_mm"]) == (7.0, 3, 7.0)
    thick = [li for li, la in enumerate(m.layers) if la.kind == RYOKE][-1]  # the upper rotor back iron
    assert np.all(np.diff(mesh.levels)[mesh.owner == thick] <= 7.0 + 1e-9)
    finer = build_mesh(m, gap_layers=1, dz_max=2.0)  # explicit arguments win
    assert int(np.sum(finer.owner == gap)) == 1 and np.all(np.diff(finer.levels)[finer.owner == thick] <= 2.0 + 1e-9)
    assert len(finer.levels) > len(mesh.levels)


@pytest.mark.parametrize("over, sym", [({"topology": "double_rotor", "stator_yoke": "yokeless"}, 1),
                                       ({"topology": "double_stator", "rotor_core": "coreless"}, 1),
                                       ({"topology": "double_stator", "rotor_core": "iron"}, -1),
                                       ({"topology": "sssr"}, 0)])
def test_axial_mirror_symmetry(over, sym):
    from torqueforge3d.afm.fem3d import mirror_symmetry

    assert mirror_symmetry(build_afm(_p(**over), rotor_angle=3.0)) == sym


def test_3d_half_model_equals_the_full_model():
    """Yokeless: only z ≥ 0 meshed (the flux crosses the mid-plane, natural boundary condition there) – torque, flux
    linkage and the air-gap field of the gap below the mid-plane as with the whole model, at half the unknowns."""
    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.field3d import Field3d
    from torqueforge3d.afm.geometry import operating_currents

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0, topology="double_rotor")
    m = build_afm(p, rotor_angle=3.0)
    m.currents = operating_currents(m)
    half = solve3d(m, build_mesh(m, h=7.0, dz_max=7.0))
    full = solve3d(m, build_mesh(m, h=7.0, dz_max=7.0, mirror=False))
    assert half.mesh.mirror == 1 and full.mesh.mirror == 0 and half.ndof < 0.6 * full.ndof
    assert half.torque() == pytest.approx(full.torque(), rel=1e-5)
    assert np.allclose(half.flux_linkage(), full.flux_linkage(), rtol=1e-5, atol=1e-8)
    assert np.allclose(half.gap_field(20, gap=0)["b_z"], full.gap_field(20, gap=0)["b_z"], atol=1e-6)
    # the field of the half model, mirrored, is that of the whole model everywhere
    fh, ff = Field3d(half.element_field()), Field3d(full.element_field())
    rng = np.random.default_rng(0)
    r, th, z = rng.uniform(42, 68, 500), rng.uniform(5, 85, 500), rng.uniform(-15, 15, 500)
    pts = np.column_stack([r * np.cos(np.radians(th)), r * np.sin(np.radians(th)), z])
    bh, bf = fh.at(pts)[0], ff.at(pts)[0]
    ok = np.isfinite(bh).all(1) & np.isfinite(bf).all(1)
    assert ok.sum() > 400 and np.median(np.linalg.norm(bh[ok] - bf[ok], axis=1)) < 1e-3


@pytest.mark.parametrize("q, poles", [(9, 8), (9, 10), (3, 10), (15, 14)])
def test_full_machines_without_sector_symmetry(q, poles):
    """No symmetric sector: a coil straddles ±180° (its end turns once ran the long way round)."""
    from torqueforge3d.afm.slices import build_slice
    from torqueforge3d.afm.surface import afm_surface_mesh

    m = build_afm(_p(N_slot=q, Zp=poles // 2))
    assert m.full
    li = m.coil_layers()[0]
    assert all(f.poly.is_valid for f in m.layers[li].faces)
    assert len(afm_surface_mesh(m).triangles)
    build_slice(m, 80.0, 10.0)


# ---------------------------------------------------------------------------------------------------- speed-ups
def test_pardiso_gives_the_direct_solution():
    """MKL Pardiso (analysed once, refactored per Newton step) and NGSolve's sparsecholesky: the same solution."""
    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.geometry import operating_currents
    from torqueforge3d.fem import pardiso

    if not pardiso.available():
        pytest.skip("MKL (pip package 'mkl') not installed")
    m = build_afm(_p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0))
    m.currents = operating_currents(m)
    mesh = build_mesh(m, h=7.0, dz_max=7.0)
    a = solve3d(m, mesh, inverse="pardiso")
    b = solve3d(m, mesh, inverse="sparsecholesky")
    assert a.info["inverse"] == "pardiso" and solve3d(m, mesh).info["inverse"] == "pardiso"  # the default
    assert a.newton_steps == b.newton_steps
    assert a.torque() == pytest.approx(b.torque(), rel=1e-7)
    assert np.allclose(a.flux_linkage(), b.flux_linkage(), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("q, zp", [(24, 10), (12, 5), (9, 4), (9, 5), (18, 8), (27, 12), (6, 2)])
def test_winding_symmetry_of_the_positions(q, zp):
    """The positions of a rotation that follow from the winding symmetry: a third for these windings (n = 36), the
    permutation reproduces the currents exactly, and positions on another grid are all solved."""
    from torqueforge3d.afm.geometry import operating_currents
    from torqueforge3d.afm.positions import position_maps, solved_positions
    from torqueforge3d.afm.study import study_angles

    p = _p(N_slot=q, Zp=zp)
    maps = position_maps(p, 36)
    assert solved_positions(maps) == list(range(12))
    angles = study_angles(p, "rotation", 36)
    i0 = {mp.source: build_afm(p, rotor_angle=float(angles[mp.source])) for mp in maps}
    for i, mp in enumerate(maps):  # i_π(a)(θ_i) = s · i_a(θ_source)
        m = build_afm(p, rotor_angle=float(angles[i]))
        src = np.array(operating_currents(i0[mp.source]))
        assert np.allclose(np.array(operating_currents(m)), mp.psi(src), atol=1e-9 * float(p["current"]))
    assert len(solved_positions(position_maps(p, 10))) == 10  # 60° el. is no multiple of 18° el.
    assert len(solved_positions(position_maps(p, 1))) == 1


def test_winding_symmetry_in_the_3d_rotation():
    """A 3D rotation with the winding symmetry: the positions from the symmetry equal separately solved ones within
    the mesh noise (every position is meshed on its own), the field turned with them."""
    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.field3d import Field3d, Machine
    from torqueforge3d.afm.geometry import operating_currents
    from torqueforge3d.afm.study import run_study

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0, mesh3d=7.0, mesh3d_quality="custom")
    r = run_study(p, "fem3d", "rotation", positions=6, field=True, mesh3d=7.0)
    assert r.info["positions_solved"] == 2 and len(r.torque) == 6 and len(r.fields3d) == 6
    i = 3  # from position 1 by the symmetry
    f = dict(r.fields3d[i])
    assert f["turn_deg"] != 0.0 and f["rotor_angle"] == pytest.approx(r.angles[i])
    m = build_afm(p, rotor_angle=float(r.angles[i]))
    m.currents = operating_currents(m)
    sol = solve3d(m, build_mesh(m, h=7.0))
    assert r.torque[i] == pytest.approx(sol.torque(), rel=0.02)
    assert np.allclose(r.psi[i], sol.flux_linkage(), atol=0.01 * np.abs(sol.flux_linkage()).max())
    turned = Field3d({k: v for k, v in f.items() if k not in ("turn_deg", "field_sign")}).with_turn(
        f["turn_deg"], f["field_sign"])
    direct = Field3d(sol.element_field())
    rng = np.random.default_rng(3)
    rr, th, z = rng.uniform(42, 68, 600), rng.uniform(1, 71, 600), rng.uniform(-10, 10, 600)
    pts = np.column_stack([rr * np.cos(np.radians(th)), rr * np.sin(np.radians(th)), z])
    b1, k1 = turned.at(pts)
    b2, k2 = direct.at(pts)
    ok = np.isfinite(b1).all(1) & np.isfinite(b2).all(1) & (k1 == k2)
    assert ok.sum() > 500
    assert np.median(np.linalg.norm(b1[ok] - b2[ok], axis=1)) < 0.02 * np.median(np.linalg.norm(b2[ok], axis=1))
    # the turned body surfaces cover the sector like the solved ones
    lo, hi = turned.theta_range
    tri = Machine(turned).surface()[0]
    th_c = np.degrees(np.arctan2(tri[..., 1].mean(1), tri[..., 0].mean(1))) % 360
    assert th_c.min() >= lo - 1e-6 and th_c.max() <= hi + 1e-6

    def area(t):
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()

    assert area(tri) == pytest.approx(area(Machine(direct).surface()[0]), rel=0.03)


def test_turned_field_pictures():
    """2.5D field pictures of positions from the winding symmetry: the picture of the source, shifted along the
    slice (anti-periodic: reversed beyond the sector boundary)."""
    from torqueforge3d.afm.field_view import _turned_segments
    from torqueforge3d.afm.study import turn_picture

    d = np.arange(1.0, 9.0, dtype=np.float32)[None, :]
    assert np.allclose(turn_picture(d, 0.25, 1, True), [[-7, -8, 1, 2, 3, 4, 5, 6]])
    assert np.allclose(turn_picture(d, 0.25, 1, False), [[7, 8, 1, 2, 3, 4, 5, 6]])
    assert np.allclose(turn_picture(d, 1.0, 1, True), -d)
    assert np.allclose(turn_picture(d, -0.125, -1, True), [[-2, -3, -4, -5, -6, -7, -8, 1]])
    assert np.allclose(turn_picture(d, 0.0625, 1, False)[0, 1:], 0.5 * (d[0, :-1] + d[0, 1:]))
    segs = np.array([[[1.0, 0.0], [3.0, 1.0]], [[8.0, 0.0], [9.0, 0.0]]], dtype=np.float32)
    out = _turned_segments(segs, 7.0, 10.0)  # the first one moves to 8 … 10 (cut at the boundary), the second wraps
    assert out[:, :, 0].min() >= 0.0 and out[:, :, 0].max() <= 10.0
    length = np.linalg.norm(out[:, 1] - out[:, 0], axis=1).sum()
    assert length == pytest.approx(np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1).sum(), rel=1e-6)


def test_hybrid_model_corrects_the_25d_study():
    """Hybrid: the 2.5D positions with the torque scaled and ψ_d, ψ_q shifted to the 3D solutions at the reference
    positions – there it reproduces the 3D values (one reference position)."""
    from torqueforge3d.afm.study import AfmStudyResult, combine_hybrid, hybrid_reference

    assert hybrid_reference(1) == [0] and hybrid_reference(5) == [0] and hybrid_reference(36) == [0, 6]
    p = _p()
    angles = np.array([0.0, 0.5, 1.0])
    ms = [build_afm(p, rotor_angle=a) for a in angles]
    psi25 = np.array([[0.08, 0.03, -0.11], [0.07, 0.04, -0.11], [0.06, 0.05, -0.11]])
    s25 = AfmStudyResult("slices", "rotation", angles, np.array([30.0, 31.0, 32.0]), psi25,
                         np.array([m.dq(x) for m, x in zip(ms, psi25, strict=True)]),
                         np.array([m.currents for m in ms]), p)
    psi3 = np.array([[0.079, 0.031, -0.109]])
    ref = AfmStudyResult("fem3d", "rotation", angles[:1], np.array([29.0]), psi3, np.array([ms[0].dq(psi3[0])]),
                         np.array([ms[0].currents]), p)
    h = combine_hybrid(s25, ref)
    assert h.solver == "hybrid" and h.info["hybrid"]["torque_factor"] == pytest.approx(29.0 / 30.0)
    assert np.allclose(h.torque, s25.torque * 29.0 / 30.0)
    assert np.allclose(h.psi_dq[0], ref.psi_dq[0], atol=1e-12)
    d = np.asarray(ref.psi_dq[0]) - np.asarray(s25.psi_dq[0])
    assert np.allclose(h.psi_dq - s25.psi_dq, d, atol=1e-12)  # the same dq offset at every position
    s = h.summary()
    assert s["hybrid_torque_factor"] == pytest.approx(29.0 / 30.0) and s["hybrid_reference"] == "0"
    nl = AfmStudyResult("slices", "no_load", angles, np.zeros(3), psi25, s25.psi_dq, np.zeros((3, 3)), p)
    ref_nl = AfmStudyResult("fem3d", "no_load", angles[:1], np.zeros(1), psi3, ref.psi_dq, np.zeros((1, 3)), p)
    k = np.hypot(*ref.psi_dq[0]) / np.hypot(*s25.psi_dq[0])
    assert combine_hybrid(nl, ref_nl).info["hybrid"]["torque_factor"] == pytest.approx(k ** 2)


@pytest.mark.parametrize("over", [{}, {"topology": "double_rotor", "stator_yoke": "yokeless"},
                                  {"topology": "double_stator", "rotor_core": "iron"}], ids=["sssr", "yokeless", "ds-iron"])
def test_tree_gauge_gives_the_same_field(over):
    """Tree gauge (no regularisation) against all edge unknowns with the regularisation: the same torque and flux
    linkage, a quarter fewer unknowns (periodic sector, half models with either mid-plane condition)."""
    from torqueforge3d.afm.fem3d import build_mesh, solve3d
    from torqueforge3d.afm.geometry import operating_currents

    m = build_afm(_p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0, **over))
    m.currents = operating_currents(m)
    mesh = build_mesh(m, h=7.0, dz_max=7.0)
    tree = solve3d(m, mesh)
    full = solve3d(m, mesh, gauge="none")
    assert tree.info["gauge"] == "tree" and full.info["gauge"] == "none"
    assert 0.6 * full.ndof < tree.ndof < 0.85 * full.ndof
    assert tree.torque() == pytest.approx(full.torque(), rel=2e-5)
    assert np.allclose(tree.flux_linkage(), full.flux_linkage(), rtol=2e-5, atol=1e-9)


def test_3d_positions_in_parallel_processes():
    """Rotor positions in parallel worker processes: the same results as one after the other; the automatic number
    of processes."""
    from torqueforge3d.afm import parallel
    from torqueforge3d.afm.study import solve_positions_3d

    p = _p(Zp=5, N_slot=12, R_o=70.0, R_i=40.0, b_s=7.0, mesh3d=8.0, mesh3d_quality="custom")
    angles = [0.0, 1.0, 2.0]
    t1, psi1, f1, _g = solve_positions_3d(p, angles, None, mesh3d=8.0, field=True, processes=1)
    info = {}
    t2, psi2, f2, _g = solve_positions_3d(p, angles, None, mesh3d=8.0, field=True, processes=2, info=info)
    assert info["processes"] == 2
    assert np.allclose(t1, t2, rtol=1e-9) and np.allclose(psi1, psi2, rtol=1e-9, atol=1e-12)
    assert len(f2) == 3 and np.allclose(f1[2]["B"].astype(float), f2[2]["B"].astype(float), atol=1e-3)
    assert parallel.workers(1, 10**5) == 1 and parallel.workers(12, 10**5, requested=2) == 2
    assert 1 <= parallel.workers(12, 10**5) <= parallel.MAX_WORKERS
    assert parallel.workers(12, 10**9) == 1  # no memory for a second process


def test_mean_flux_density_over_one_electrical_period_25d():
    """The 2.5D pictures: |B| averaged over a period (and its largest value) from the positions over half a period – the stator rows at their
    fixed grid points, the rotor rows followed in the rotor frame (a field fixed to the rotor: its own |B|, also in the
    second half period one pole pitch on); none for an incomplete range."""
    from torqueforge3d.afm.field_view import full_half_period, period_b_stats

    zp, n, nu = 4, 6, 72
    m = build_afm(_p(Zp=zp))
    sector = 360.0 if m.full else m.sector_deg
    rotor_layer = next(la for la in m.layers if la.element >= 0 and m.elements[la.element].kind == "rotor")
    stator_layer = next(la for la in m.layers if la.element >= 0 and m.elements[la.element].kind == "stator")
    z = np.array([0.5 * (rotor_layer.z0 + rotor_layer.z1), 0.5 * (stator_layer.z0 + stator_layer.z1)])
    u = (np.arange(nu) + 0.5) / nu
    angles = np.arange(n) * (180.0 / zp) / n
    data = np.zeros((n, 1, 3, 2, nu), dtype=np.float32)
    for i, a in enumerate(angles):
        th = u * sector
        data[i, 0, 0, 0] = np.cos(np.radians(zp * (th - a)))  # rotor row: a field that turns with the rotor
        data[i, 0, 0, 1] = np.cos(np.radians(zp * th - 3 * zp * a))  # stator row: a travelling wave
    fields = {"angles": angles, "data": data.astype(np.float16), "sector_deg": sector, "z": z,
              "antiperiodic": bool(m.antiperiodic and not m.full)}
    mean, peak = period_b_stats(fields, m, zp)
    assert mean.shape == peak.shape == (1, 2, nu)
    expect_rotor = np.abs(np.cos(np.radians(zp * u * sector)))
    assert np.allclose(mean[0, 0], expect_rotor, atol=0.02)  # (turned between the grid points: linear)
    assert np.allclose(peak[0, 0], expect_rotor, atol=0.02)  # a field fixed to the rotor: its |B| all the time
    stator = np.array([np.abs(np.cos(np.radians(zp * u * sector - 3 * zp * a))) for a in angles])
    assert np.allclose(mean[0, 1], stator.mean(axis=0), atol=2e-3)
    assert np.allclose(peak[0, 1], stator.max(axis=0), atol=2e-3)
    assert full_half_period(angles, zp) and not full_half_period(angles[:4], zp) and not full_half_period([0.0], zp)
    assert period_b_stats(dict(fields, angles=angles[:4], data=fields["data"][:4]), m, zp) is None


def test_mean_flux_density_over_one_electrical_period_3d():
    """The 3D fields: the stator points keep their place, the rotor points are followed (turned with the rotor) and
    take the field one pole pitch on for the second half period; mean and largest |B|."""
    from torqueforge3d.afm.field3d import period_magnitude_stats

    zp, n = 5, 6

    class Fake:
        def __init__(self, a):
            self.rotor_angle = a

        def magnitude_at(self, xyz):
            th = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
            out = np.abs(np.cos(np.radians(zp * (th - self.rotor_angle))))  # fixed to the rotor
            stat = (1.0 + np.sin(np.radians(zp * th)) ** 2) * (1.0 + 0.1 * np.cos(np.radians(3 * zp * self.rotor_angle)))
            return np.where(xyz[:, 2] > 0, stat, out)  # z > 0: a stator field pulsating with the rotor position

    fields = [Fake(10.0 + a) for a in np.arange(n) * (180.0 / zp) / n]
    th0 = np.linspace(0, 70, 15)
    pts = np.column_stack([50 * np.cos(np.radians(th0)), 50 * np.sin(np.radians(th0)), np.full(15, -1.0)])
    stator = pts * np.array([1.0, 1.0, -1.0])
    mean, peak = period_magnitude_stats(fields, np.vstack([pts, stator]),
                                        np.r_[np.ones(15, bool), np.zeros(15, bool)], 180.0 / zp)
    assert np.allclose(mean[:15], np.abs(np.cos(np.radians(zp * (th0 - 10.0)))))
    assert np.allclose(peak[:15], mean[:15])
    pulse = np.array([1.0 + 0.1 * np.cos(np.radians(3 * zp * f.rotor_angle)) for f in fields])
    base = 1.0 + np.sin(np.radians(zp * th0)) ** 2
    assert np.allclose(mean[15:], base * pulse.mean()) and np.allclose(peak[15:], base * pulse.max())


def test_line_back_emf_of_a_delta_connection_is_the_phase_voltage():
    from torqueforge3d.report3d import study_rows

    s = {"positions": 12, "emf_fundamental": 100.0, "emf_line_fundamental": 100.0 * math.sqrt(3), "speed": 1000.0}
    row = lambda conn: next(r for r in study_rows({"params": {"connection": conn, "speed": 1000.0},
                                                   "summaries": {"no_load": {"slices": s}}})
                            if r[1].startswith("Back-EMF, line-to-line"))
    assert float(row("star")[2]) == pytest.approx(173.2, abs=0.1)
    assert float(row("delta")[2]) == pytest.approx(100.0)
