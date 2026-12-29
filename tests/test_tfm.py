"""Transverse-flux machines (torqueforge3d.tfm): geometry, 3D model, studies.

Validation: a θ-invariant machine must give the axisymmetric 2D solution (the TFM analogue of the 2.5D equivalence);
the half model (mirror symmetry) the whole model; the Maxwell torque the energy balance ∮ i dψ = ∮ T dθ.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from torqueforge3d.tfm.geometry import COIL, MAGNET, SIRON, build_tfm, masses
from torqueforge3d.tfm.params import TEMPLATES, check, coil_area, current_density, default_params, template

ngs = pytest.importorskip("ngsolve")

COARSE = {"h": 1.2, "dr_max": 1.5, "gap_layers": 1}


@pytest.mark.parametrize("key", [k for k, _ in TEMPLATES])
def test_templates_build(key):
    p = template(key)
    assert check(p) == []
    m = build_tfm(p)
    assert abs(current_density(p) - 10.0) < 1e-6
    kinds = {f.kind for la in m.layers for f in la.faces}
    assert {SIRON, COIL, MAGNET} <= kinds
    # radii fill d_i … d_o = 180 mm as in Table II
    assert abs(m.layers[-1].r0 - 90.0) < 1e-6
    ms = masses(p)
    assert 0.1 < ms["magnet"] < 0.4 and ms["total"] > 1.0
    # faces of a layer do not overlap
    for la in m.layers:
        polys = [f.poly for f in la.faces]
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                assert polys[i].intersection(polys[j]).area < 1e-9


@pytest.mark.parametrize("core,side", [("ui", "inner"), ("u", "outer"), ("cp", "inner"), ("cp", "outer")])
def test_defaults_build(core, side):
    p = default_params(core, side)
    assert check(p) == []
    m = build_tfm(p)
    assert m.half and m.glide == (core == "cp")  # UI, U: mirror; CP: glide symmetry
    assert coil_area(p) > 0


def test_checks():
    p = default_params("u")
    p["rotor_split"] = 2.0
    assert any("one piece" in e for e in check(p))
    p = default_params("cp")
    p["l_claw"] = p["L_ph"]
    assert check(p)


def test_magnets_move_and_wrap():
    p = default_params("ui")
    for th in (0.0, 37.0, 180.0, 359.0):
        m = build_tfm(p, theta_el=th, half=False)
        mags = [f for la in m.layers for f in la.faces if f.kind == MAGNET]
        area = sum(f.poly.area for f in mags)
        # two rows, 2 magnets of α_m τ per pole pair each – whatever the position
        assert area == pytest.approx(2 * 2 * p["alpha_m"] * m.tau * p["l_m"], rel=1e-9)
        assert all(m.u0 - 1e-9 <= f.poly.bounds[0] and f.poly.bounds[2] <= m.u1 + 1e-9 for f in mags)


def test_axisymmetric_equivalence():
    """θ-invariant rings: 3D (prisms along r) = axisymmetric 2D, linear and nonlinear, with coil current."""
    from torqueforge3d.tfm.axisym import ring_model, solve_axisym
    from torqueforge3d.tfm.fem3d import build_mesh, solve3d

    p = template("is_ui")
    p["core_shape"] = "wedge"
    m = ring_model(p, half=True)
    mesh = build_mesh(m, h=0.8, dr_max=0.8)
    for nonlinear, i in ((False, 10.0), (True, 10.0)):
        ref = solve_axisym(m, i, nonlinear=nonlinear, h=0.4)["psi"]
        sol = solve3d(m, mesh, current=i, nonlinear=nonlinear)
        assert sol.flux_linkage() == pytest.approx(ref, rel=4e-3)
        assert abs(sol.torque()) < 0.02


def test_half_equals_whole():
    from torqueforge3d.tfm.fem3d import solve_position

    p = template("is_ui")
    a = solve_position(p, 60.0, 10.0, half=True, **COARSE)
    b = solve_position(p, 60.0, 10.0, half=False, **COARSE)
    assert a.model.half and not b.model.half
    assert abs(b.flux_linkage()) > 0.02
    assert a.flux_linkage() == pytest.approx(b.flux_linkage(), rel=3e-3)  # (two different 2D meshes)
    assert a.torque() == pytest.approx(b.torque(), rel=1e-2)


@pytest.mark.parametrize("key", ["is_ui", "os_ui", "is_cp", "os_cp"])
def test_d_axis_and_half_period(key):
    """ψ₀ is maximal and positive at θ = 0 (the d-axis); ψ₀(θ + 180°) = −ψ₀(θ) (the magnets reversed)."""
    from torqueforge3d.tfm.fem3d import solve_position

    p = template(key)
    s0 = solve_position(p, 0.0, 0.0, **COARSE).flux_linkage()
    s90 = solve_position(p, 90.0, 0.0, **COARSE).flux_linkage()
    s180 = solve_position(p, 180.0, 0.0, **COARSE).flux_linkage()
    assert s0 > 0
    assert abs(s90) < 0.03 * s0
    assert s180 == pytest.approx(-s0, rel=1e-2)


def test_positive_torque_and_energy_balance():
    from torqueforge3d.tfm.study import run_rotation

    p = template("is_ui")
    res = run_rotation(p, positions=6, h=1.0, dr_max=1.2, gap_layers=2)
    assert res.torque.mean() > 0
    # three-phase torque: period 60° el. (one sixth of the electrical period)
    assert np.allclose(res.torque, np.roll(res.torque, len(res.torque) // 6), rtol=1e-12)
    w_el, w_mech = res.energy_balance()
    assert w_mech == pytest.approx(w_el, rel=0.08)  # trapezoidal sums over 12 positions per period
    m = res.metrics()
    assert 0 < m["power_factor"] <= 1
    assert m["i_d"] == pytest.approx(0.0, abs=1e-9) and m["i_q"] == pytest.approx(p["current"])
    assert math.isfinite(m["efficiency_pct"])


@pytest.mark.parametrize("key", [k for k, _ in TEMPLATES])
def test_surface_mesh(key):
    """3D view: the bodies of a pole pair, a phase ring and the machine (three rings) as triangles."""
    from torqueforge3d.tfm.surface import EXTENTS, tfm_surface_mesh

    m = build_tfm(template(key), theta_el=0.0, half=False)
    sizes = {}
    for ext, _label in EXTENTS:
        s = tfm_surface_mesh(m, ext)
        assert len(s.triangles) == len(s.colors) == len(s.unit) > 0
        assert np.all(np.isfinite(s.triangles))
        sizes[ext] = len(s.triangles)
        r = np.hypot(s.triangles[..., 0], s.triangles[..., 1])
        assert r.min() >= m.r_min - 1e-6 and r.max() <= m.r_max + 1e-6
    assert sizes["machine"] == 3 * sizes["phase"]


@pytest.mark.parametrize("core", ["ui", "u", "cp", "td", "z", "e"])
@pytest.mark.parametrize("side", ["inner", "outer"])
def test_exploded_view_without_collisions(core, side):
    """Exploded view: no part passes through another – the phase rings apart with room for their rotors, the coil
    stays, the cores leave it radially (I-cores towards the gap), the claw-pole halves axially."""
    from torqueforge3d.surface import explode_collisions
    from torqueforge3d.tfm.surface import tfm_surface_mesh

    for rotor in ("sm", "fc"):
        p = default_params(core, side)
        p.update(p=8, rotor_type=rotor)
        m = build_tfm(p, half=False)
        for ext in ("pole_pair", "machine"):
            s = tfm_surface_mesh(m, ext)
            assert explode_collisions(s, steps=41) == [], (rotor, ext)
            off = s.extent_at(1.0)
            assert off[1][2] - off[0][2] > s.extent[1][2] - s.extent[0][2]  # (it does explode)


def test_worker_static_job():
    """The GUI job of one rotor position (run in the 3D process): the three phases at θ, θ − 120°, θ − 240° – the same
    as the rotation at that position (superposition), with the gap field and the 3D field of phase A."""
    from torqueforge3d.tfm.study import run_rotation
    from torqueforge3d.tfm.worker import run_job

    p = template("is_cp") | {"mesh3d_quality": "coarse", "theta_el": 60.0}
    out = run_job({"kind": "static", "params": p, "field": True})
    assert out["torque_nm"] > 0 and abs(out["psi_abc"][0]) > 1e-3 and len(out["fields3d"]) == 1
    assert len(out["gap"]["b_r"]) == len(out["gap"]["angle_el"]) > 10
    r = run_rotation(p, positions=3, psi_pm=False)  # positions 0°, 60°, 120° (and 180° … by symmetry)
    j = int(np.argmin(np.abs(r.theta - 60.0)))
    assert out["torque_nm"] == pytest.approx(r.torque[j], rel=1e-6)
    assert np.allclose(out["psi_abc"], r.psi_abc[:, j], rtol=1e-6, atol=1e-9)


def test_field3d_cuts_and_surface():
    """3D field view: the body surfaces and the three cuts of a solved position; B_r on the cylinder in the middle of
    the air gap agrees with the air-gap field evaluated directly in the solution (corner averaging only)."""
    from torqueforge3d.afm.field3d import components
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.field3d import TfmField3d

    p = template("is_ui") | {"mesh3d_quality": "coarse"}
    sol = solve_position(p, 60.0, -p["current"] * math.sin(math.radians(60)))
    zr = -5.0
    gap = sol.gap_field(z=zr)
    f = TfmField3d(sol.element_field())
    tri, b, seg = f.surface()
    assert len(tri) > 1000 and np.isfinite(b).all() and len(seg)
    tri_w, _b, _s = f.surface(whole=True)
    assert len(tri_w) == len(tri) * f.repeats  # (mirror image included in both)
    for key, value in (("z", zr), ("theta", 1.0), ("r", sol.model.r_g)):
        c = f.cut(key, value)
        assert len(c.xyz) > 100 and np.isfinite(c.b).all() and len(c.mesh)
    c = f.cut("r", sol.model.r_g)
    cen = c.xyz.mean(axis=1)
    sel = np.abs(cen[:, 2] - zr) < 0.6
    br = components(c.b.mean(axis=1), cen)["br"][sel]
    ang = np.degrees(np.arctan2(cen[sel, 1], cen[sel, 0])) * sol.model.pole_pairs
    ref = np.interp(ang, gap["angle_el"], gap["b_r"])
    assert np.sqrt(np.mean((br - ref) ** 2)) < 0.3 * np.sqrt(np.mean(ref ** 2))
    pts, bb, _kind = f.arrows("theta", 1.0, n=12)
    assert len(pts) > 20 and np.isfinite(bb).all()


@pytest.mark.parametrize("key", [k for k, _ in TEMPLATES])
def test_dimensions(key):
    """Dimension overlay: every geometry input of the core draws something in one of the four pictures."""
    from torqueforge3d.tfm.dimensions import dims
    from torqueforge3d.tfm.params import ROTOR_PARAMS, STATOR_PARAMS

    p = template(key)
    m = build_tfm(p, theta_el=0.0, half=False)
    keys = ["g", "D_g", "L_ph", "phase_gap", "h_m", "h_ry", "l_m", "alpha_m", "p", "group:magnets", "turns_per_coil"]
    keys += [q.key for q in STATOR_PARAMS + ROTOR_PARAMS if q.visible is None or q.visible(p)]
    missing = [k for k in keys if not any(dims(m, v, k) for v in "ABWSM")]
    assert not missing, missing


@pytest.mark.parametrize("key", [k for k, _ in TEMPLATES])
def test_components(key):
    """Components of the 3D views: every face belongs to one; hiding one removes exactly its bodies."""
    from torqueforge3d.tfm.components import component_of, components
    from torqueforge3d.tfm.surface import tfm_surface_mesh

    m = build_tfm(template(key), theta_el=0.0, half=False)
    comps = components(m)
    keys = {c.key for c in comps}
    assert {"coil", "rotor_iron"} <= keys and all(c.kind in ("rotor_iron", "magnets", "stator_iron", "coils")
                                                   for c in comps)
    for la in m.layers:
        for f in la.faces:
            assert component_of(m, f) in keys
    full = len(tfm_surface_mesh(m).triangles)
    for c in comps:
        n = len(tfm_surface_mesh(m, hidden={c.key}).triangles)
        assert 0 < n < full, c.key


def test_field_components_mirror():
    """Hidden components in the 3D field of a half model: the magnet row +z of the solved half is the row −z of the
    mirrored half."""
    from torqueforge3d.tfm.components import domain_visibility
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.field3d import TfmField3d

    p = template("is_ui") | {"mesh3d_quality": "coarse"}
    sol = solve_position(p, 30.0, 0.0)
    assert sol.model.half
    f = TfmField3d(sol.element_field())
    up, low = domain_visibility(sol.model, f.domains, {"magnets_pz"})
    mag = np.array([False] + [d.startswith("magnet") for d in f.domains])
    assert not up[mag].any() and low[mag].all()  # the solved half (z ≥ 0) holds the row +z
    solid = f.solid_domains()
    tri, _b, _s = f.surface(shown=(up & solid, low & solid))
    tri_all, _b, _s = f.surface()
    assert 0 < len(tri) < len(tri_all)
    assert (tri.mean(axis=1)[:, 2] < 0).sum() > (tri.mean(axis=1)[:, 2] > 0).sum()  # the +z row is gone


# ---------------------------------------------------------------------------------------------------- radial profiles
def _prism_volume(mesh, m, kinds) -> float:
    """Volume [mm³] of the prisms of the face kinds ``kinds`` in the 3D mesh (one sector, the solved part)."""
    nodes = np.stack([np.asarray(mesh.levels)[:, None] * np.cos(mesh.u_levels / m.r_g),
                      np.asarray(mesh.levels)[:, None] * np.sin(mesh.u_levels / m.r_g), mesh.z_levels], axis=-1)
    nt, n2 = len(mesh.overlay.tris), len(mesh.overlay.pts)
    vol = 0.0
    for k in range(len(mesh.levels) - 1):
        li = int(mesh.owner[k])
        e = mesh.overlay.entity[li]
        sel = np.flatnonzero([e[t] >= 0 and m.layers[li].faces[e[t]].kind in kinds for t in range(nt)])
        if not len(sel):
            continue
        tri = mesh.overlay.tris[sel]
        p = nodes.reshape(-1, 3)
        a, b, c = (p[tri[:, i] + k * n2] for i in range(3))
        d, e2, f2 = (p[tri[:, i] + (k + 1) * n2] for i in range(3))
        # prism = 3 tetrahedra
        for q in ((a, b, c, d), (b, c, d, e2), (c, d, e2, f2)):
            vol += np.abs(np.einsum("ij,ij->i", np.cross(q[1] - q[0], q[2] - q[0]), q[3] - q[0])).sum() / 6
    return float(vol)


def test_exact_profiles_in_the_mesh():
    """Tapered pole tips, a chamfered back and a chamfered I-core are exact (no steps) where the free gap allows: the
    mesh points of the edges sit on the profiles on every level, the stator iron volume of the mesh equals the exact
    volume of the faces (geometry.face_volume) – and the plain stepped approximation is noticeably different."""
    from torqueforge3d.tfm.fem3d import build_mesh
    from torqueforge3d.tfm.geometry import SIRON, face_volume

    p = default_params("u") | {"b_tip": 7.0, "h_tip": 1.0, "c_back": 3.0, "c_back_r": 2.0, "core_shape": "wedge"}
    m = build_tfm(p, half=False)
    assert not m.info["stepped"] and {t.name for t in m.tracks} == {"pole tip", "back chamfer"}
    mesh = build_mesh(m, h=1.0, dr_max=1.0, gap_layers=1)
    exact = sum(face_volume(m, li, f) for li, la in enumerate(m.layers) for f in la.faces if f.kind == SIRON)
    assert _prism_volume(mesh, m, {SIRON}) == pytest.approx(exact, rel=2e-3)  # (chords of the arcs)
    # the U-core flank at mid-taper: z = L/2 − b(d) exactly
    hp, L = p["h_pole"], p["L_ph"]
    r_s = build_tfm(p).layers[m.gap_layer() - 1].r1  # stator surface (inner stator)
    k = int(np.argmin(np.abs(mesh.levels - (r_s - 3.0))))
    d = r_s - mesh.levels[k]
    b = 7.0 + (p["b_leg"] - 7.0) * (d - 1.0) / (hp - 1.0)
    tip = next(t for t in m.tracks if t.name == "pole tip" and t.ref > 0)
    on = np.abs(mesh.overlay.pts[:, 1] - tip.ref) < 1e-6
    on &= np.abs(mesh.overlay.pts[:, 0]) < 0.4 * p["alpha_U"] * m.tau
    assert on.any() and np.allclose(mesh.z_levels[k][on], L / 2 - b, atol=1e-9)
    # mass with the exact chamfers below the one without
    m0 = masses(default_params("u") | {"core_shape": "wedge"})
    assert masses(p)["stator"] < m0["stator"]


def test_steep_chamfer_steps():
    """An I-core chamfer moving its end far more than the gap to the U-core is stepped (an exact flank would shear the
    air between the cores into slivers); the steps keep the volume of the exact chamfer."""
    from torqueforge3d.tfm.geometry import face_volume

    p = template("is_ui")
    m = build_tfm(p, half=False)
    assert m.info["stepped"] == ["I-core chamfer"]
    li = p["L_ph"]
    lt = p["L_I_top"]
    hp = p["h_pole"]
    vol = sum(face_volume(m, i, f) for i, la in enumerate(m.layers) for f in la.faces if f.name == "I-core")
    ref = p["alpha_I"] * m.tau * (li + lt) / 2 * hp  # trapezoid in r-z × the width in mm (parallel-sided)
    assert vol == pytest.approx(ref, rel=1e-9)  # (each step at the mean of its part of the flank)


def test_cutout_shapes():
    """Claw-pole side-wall cut-out: the arch is exact in the mesh (the wall edges on the polygonal semi-ellipse); the
    wall mass falls with the cut-out; a rectangle of depth α_cut = 0 is as wide as the space between the claw roots."""
    from torqueforge3d.tfm.fem3d import build_mesh
    from torqueforge3d.tfm.params import cutout

    p = default_params("cp")
    base = masses(p)["stator"]
    out = {}
    for shape in ("rect", "trapezoid", "arch"):
        q = p | {"cut_shape": shape, "h_cut": 5.0, "alpha_cut": 0.8, "alpha_cut_top": 0.3}
        m = build_tfm(q)
        mesh = build_mesh(m, h=1.0, dr_max=1.0, gap_layers=1)
        out[shape] = masses(q)["stator"]
        assert out[shape] < base
        if shape == "arch":
            tr = next(t for t in m.tracks if t.zone == "W+" and t.ref > 0)
            on = (np.abs(mesh.overlay.pts[:, 0] - tr.ref) < 1e-6) & (mesh.overlay.pts[:, 1] > p["L_ph"] / 2 - 2.0)
            for k, r in enumerate(mesh.levels):
                if tr.profile[0][0] - 1e-9 <= r <= tr.profile[-1][0] + 1e-9:
                    assert np.allclose(mesh.u_levels[k][on], tr.pos(r, m.r_g), atol=1e-9)
    assert out["rect"] < out["arch"] < base  # (the arch removes less than the rectangle of the same width)
    assert cutout(p | {"cut_shape": "rect", "h_cut": 2.0, "alpha_cut": 0.0})["w0"] == pytest.approx(1 - p["alpha_root"] / 2)


def test_glide_half_equals_whole():
    """Claw pole: the half model with the glide symmetry (the mid-plane halves periodic partners) gives the flux
    linkage and the torque of the whole model (two different 2D meshes) with half the unknowns."""
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.field3d import TfmField3d

    p = template("os_cp") | {"cut_shape": "arch", "h_cut": 3.0}
    kw = {"h": 1.0, "dr_max": 1.2, "gap_layers": 2}  # (one prism layer across the gap: the torque too noisy)
    a = solve_position(p, 40.0, 8.0, half=True, **kw)
    b = solve_position(p, 40.0, 8.0, half=False, **kw)
    assert a.model.glide and not b.model.half and a.ndof < 0.6 * b.ndof
    assert a.flux_linkage() == pytest.approx(b.flux_linkage(), rel=1e-3)
    assert a.torque() == pytest.approx(b.torque(), rel=0.03)
    g = a.gap_field(z=-2.0)
    gb = b.gap_field(z=-2.0)
    assert np.sqrt(np.mean((g["b_r"] - gb["b_r"]) ** 2)) < 0.1 * np.sqrt(np.mean(gb["b_r"] ** 2))
    f = TfmField3d(a.element_field())
    assert f.glide > 0
    tri, b3, _s = f.surface()
    assert len(tri) and np.isfinite(b3).all()
    for key, value in (("z", -3.0), ("theta", 1.0), ("r", a.model.r_g)):
        c = f.cut(key, value)
        assert len(c.xyz) > 50 and np.isfinite(c.b).all()
        if key == "theta":
            z = c.xyz[..., 2]
            assert z.min() < -5 and z.max() > 5  # both halves of the half-plane


@pytest.mark.parametrize("core,rotor", [("z", "sm"), ("z", "fc"), ("ui", "fc"), ("cp", "fc"), ("e", "sm"), ("td", "sm"),
                                        ("td", "fc")])
def test_catalogue_topologies(core, rotor):
    """Z-core and flux-concentrating rotor: the model, its components, the dimension overlay and the 3D bodies; the
    d-axis at θ = 0 (ψ₀ > 0, zero at 90°)."""
    from torqueforge3d.tfm.components import component_of, components
    from torqueforge3d.tfm.dimensions import dims
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.params import ROTOR_PARAMS, STATOR_PARAMS
    from torqueforge3d.tfm.surface import tfm_surface_mesh

    p = default_params(core, "inner") | {"rotor_type": rotor}
    assert check(p) == []
    m = build_tfm(p, theta_el=17.0, half=False)
    keys = {c.key for c in components(m)}
    assert all(component_of(m, f) in keys for la in m.layers for f in la.faces)
    if rotor == "fc":
        assert "pole_pieces" in keys and {f.mag for la in m.layers for f in la.faces if f.kind == MAGNET} == {2, -2}
    assert len(tfm_surface_mesh(m).triangles) > 100
    vis = [q.key for q in STATOR_PARAMS + ROTOR_PARAMS if q.visible is None or q.visible(p)]
    assert not [k for k in vis if not any(dims(m, v, k) for v in "ABWSM")]
    s0 = solve_position(p, 0.0, 0.0, **COARSE).flux_linkage()
    s90 = solve_position(p, 90.0, 0.0, **COARSE).flux_linkage()
    assert s0 > 0 and abs(s90) < 0.03 * s0


def test_e_core_antisymmetric_half():
    """E-core: two coils with opposite currents in series, the outer magnet rows of one polarity and the middle row
    reversed – odd under the mirror: the half model with n × A = 0 on the mid-plane equals the whole model; two coils
    in the phase resistance."""
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.params import coil_area
    from torqueforge3d.tfm.study import phase_resistance

    p = default_params("e", "outer")
    kw = {"h": 1.0, "dr_max": 1.2, "gap_layers": 2}
    a = solve_position(p, 60.0, 8.0, half=True, **kw)
    b = solve_position(p, 60.0, 8.0, half=False, **kw)
    assert a.model.antisymmetric and a.ndof < 0.6 * b.ndof
    assert a.flux_linkage() == pytest.approx(b.flux_linkage(), rel=1e-3)
    assert a.torque() == pytest.approx(b.torque(), rel=0.05)
    one = phase_resistance(p | {"core": "u", "b_leg": 0.5 * (p["L_ph"] - coil_area(p) / (p["h_win"] - 2 * p["coil_clear"])
                                                             ) - p["coil_clear"]})
    assert phase_resistance(p) == pytest.approx(2 * one, rel=1e-6)


def test_open_circuit_mirror():
    """Open circuit: only θ = 0 … 90° solved, the rest the mirror image (T₀(180° − θ) = −T₀(θ), ψ₀ likewise) – the
    same curves as all positions solved (to the mesh noise of the different 2D meshes); the mirrored 3D fields work in
    the field view."""
    from torqueforge3d.tfm.field3d import TfmField3d
    from torqueforge3d.tfm.study import run_rotation

    p = template("os_ui") | {"mesh3d_quality": "coarse", "processes3d": 1}
    a = run_rotation(p, current=0.0, positions=6, psi_pm=False, field=True)
    b = run_rotation(p | {"open_circuit_mirror": False}, current=0.0, positions=6, psi_pm=False)
    assert a.info["solved_positions"] == 4 and b.info.get("solved_positions") == 6
    assert np.allclose(a.psi1[:6], b.psi1[:6], rtol=0.02, atol=1e-4)
    assert np.max(np.abs(a.torque1 - b.torque1)) < 0.3 * np.max(np.abs(b.torque1)) + 0.05
    assert a.torque1[5] == pytest.approx(-a.torque1[1]) and a.psi1[4] == pytest.approx(-a.psi1[2])
    f = TfmField3d(a.fields3d[5])
    tri, bb, _s = f.surface()
    assert len(tri) and np.isfinite(bb).all() and len(f.cut("theta", 1.0).xyz)
    # |B| at points (the mean over a period): exact at the prism centres, also of a mirrored position, the same in
    # the next pole pair and in the mirror half
    from torqueforge3d.afm.field3d import _rot2

    for g in (TfmField3d(a.fields3d[0]), f):
        c = g.prism_centres()
        got = g.magnitude_at(c)
        assert np.allclose(got, np.linalg.norm(g.prism_values()[1], axis=1), atol=2e-3)
        q = c.copy()
        q[:, :2] = _rot2(q[:, :2], g.sector_deg)
        assert np.allclose(g.magnitude_at(q), got, atol=1e-9)
        if g.mirror:
            q = c * np.array([1.0, 1.0, -1.0])
            q[:, :2] = _rot2(q[:, :2], g.glide)
            assert np.allclose(g.magnitude_at(q), got, atol=1e-9)


@pytest.mark.parametrize("side", ["inner", "outer"])
def test_toothed_discs(side):
    """Toothed discs: teeth of width α_t·τ and the disc thickness at the air gap, the second disc turned by τ; the slot
    bottom (rectangle / trapezoid / round) of the given depth, the round one by default a semicircle; the iron mass
    follows the area the slot bottom takes away; the glide half model equals the whole model."""
    from torqueforge3d.tfm.dimensions import dims
    from torqueforge3d.tfm.fem3d import solve_position
    from torqueforge3d.tfm.geometry import glide, symmetric
    from torqueforge3d.tfm.params import ROTOR_PARAMS, STATOR_PARAMS, cutout, pole_pitch

    p = default_params("td", side)
    tau = pole_pitch(p)
    assert check(p) == [] and symmetric(p) and glide(p) and p["l_m"] == p["L_ph"]
    m = build_tfm(p, theta_el=0.0, half=False)
    st = m.layers[m.gap_layer() + (-1 if side == "inner" else 1)]
    teeth = {}
    for f in st.faces:
        if f.kind == SIRON:
            teeth.setdefault(f.name, []).append(f.poly)
    assert set(teeth) == {"tooth +z", "tooth −z"} and len(teeth["tooth +z"]) == 1
    u0, z0, u1, z1 = teeth["tooth +z"][0].bounds
    assert abs(u1 - u0 - p["alpha_t"] * tau) < 1e-9 and abs(z1 - z0 - p["t_disc"]) < 1e-9 and abs(u0 + u1) < 1e-9
    area = lambda name: sum(q.area for q in teeth[name])
    assert abs(area("tooth −z") - area("tooth +z")) < 1e-9  # (−z: split at the sector sides)
    cut = cutout(p)
    assert cut["shape"] == "arch" and abs(cut["h"] - (1 - p["alpha_t"] / 2) * tau) < 1e-9  # a semicircle
    mass = {}
    for shape in ("rect", "trapezoid", "arch"):
        q = p | {"slot_shape": shape, "h_slot": 3.0}
        assert check(q) == []
        mass[shape] = masses(q)["stator"]
        mb = build_tfm(q, theta_el=0.0, half=False)
        vis = [k.key for k in STATOR_PARAMS + ROTOR_PARAMS if k.visible is None or k.visible(q)]
        assert not [k for k in vis if not any(dims(mb, v, k) for v in "ABWSM")]
    # the same depth: the rectangle takes the full slot width away, the round bottom less, the trapezoid least
    assert masses(p | {"slot_shape": "rect"})["stator"] > mass["trapezoid"] > mass["arch"] > mass["rect"]
    assert check(p | {"h_slot": p["h_win"] + 1.0}) and check(p | {"alpha_t": 1.99}) and check(p | {"t_disc": 16.0})
    q = p | {"mesh3d_quality": "coarse"}
    half, whole = (solve_position(q | {"axial_symmetry": a}, 40.0, -p["current"]) for a in (True, False))
    assert half.model.half and not whole.model.half
    assert abs(half.flux_linkage() / whole.flux_linkage() - 1) < 0.01
    assert abs(half.torque() / whole.torque() - 1) < 0.08  # (two different coarse meshes)
