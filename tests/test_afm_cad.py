"""CAD model and STEP export of the axial-flux machines (:mod:`torqueforge3d.afm.cad`), the STEP export of the radial
machines (``Model3D.write_step``)."""

import math

import pytest

pytest.importorskip("netgen.occ", reason="3D geometry kernel: uv sync --group 3d")

from netgen import occ

from torqueforge3d.afm import build_afm, cad, default_params


def _volumes(m, air):
    want = {}
    for r in cad.regions(m, air=air):
        want[r["name"]] = want.get(r["name"], 0.0) + r["polygon"].area * (r["z1"] - r["z0"])
    return want


@pytest.mark.parametrize("topology", ["sssr", "double_rotor", "double_stator", "multistack"])
def test_sector_with_air_fills_the_model_domain(topology):
    """Sector with air: one solid per face and air piece, conformal, named like the 3D mesh domains, filling the whole
    model domain (r_min … r_max, the sector angle, all layers)."""
    m = build_afm(default_params(topology))
    shape = cad.build_shape(m, air=True)
    regs = cad.regions(m, air=True)
    assert len(shape.solids) == len(regs)
    vols = cad.solid_volumes(shape)
    for name, v in _volumes(m, True).items():
        assert vols[name] == pytest.approx(v, rel=1e-3)
    z0, z1 = m.z_range
    domain = math.radians(m.sector_deg) / 2 * (m.r_max ** 2 - m.r_min ** 2) * (z1 - z0)
    assert sum(vols.values()) == pytest.approx(domain, rel=1e-4)
    # the names are those of the FEM mesh
    from torqueforge3d.afm.fem3d import build_mesh

    mesh = build_mesh(m, h=6.0, mirror=False)
    assert set(vols) == set(mesh.domains)


def test_air_pieces_apart_stay_apart():
    """The air beside a rotor yoke disc: two pieces (inside R_i and outside R_o), not one joined by a hairline along
    the sector sides."""
    m = build_afm(default_params("sssr"))
    li = next(i for i, la in enumerate(m.layers) if la.kind == "rotor_yoke")
    air = [r for r in cad.regions(m, air=True) if r["layer"] == li and r["kind"] == "air"]
    assert len(air) == 2
    radii = sorted(max(math.hypot(*xy) for xy in r["polygon"].exterior.coords) for r in air)
    assert radii[0] == pytest.approx(float(m.params["R_i"]), rel=1e-6)


def test_parts_only_and_whole_machine():
    p = default_params("double_rotor")
    m = build_afm(p, full=True)
    shape = cad.build_shape(m, air=False)
    kinds = {r["kind"] for r in cad.regions(m, air=False)}
    assert kinds == {"magnet", "riron", "siron", "tooth", "coil"}
    assert all(not s.name.startswith(("air/", "gap/")) for s in shape.solids)
    n_mag = sum(1 for s in shape.solids if s.name.startswith("magnet/"))
    assert n_mag == 2 * 2 * int(p["Zp"])  # two rotors, 2p magnets each
    n_coils = sum(1 for s in shape.solids if s.name.startswith("coil/"))
    assert n_coils == int(p["N_slot"])  # yokeless: one coil per tooth
    for name, v in _volumes(m, False).items():
        assert cad.solid_volumes(shape)[name] == pytest.approx(v, rel=1e-3)


def test_step_file_round_trip(tmp_path):
    """The STEP file keeps every solid with its name and volume; Netgen meshes it as it is (conformal)."""
    m = build_afm(default_params("sssr"))
    path = tmp_path / "sssr.step"
    cad.write_step(m, str(path), air=True)
    back = occ.OCCGeometry(str(path)).shape
    want = cad.solid_volumes(cad.build_shape(m, air=True))
    got = cad.solid_volumes(back)
    assert set(got) == set(want)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=1e-9)
    mesh = occ.OCCGeometry(back).GenerateMesh(maxh=8.0)
    assert mesh.ne > 0


def test_export_step_whole_machine(tmp_path):
    path = cad.export_step(default_params("sssr"), str(tmp_path / "m.step"), full=True, air=False)
    back = occ.OCCGeometry(path).shape
    names = [s.name for s in back.solids]
    assert sum(n.startswith("magnet/") for n in names) == 2 * int(default_params("sssr")["Zp"])


def test_manifest():
    m = build_afm(default_params("sssr"), rotor_angle=3.0)
    man = cad.manifest(m)
    assert man["sector_deg"] == pytest.approx(m.sector_deg) and man["antiperiodic"] == m.antiperiodic
    from shapely.geometry import Point

    regs = {r["name"]: r for r in cad.regions(m)}
    for s in man["solids"]:
        x, y, z = s["point_mm"]
        r = regs[s["name"]]
        assert r["z0"] < z < r["z1"]
        assert any(Point(x, y).within(q["polygon"]) for q in cad.regions(m) if q["name"] == s["name"])
        if s["kind"] == "magnet":
            assert s["magnetisation_z"] in (1, -1)
        if s["kind"] == "coil":
            c = next(c for c in m.coils if c.layer == s["layer"] and c.tooth == s["tooth"])
            assert (s["phase"], s["sign"]) == (c.phase, c.sign)
    assert {s["material"] for s in man["solids"]} == {"Air", "Coil", "Magnet", "Rotor iron", "Stator iron"}


# ------------------------------------------------------------------------------------------------ radial machines
def test_radial_step_variants(tmp_path):
    from torqueforge.api import Model
    from torqueforge3d import build_model3d

    fm = Model("spmsm").femm_model()
    m3 = build_model3d(fm, rotor_length=fm.depth_mm + 10.0)
    n_sec = round(360.0 / fm.symmetry.angle_deg)
    parts = [r for r in m3.regions if r.active and r.material != "Air" and r.part != "gap"]
    for air, full, n_solids, vol in ((True, False, len(m3.regions), m3.layout.volume),
                                     (False, False, len(parts), sum(r.volume for r in parts)),
                                     (False, True, n_sec * len(parts), n_sec * sum(r.volume for r in parts))):
        path = m3.write_step(str(tmp_path / f"r_{air}_{full}.step"), air=air, full=full)
        back = occ.OCCGeometry(path).shape
        assert len(back.solids) == n_solids
        assert sum(s.mass for s in back.solids) == pytest.approx(vol, rel=1e-3)
        if full:
            assert any(s.name.endswith(f"/s{n_sec - 1}") for s in back.solids)


