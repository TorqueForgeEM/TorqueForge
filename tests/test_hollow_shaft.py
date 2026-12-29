"""Hollow shaft: the bore r_bore of the shaft is air – geometry, validation, FEMM model (an air
region with its own label), mechanics (a ring with a free inner surface, against Lamé), 3D model, DXF / JSON export,
project file and scripting API. r_bore = 0 (the default) is the solid shaft of earlier versions, unchanged."""

import json
import math
import os

import numpy as np
import pytest
import shapely

from tests.test_mechanics_joints import HUB, SHAFT, W, _bore_hoop, _mm, _ring_hoop, _rings
from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.mechanics import build_mech_model, solve_mech_model
from torqueforge.geometry import MACHINE_TYPES
from torqueforge.geometry.catalog import default_params
from torqueforge.geometry.machine import generate_machine
from torqueforge.geometry.rotors.shaft import SHAFT_BORE_KEY, SHAFT_MIN_WALL
from torqueforge.naming import NAMES

STEEL = "1010 Steel (hot rolled)"


def _model(type_id="ipmsm_v", r_bore=12.0, shaft="Air", extent=None) -> Model:
    m = Model(type_id)
    m.set("shaft_bore_radius", r_bore)
    m.set("shaft_material", shaft)
    if extent:
        m._inp["femm"]["extent"] = extent
    return m


# ---------------------------------------------------------------------------------------------- the input
def test_one_bore_input_after_the_shaft_radius_of_every_rotor_with_a_shaft():
    for tid, mt in MACHINE_TYPES.items():
        keys = [p.key for p in mt.rotor_params]
        if mt.arrangement == "outer":  # an outer rotor has no shaft (the stator is inside)
            assert SHAFT_BORE_KEY not in keys, tid
            continue
        assert keys.count(SHAFT_BORE_KEY) == 1, tid  # (HESM types derive from an EESM: not twice)
        assert keys.index(SHAFT_BORE_KEY) == keys.index("r_in") + 1, tid
        p = next(p for p in mt.rotor_params if p.key == SHAFT_BORE_KEY)
        assert p.default == 0.0 and p.minimum == 0.0
        assert ("Inner Rotor › " in p.label) == (mt.arrangement == "double")
    assert NAMES[SHAFT_BORE_KEY] == "shaft_bore_radius"
    with open(os.path.join(os.path.dirname(__file__), "..", "docs", "scripting", "reference.md"),
              encoding="utf-8") as fh:
        ref = fh.read()
    assert "`shaft_bore_radius`" in ref


@pytest.mark.parametrize("type_id", ["ipmsm_v", "spmsm", "eesm", "synrm", "hesm_v", "eesm_non_salient",
                                     "double_ipmsm_v", "double_spmsm"])
@pytest.mark.parametrize("full", [False, True])
def test_shaft_is_a_ring_and_the_bore_is_air(type_id, full):
    p = default_params(type_id)
    solid = generate_machine(type_id, p, full_machine=full, num_poles=2)
    r_b = 10.0
    m = generate_machine(type_id, p | {SHAFT_BORE_KEY: r_b}, full_machine=full, num_poles=2)
    assert m.valid and "bore" not in solid.rotor
    span = 2 * math.pi if full else 2 * math.pi / p["Zp"]
    assert m.rotor["bore"].area == pytest.approx(span / 2 * r_b**2, rel=1e-4)
    assert m.rotor["shaft"].area == pytest.approx(solid.rotor["shaft"].area - m.rotor["bore"].area, rel=1e-9)
    assert m.rotor["shaft"].intersection(m.rotor["bore"]).area < 1e-9
    assert m.rotor["iron"].equals(solid.rotor["iron"])  # the rest of the rotor is unchanged
    assert m.rotor["bore"].contains(shapely.Point(m.rotor_para["region_points"]["bore"]))
    assert m.rotor["shaft"].contains(shapely.Point(m.rotor_para["region_points"]["shaft"]))


def test_bore_is_validated_with_a_named_error():
    p = default_params("ipmsm_v")
    r_in = p["r_in"]
    generate_machine("ipmsm_v", p | {SHAFT_BORE_KEY: r_in - SHAFT_MIN_WALL})  # the thinnest wall allowed
    for bad in (r_in - 0.5 * SHAFT_MIN_WALL, r_in + 5.0):
        with pytest.raises(ValueError, match=r"Shaft bore radius r_bore = .* at most the shaft radius r_in"):
            generate_machine("ipmsm_v", p | {SHAFT_BORE_KEY: bad})
    with pytest.raises(ValueError, match="must not be negative"):
        generate_machine("ipmsm_v", p | {SHAFT_BORE_KEY: -1.0})
    with pytest.raises(ValueError, match="below the minimum 0"):
        Model("ipmsm_v").set("shaft_bore_radius", -1.0)
    with pytest.raises(KeyError):
        Model("outer_ipmsm_v").set("shaft_bore_radius", 5.0)


# ---------------------------------------------------------------------------------------------- bore 0: unchanged
@pytest.mark.parametrize("type_id", ["ipmsm_v", "spmsm", "eesm", "double_spmsm"])
def test_bore_zero_is_the_solid_shaft_of_earlier_versions(type_id):
    """r_bore = 0 gives the same machine, FEMM model, mechanical model and result fingerprint as inputs without the
    key (projects and scripts of earlier versions): their results stay current."""
    new = Model(type_id)
    assert new.get("shaft_bore_radius") == 0.0
    old = Model(type_id)
    del old._inp["rotor"][SHAFT_BORE_KEY]
    assert core.signature_of(new._inp) == core.signature_of(old._inp)
    assert repr(new.femm_model().__dict__) == repr(old.femm_model().__dict__)
    values = core.material_values(new._inp) | {"mech_mesh": "coarse", "shaft": STEEL}
    mm_new = build_mech_model(type_id, core.params(new._inp), values)
    mm_old = build_mech_model(type_id, core.params(old._inp), values)
    assert repr(mm_new.sketch.__dict__) == repr(mm_old.sketch.__dict__)
    a, b = new.machine(full=True), old.machine(full=True)
    assert a.rotor.keys() == b.rotor.keys() and all(a.rotor[k].equals(b.rotor[k]) for k in a.rotor)
    # a bore changes the fingerprint (all results: it changes the model when the shaft is magnetic, and the mechanics)
    new.set("shaft_bore_radius", 5.0)
    assert core.signature_of(new._inp) != core.signature_of(old._inp)


# ---------------------------------------------------------------------------------------------- FEMM model
@pytest.mark.parametrize("type_id", ["ipmsm_v", "spmsm", "double_ipmsm_v"])
@pytest.mark.parametrize("shaft", ["Air", STEEL])
@pytest.mark.parametrize("extent", [None, "full"])
def test_femm_model_has_the_bore_as_an_air_region_with_its_own_label(type_id, shaft, extent):
    from torqueforge3d.layout import regions_2d

    r_b = 12.0
    fm = _model(type_id, r_b, shaft, extent).femm_model()
    assert fm.materials["Shaft"] == {"library": shaft}
    r_in = default_params(type_id)["r_in"]
    near = [lb for lb in fm.sketch.labels if math.hypot(lb.x, lb.y) < r_in]
    assert sorted(lb.material for lb in near) == ["Air", "Shaft"]  # one label each
    bore = next(lb for lb in near if lb.material == "Air")
    shaft_lb = next(lb for lb in near if lb.material == "Shaft")
    assert math.hypot(bore.x, bore.y) < r_b < math.hypot(shaft_lb.x, shaft_lb.y)
    assert 0 < bore.mesh_size <= r_b / 10 + 1e-12
    assert any(abs(math.hypot(*a.a) - r_b) < 1e-9 and abs(math.hypot(*a.b) - r_b) < 1e-9
               for a in fm.sketch.arcs)  # the bore circle as an exact arc
    # the closed regions of the sketch: the bore is a face of its own with the area of the circle (sector)
    regs = regions_2d(fm)
    air = [r for r in regs if r.material == "Air" and r.polygon.distance(shapely.Point(0, 0)) < 1e-9]
    assert len(air) == 1
    theta = math.radians(fm.symmetry.angle_deg)
    assert air[0].polygon.area == pytest.approx(theta / 2 * r_b**2, rel=1e-3)
    ring = [r for r in regs if r.material == "Shaft"]
    assert sum(r.polygon.area for r in ring) == pytest.approx(theta / 2 * (r_in**2 - r_b**2), rel=1e-3)


def test_mechanical_model_has_the_bore_as_air():
    m = _model("ipmsm_v", 12.0, STEEL)
    mm = build_mech_model("ipmsm_v", core.params(m._inp), core.material_values(m._inp) | {"mech_mesh": "coarse"})
    near = sorted((lb.material, round(math.hypot(lb.x, lb.y), 6)) for lb in mm.sketch.labels
                  if math.hypot(lb.x, lb.y) < 35.0)
    assert [x[0] for x in near] == ["Air", "Shaft"] and near[0][1] < 12.0 < near[1][1]


# ---------------------------------------------------------------------------------------------- mechanics (Lamé)
C, A, B = 10.0, 20.0, 60.0  # bore, shaft = bore of the hub, hub outside [mm]


@pytest.mark.parametrize("sector", [45.0, 360.0])
def test_free_hollow_shaft_is_a_free_rotating_ring(sector):
    """Free bore with a hollow shaft: the shaft is a free rotating ring c … a (Lamé, plane stress) – its peak is the
    hoop stress at its bore; the lamination stays the free ring a … b."""
    nodes, tri, region = _rings([C, A, B], ["", "shaft", "iron"], sector, n_disc=10, n_ring=40)
    res = solve_mech_model(_mm({"iron": HUB, "shaft": SHAFT}, sector, B, "free"), nodes, tri, region)
    n = 10000.0
    w2 = W(n) ** 2
    cm, am, bm = C * 1e-3, A * 1e-3, B * 1e-3
    sh = res.evaluate(n)["shaft"]
    ring = (3 + 0.3) / 4 * 7850.0 * w2 * (am**2 + (1 - 0.3) / (3 + 0.3) * cm**2)  # σ_θ at the free bore c (σ_r = 0)
    assert ring == pytest.approx(_ring_hoop(cm, cm, am, 0.3, 7850.0, w2))
    assert sh["max"] == pytest.approx(ring, rel=0.01) and sh["joint"] == "free"
    disc = (3 + 0.3) / 8 * 7850.0 * w2 * am**2  # the solid shaft's centre: the ring is about twice as loaded
    assert sh["max"] > 1.9 * disc
    hoop, rc = _bore_hoop(res, n, A)
    assert hoop == pytest.approx(_ring_hoop(rc * 1e-3, am, bm, 0.3, 7800.0, w2), rel=0.02)
    assert not (np.hypot(*res.nodes.T) < C - 1e-6).any()  # no element in the bore
    assert any("free ring" in x and "hollow shaft" in x for x in res.notes)


def test_press_fit_with_a_hollow_shaft_matches_lame():
    """Press fit δ on a hollow shaft c … a: contact pressure p = δ / (a·[((b²+a²)/(b²−a²) + ν_h)/E_h
    + ((a²+c²)/(a²−c²) − ν_s)/E_s]), the shaft's peak (hoop stress 2·p·a²/(a²−c²) at its bore) and the lift-off speed
    at which the free growths of hub bore and ring differ by δ."""
    delta, sector = 0.01, 45.0
    nodes, tri, region = _rings([C, A, B], ["", "shaft", "iron"], sector, n_disc=10, n_ring=40)
    mats = {"iron": HUB, "shaft": SHAFT}
    res = solve_mech_model(_mm(mats, sector, B, "press", d_shaft=delta), nodes, tri, region)
    cm, am, bm, dm = C * 1e-3, A * 1e-3, B * 1e-3, delta * 1e-3
    p = dm / (am * (((bm**2 + am**2) / (bm**2 - am**2) + 0.3) / 200e9 + ((am**2 + cm**2) / (am**2 - cm**2) - 0.3)
                    / 210e9))
    ev = res.evaluate(0.0)
    assert ev["shaft"]["p0_mean"] == pytest.approx(p, rel=0.01)
    assert ev["shaft"]["max"] == pytest.approx(2 * p * am**2 / (am**2 - cm**2), rel=0.01)
    hoop, rc = _bore_hoop(res, 0.0, A)
    assert hoop == pytest.approx(_ring_hoop(rc * 1e-3, am, bm, 0.3, 7800.0, 0.0, p), rel=0.03)
    hub = am / 200e9 * (3 + 0.3) / 4 * 7800.0 * (bm**2 + (1 - 0.3) / (3 + 0.3) * am**2)
    ring = am / 210e9 * (3 + 0.3) / 4 * 7850.0 * (cm**2 + (1 - 0.3) / (3 + 0.3) * am**2)
    n_lift = math.sqrt(dm / (hub - ring)) * 60 / (2 * math.pi)
    assert ev["shaft"]["liftoff_speed"] == pytest.approx(n_lift, rel=0.01)
    assert ev["shaft"]["liftoff_local"] <= ev["shaft"]["liftoff_speed"] * (1 + 1e-9)
    # the softer ring takes less pressure than a solid shaft and lifts off later (it grows more)
    nodes_s, tri_s, region_s = _rings([A, B], ["shaft", "iron"], sector, n_ring=40)
    solid = solve_mech_model(_mm(mats, sector, B, "press", d_shaft=delta), nodes_s, tri_s, region_s).evaluate(0.0)
    assert ev["shaft"]["p0_mean"] < solid["shaft"]["p0_mean"]
    assert ev["shaft"]["liftoff_speed"] > solid["shaft"]["liftoff_speed"]
    assert any("Hollow shaft" in x for x in res.notes)


# ---------------------------------------------------------------------------------------------- 3D
def test_3d_model_meshes_the_bore_as_air():
    from torqueforge3d import ROTOR, build_model3d
    from torqueforge3d.surface import surface_mesh

    r_b = 12.0
    fm = _model("ipmsm_v", r_b, STEEL).femm_model()
    m3 = build_model3d(fm, rotor_length=120.0, end_space=10.0)
    vol = m3.layout.volumes()
    theta = math.radians(fm.symmetry.angle_deg)
    assert vol["Shaft"] == pytest.approx(theta / 2 * (35.0**2 - r_b**2) * 120.0, rel=1e-3)
    bore = [r for r in m3.layout.regions if r.part == ROTOR and r.material == "Air" and r.z0 < 0.0 < r.z1
            and r.polygon.distance(shapely.Point(0, 0)) < 1e-9]  # in the stack (beyond it the rotor is all air)
    assert len(bore) == 1 and bore[0].active
    assert bore[0].polygon.area == pytest.approx(theta / 2 * r_b**2, rel=1e-3)
    s = surface_mesh(m3)  # the view: no solid in the bore
    flat = np.ptp(s.triangles[:, :, 2], axis=1) < 1e-9
    c = s.triangles[flat].mean(axis=1)
    assert np.hypot(c[:, 0], c[:, 1]).min() > r_b
    pytest.importorskip("netgen", reason="3D FEM: uv sync --group 3d")
    from torqueforge3d.fem.mesh import cross_section_mesh

    for scale in (1.0, 2.0):  # every region meshed with its own area (the check of cross_section_mesh)
        cross_section_mesh(m3.layout, mesh_scale=scale)


# ---------------------------------------------------------------------------------------------- exports, files
def test_project_file_and_api_round_trip(tmp_path):
    m = _model("double_ipmsm_v", 7.5, STEEL)
    path = m.save(str(tmp_path / "hollow"))
    back = Model.load(path)
    assert back.get("shaft_bore_radius") == 7.5
    assert back.machine().rotor["bore"].area == pytest.approx(m.machine().rotor["bore"].area)
    assert core.signature_of(back._inp) == core.signature_of(m._inp)
    # a project of an earlier version (no key): a solid shaft
    old = Model("ipmsm_v")
    del old._inp["rotor"][SHAFT_BORE_KEY]
    back = Model.load(old.save(str(tmp_path / "old")))
    assert back.get("shaft_bore_radius") == 0.0 and "bore" not in back.machine().rotor


def test_json_export_has_the_bore(tmp_path):
    path = str(tmp_path / "m.json")
    _model("ipmsm_v", 9.0).export_geometry(path, full=True)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["params"]["r_bore"] == 9.0
    bore = shapely.geometry.shape(data["rotor"]["bore"])
    shaft = shapely.geometry.shape(data["rotor"]["shaft"])
    assert bore.area == pytest.approx(math.pi * 81.0, rel=1e-4) and len(shaft.interiors) == 1


def test_dxf_export_draws_the_bore_circle_and_reads_back(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    from tests.test_dxf_roundtrip import _role_areas, _user_points

    r_b = 9.0
    m0 = _model("ipmsm_v", r_b)
    path = str(tmp_path / "hollow.dxf")
    m0.export_geometry(path, full=True)
    doc = ezdxf.readfile(path)
    assert not any(e.dxf.layer == "ROTOR_BORE" for e in doc.modelspace())  # air: the inner outline of the ring
    shaft = [e for e in doc.modelspace() if e.dxf.layer == "ROTOR_SHAFT"]
    assert len(shaft) == 2  # outside r_in and the bore, both exact arcs
    bulged = {round(math.hypot(x, y), 9) for e in shaft for x, y, *_, b in e.get_points("xyseb") if abs(b) > 0}
    assert bulged == {r_b, m0.get("rotor_inner_radius")}
    pts = _user_points(m0, path)
    spec = {}
    for p in pts:
        spec.setdefault(p.part, {}).setdefault(p.role, []).append((p.x, p.y))
    m = Model("ipmsm_v").import_dxf(path, "both", rotor=spec["rotor"], stator=spec["stator"])
    a0, a1 = _role_areas(m0.machine(full=True)), _role_areas(m.machine(full=True))
    assert a1["rotor shaft"] == pytest.approx(a0["rotor shaft"], rel=1e-3)  # the ring: the bore stays air


def test_dimension_overlay_shows_the_bore():
    from torqueforge.dimensions import dimensions

    dims = dimensions(_model("ipmsm_v", 9.0).machine(), "r_bore")
    assert any(d.kind == "radius" and "r_bore" in d.text for d in dims)
    assert any(d.kind == "region" for d in dims)
    solid = dimensions(Model("ipmsm_v").machine(), "r_bore")
    assert any("solid shaft" in d.text for d in solid)
    dbl = dimensions(_model("double_ipmsm_v", 6.0).machine(), "r_bore")
    assert any(d.kind == "radius" and "r_bore" in d.text for d in dbl)
