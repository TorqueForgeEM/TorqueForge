"""3D magnetostatic FEM (torqueforge3d.fem): mesh, rotor motion, comparison with the stored FEMM 2D results."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ngsolve", reason="3D FEM: uv sync --group 3d")

from torqueforge.api import Model
from torqueforge3d import build_model3d
from torqueforge.materials.renamed import DATA_REVISION
from torqueforge3d.fem.mesh import build_prism_mesh, cross_section_mesh
from torqueforge3d.fem.solver import solve

DATA = Path(__file__).parent / "data" / "fem3d"


def _ref(case):
    return json.loads((DATA / f"{case}.json").read_text(encoding="utf-8"))


def _current(ref):
    """Skip if the stored FEMM solution was computed with earlier material data."""
    if ref["meta"].get("material_data", 1) != DATA_REVISION:
        pytest.skip("stored with earlier material data: run tools/make_fem3d_reference.py (FEMM 5)")
    return ref


def _rel(a, b):
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.parametrize("case", ["spmsm", "synrm_u"])
def test_cross_section_mesh_is_conformal(case):
    m3 = build_model3d(Model(case).femm_model(), end_space=0.0)
    ngm, periodic = cross_section_mesh(m3.layout)
    pts = np.array([[p[0], p[1]] for p in ngm.Points()])
    assert len(np.unique(np.round(pts, 6), axis=0)) == len(pts)  # shared nodes on every interface
    assert periodic and len(ngm.GetIdentifications()) > 0


def test_prism_mesh_domains_and_volume():
    import ngsolve as ngs

    m3 = build_model3d(Model("spmsm").femm_model(), rotor_length=120.0, end_space=10.0, half=True)
    pm = build_prism_mesh(m3, mesh_scale=2.0, dz_max=20.0, dz_end=3.0)
    mesh = ngs.Mesh(pm.ngmesh)
    assert sorted(mesh.GetMaterials()) == sorted(r.name for r in m3.regions)
    assert set(mesh.GetBoundaries()) == {"outer", "ends", "side0", "side1", "sym"}
    assert ngs.Integrate(1, mesh) * 1e9 == pytest.approx(m3.layout.volume, rel=2e-4)
    assert 50.0 in np.round(pm.levels_mm, 9) and 60.0 in np.round(pm.levels_mm, 9)  # the stack and rotor ends


@pytest.mark.parametrize("variant", ["rated", "rated_linear"])
def test_25d_model_reproduces_femm(variant):
    """Rotor = stator length, no end region, B·n = 0 on the end planes -> the 2D result."""
    ref = _current(_ref("spmsm"))
    st = ref["results"][variant]["static"]
    fm = Model.from_inputs(ref["inputs"][variant]).femm_model()
    m3 = build_model3d(fm, end_space=0.0)
    sol = solve(m3, build_prism_mesh(m3, dz_max=fm.depth_mm / 2))
    assert sol.torque() == pytest.approx(st["torque_nm"], rel=3e-3)
    assert _rel(sol.flux_linkage(), st["flux_linkage_wb"]) < 3e-3
    assert np.abs(sol.gap_field(n=31)["bz"]).max() < 1e-9  # z-invariant


def test_half_model_equals_full_model():
    fm = Model("ipmsm_v").femm_model()
    full = build_model3d(fm, end_space=0.0)
    half = build_model3d(fm, end_space=0.0, half=True)
    s_full = solve(full, build_prism_mesh(full, mesh_scale=2.0, dz_max=fm.depth_mm / 2))
    s_half = solve(half, build_prism_mesh(half, mesh_scale=2.0, dz_max=fm.depth_mm / 2))
    assert s_half.torque() == pytest.approx(s_full.torque(), rel=1e-9)
    assert _rel(s_half.flux_linkage(), s_full.flux_linkage()) < 1e-9


def test_rotated_rotor_reproduces_femm_rotation():
    """A rotor position inside the sector (rotor wrapped at the sector sides) as in the FEMM rotation."""
    ref = _current(_ref("spmsm"))
    ro = ref["results"]["rated"]["rotation"]
    i = 3
    m = Model.from_inputs(ref["inputs"]["rated"])
    m.set_femm(rotor_start_angle=ro["rotor_angle_mech_deg"][i])
    fm = m.femm_model()
    m3 = build_model3d(fm, end_space=0.0)
    jo = {k: v[i] * 1e6 for k, v in ro["coil_current_density_a_per_mm2"].items()}
    sol = solve(m3, build_prism_mesh(m3, dz_max=fm.depth_mm / 2), j_override=jo)
    assert sol.torque() == pytest.approx(ro["torque_nm"][i], rel=3e-3)
    assert _rel(sol.flux_linkage(), ro["flux_linkage_wb"][i]) < 3e-3


@pytest.mark.parametrize("case", ["spmsm", "ipmsm_v", "eesm"])
def test_wrapped_rotor_keeps_the_periodic_nodes(case):
    ref = _ref(case)
    for ang in ref["results"]["rated"]["rotation"]["rotor_angle_mech_deg"][1:]:
        m = Model.from_inputs(ref["inputs"]["rated"])
        m.set_femm(rotor_start_angle=ang)
        lay = build_model3d(m.femm_model(), end_space=0.0).layout
        theta = lay.sector_deg

        def radii(ang_deg, lay=lay):
            a = math.radians(ang_deg)
            return sorted({round(math.hypot(*p), 6) for g in lay.regions2d for p in g.polygon.exterior.coords
                           if abs(-math.sin(a) * p[0] + math.cos(a) * p[1]) < 1e-6
                           and math.cos(a) * p[0] + math.sin(a) * p[1] > 0})

        assert radii(0.0) == radii(theta)
        rotor = sum(g.polygon.area for g in lay.regions2d if g.part == "rotor")
        ref_area = sum(g.polygon.area for g in build_model3d(Model.from_inputs(ref["inputs"]["rated"]).femm_model(),
                                                              end_space=0.0).layout.regions2d if g.part == "rotor")
        assert rotor == pytest.approx(ref_area, rel=1e-6)  # wrapping keeps the rotor area


def test_conductors_continue_through_the_end_region():
    from torqueforge3d.fem.materials import region_materials

    m3 = build_model3d(Model("spmsm").femm_model(), end_space=10.0)
    mats = region_materials(m3)
    ext = [r for r in m3.regions if not r.active and r.material.startswith("Coil ")]
    assert ext and all(mats[r.name].j != 0 or "A" in r.material for r in ext)
    assert all(mats[r.name].nu == pytest.approx(1 / (4e-7 * math.pi)) for r in ext)  # air


def test_end_region_and_overhang():
    """Coarse check of the end effect: with the coils closed
    at the end planes a flush machine keeps about the 2D flux linkage, a rotor overhang raises it; the open-loop
    (active-length) value is lower."""
    fm = Model.from_inputs(_ref("spmsm")["inputs"]["open_circuit"]).femm_model()

    def run(**kw):
        m3 = build_model3d(fm, half=True, **kw)
        # the open-loop value depends on the gauge: as in the end-effect studies (regularised, all edge unknowns)
        return solve(m3, build_prism_mesh(m3, mesh_scale=2.5, dz_max=25.0, dz_end=5.0), gauge="none")

    m25 = build_model3d(fm, end_space=0.0)
    base = float(np.linalg.norm(solve(m25, build_prism_mesh(m25, mesh_scale=2.5, dz_max=100.0)).flux_linkage()))
    flush, over = run(end_space=20.0), run(end_space=20.0, rotor_length=120.0)
    psi_flush = float(np.linalg.norm(flush.flux_linkage()))
    assert psi_flush == pytest.approx(base, rel=0.03)
    assert float(np.linalg.norm(over.flux_linkage())) > 1.02 * psi_flush
    assert float(np.linalg.norm(flush.flux_linkage(end_conductors=False))) < psi_flush
    tree = solve(build_model3d(fm, half=True, end_space=20.0),  # tree gauge: the same closed-loop flux linkage
                 build_prism_mesh(build_model3d(fm, half=True, end_space=20.0), mesh_scale=2.5, dz_max=25.0, dz_end=5.0))
    assert tree.info["gauge"] == "tree" and tree.ndof < flush.ndof
    assert float(np.linalg.norm(tree.flux_linkage())) == pytest.approx(psi_flush, rel=1e-5)
