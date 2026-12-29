"""CAD model of the 3D machine (OpenCASCADE via netgen.occ; skipped without ``uv sync --group 3d``)."""

import math

import pytest

pytest.importorskip("netgen.occ", reason="3D geometry kernel: uv sync --group 3d")

from torqueforge.api import Model
from torqueforge3d import build_model3d


@pytest.fixture(scope="module")
def ipm():
    return Model("ipmsm_v").femm_model()


def test_piece_edges_rebuild_lines_arcs_and_splines():
    from torqueforge3d.occ import piece_edges

    line = piece_edges([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])
    assert len(line) == 1 and line[0].mass == pytest.approx(2.0)
    arc_pts = [(10 * math.cos(t), 10 * math.sin(t)) for t in (math.radians(0.5 * k) for k in range(181))]
    arcs = piece_edges(arc_pts)  # 90° of a circle
    assert sum(e.mass for e in arcs) == pytest.approx(10 * math.pi / 2, rel=1e-9)
    wavy = [(x, 0.05 * math.sin(x)) for x in (0.1 * k for k in range(30))]
    spline = piece_edges(wavy)
    assert len(spline) == 1


def test_uneven_points_give_the_polyline_not_an_overshooting_spline():
    """An imported outline (DXF) with a small radius between long sparse pieces: an interpolating spline overshoots
    there (the face of an EESM rotor pole lost 2 % of its area) – the polyline is kept instead."""
    from shapely.geometry import Polygon

    from torqueforge3d.occ import EdgeCache, piece_edges

    pts = [(64 * math.cos(math.radians(a)), 64 * math.sin(math.radians(a))) for a in (30, 20, 10, 6)]
    cx, cy, r = 64 * math.cos(math.radians(6)) - 0.3, 6.39, 0.3
    pts += [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in range(0, -91, -3)]
    pts += [(cx - 3, cy - 6.3), (cx - 6, cy - 14.3)]
    assert len(piece_edges(pts)) == len(pts) - 1  # segments
    poly = Polygon([*pts, (0.0, 0.0)])
    assert EdgeCache(set()).face(poly).mass == pytest.approx(poly.area, rel=1e-9)


def test_shared_multi_edge_piece_backwards():
    """A piece of several edges (an arc > 120°) used backwards by the neighbour keeps its edge order."""
    from shapely.geometry import Polygon

    from torqueforge3d.occ import EdgeCache

    r = 10.0
    arc = [(r * math.cos(math.radians(t)), r * math.sin(math.radians(t))) for t in [k * 0.5 for k in range(361)]]
    top = Polygon(arc)  # half disk above the x axis
    bottom = Polygon([*arc, (-r, -5.0), (r, -5.0)])  # its neighbour below the arc
    cache = EdgeCache({(r, 0.0), (-r, 0.0), (-r, -5.0), (r, -5.0)})
    assert cache.face(top).mass == pytest.approx(math.pi * r * r / 2, rel=1e-6)
    assert cache.face(bottom).mass == pytest.approx(bottom.area, rel=1e-3)


def test_cad_model_volumes_and_names(ipm):
    m3 = build_model3d(ipm, rotor_length=120.0, rotor_offset=3.0, end_space=10.0)
    shape = m3.shape
    assert len(shape.solids) == len(m3.regions)
    names = [s.name for s in shape.solids]
    assert sorted(names) == sorted(r.name for r in m3.regions)
    assert shape.mass == pytest.approx(m3.layout.volume, rel=1e-3)  # true arcs instead of chords
    for s in shape.solids:
        r = m3.region(s.name)
        if r.material == "Magnet":  # straight-sided pieces: exact
            assert s.mass == pytest.approx(r.volume, rel=1e-6)


def test_cad_model_with_curved_barriers_and_holes():
    """SynRM: fine polylines become splines, the rotor iron has holes (flux barriers)."""
    m3 = build_model3d(Model("synrm_u").femm_model(), rotor_length=110.0)
    shape = m3.shape
    assert len(shape.solids) == len(m3.regions)
    assert shape.mass == pytest.approx(m3.layout.volume, rel=1e-3)


def test_full_model():
    m = Model("spmsm")
    m.set_femm(extent="full")
    m3 = build_model3d(m.femm_model(), rotor_length=110.0, end_space=5.0, half=True)
    assert len(m3.shape.solids) == len(m3.regions)
    assert m3.shape.mass == pytest.approx(m3.layout.volume, rel=1e-3)


def test_mesh(ipm):
    """The glued CAD model meshes with tetrahedra (thin pockets need maxh of a few mm; the FEM itself uses the prism
    mesher of torqueforge3d.fem.mesh); every region becomes a domain named after it."""
    m3 = build_model3d(ipm, rotor_length=120.0, end_space=10.0)
    ngsolve = pytest.importorskip("ngsolve")
    mesh = ngsolve.Mesh(m3.geometry().GenerateMesh(maxh=5.0))
    assert mesh.ne > 0
    assert sorted(mesh.GetMaterials()) == sorted(r.name for r in m3.regions)
