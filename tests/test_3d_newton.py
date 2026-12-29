"""The array Newton iteration of the 3D models (torqueforge3d.fem.newton, native/iron3d.cpp) against NGSolve's forms."""

import numpy as np
import pytest

ngs = pytest.importorskip("ngsolve", reason="3D FEM: uv sync --group 3d")

from torqueforge3d.afm import parallel
from torqueforge3d.afm.fem3d import build_mesh, solve3d
from torqueforge3d.afm.geometry import build_afm, operating_currents
from torqueforge3d.afm.params import default_params
from torqueforge3d.fem import gauge, newton

native = pytest.mark.skipif(not newton.available(), reason="native library or MKL missing")
COARSE = {"h": 9.0, "dz_max": 9.0}


def _afm(current=None, gamma=None, **mesh):
    m = build_afm(default_params("double_rotor"), rotor_angle=3.0)
    m.currents = operating_currents(m, current, gamma)
    return m, build_mesh(m, **(COARSE | mesh))


def _values(s):
    return np.r_[s.torque(), s.flux_linkage()]


@native
def test_the_same_solution_as_ngsolves_forms(monkeypatch):
    m, mesh = _afm()
    a = solve3d(m, mesh, tol=1e-14)
    monkeypatch.setattr(newton, "available", lambda: False)
    b = solve3d(m, mesh, tol=1e-14)
    assert _values(a) == pytest.approx(_values(b), rel=1e-10)
    assert a.info["e0"] == pytest.approx(b.info["e0"], rel=1e-10) and a.newton_steps == b.newton_steps
    va, vb = (s.gfu.vec.FV().NumPy() for s in (a, b))
    assert np.abs(va - vb).max() < 1e-9 * np.abs(vb).max()


@native
def test_laminated_iron_in_plane():
    """The radial model with separate curves in the plane and along the stack: native = forms."""
    from torqueforge.api import Model
    from torqueforge3d import build_model3d
    from torqueforge3d.fem.mesh import build_prism_mesh
    from torqueforge3d.fem.solver import solve

    m3 = build_model3d(Model("spmsm").femm_model(), rotor_length=120.0, end_space=10.0, half=True)
    pm = build_prism_mesh(m3, mesh_scale=3.0, dz_max=30.0, dz_end=5.0)
    a = solve(m3, pm, anisotropic=True, tol=1e-13)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(newton, "available", lambda: False)
        b = solve(m3, pm, anisotropic=True, tol=1e-13)
    assert _values(a) == pytest.approx(_values(b), rel=1e-9)


@native
def test_further_currents_on_one_mesh():
    """Set-up and solution reused: the values of solutions from scratch, in fewer steps."""
    m, mesh = _afm()
    mesh.keep = True
    cur = [operating_currents(m, i, g) for i, g in ((0.0, 0.0), (10.0, 0.0), (10.0, 45.0), (20.0, 45.0))]
    kept = [solve3d(m, mesh, currents=c) for c in cur]
    problem = mesh.problem[1]
    mesh.keep, mesh.problem = False, None
    for c, k in zip(cur, kept, strict=True):
        ref = solve3d(m, mesh, currents=c, tol=1e-14)
        assert np.abs(_values(k) - _values(ref)).max() < 1e-6 * np.abs(_values(kept[-1])).max()
        assert k.info["e0"] == pytest.approx(ref.info["e0"], rel=1e-9)  # the criterion of a start from A = 0
    assert problem.reusable and sum(k.newton_steps for k in kept[1:]) < 3 * kept[0].newton_steps


def test_edges_are_numbered_by_their_vertices():
    _m, mesh = _afm()
    msh = ngs.Mesh(mesh.ngmesh)
    e = gauge.edge_vertices(msh)
    rows, cols, _v = ngs.HCurl(msh, order=0).CreateGradient()[0].COO()
    ref = np.sort(np.asarray(cols)[np.argsort(np.asarray(rows), kind="stable")].reshape(-1, 2), axis=1)
    assert np.array_equal(e, ref)
    fes = ngs.HCurl(msh, order=0, nograds=True, dirichlet="outer|.*")
    assert np.array_equal(gauge.free_mask(fes), np.fromiter(fes.FreeDofs(), bool, fes.ndof))


def test_tasks_grouped_by_rotor_position():
    keys = [0.0, 1.0] * 10
    assert parallel.groups(keys) == [list(range(0, 20, 2)), list(range(1, 20, 2))]
    for w in (2, 3):
        g = parallel.groups(keys, w)
        assert sorted(i for q in g for i in q) == list(range(20)) and max(map(len, g)) <= parallel.GROUP
        assert all(len({keys[i] for i in q}) == 1 for q in g)
    assert len(parallel.groups([0.0] * 6, 3)) == 3  # one position: split between the processes


def test_run_groups_stops_and_keeps_the_order():
    made, got = [], {}

    def place(a, *, keep):
        made.append((a, keep))
        return a

    args = [(1,), (2,), (3,)]
    assert parallel.run(1, [5, 6, 5], place, [(5,), (6,), (5,)], lambda x, placed: (x, placed), args,
                        done=got.__setitem__)
    assert made == [(5, True), (6, False)] and got == {0: (1, 5), 1: (2, 6), 2: (3, 5)}
    assert not parallel.run(1, [5], place, [(5,)], lambda x, placed: x, args[:1], done=got.__setitem__,
                            should_stop=lambda: True)
