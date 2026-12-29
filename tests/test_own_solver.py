"""TorqueForge's own 2D field solver (``torqueforge.femm.own``): analytic cases, and the same results as FEMM."""

import math

import numpy as np
import pytest

from torqueforge.femm.locate import find_femm_dir
from torqueforge.femm.own import OwnSession, available
from torqueforge.femm.own.native import MU0, curve_h, curve_slopes, make_mesh, unknowns

pytestmark = pytest.mark.skipif(not available(), reason="tfcore.dll does not load on this computer")
needs_femm = pytest.mark.skipif(find_femm_dir() is None, reason="FEMM 5 not installed")


def ring(session, r, step=2.0, boundary=""):
    for a, b in (((-r, 0), (r, 0)), ((r, 0), (-r, 0))):
        session.mi_addnode(*a), session.mi_addnode(*b)
        session.mi_addarc(*a, *b, 180, step)
        if boundary:
            session.mi_selectarcsegment(0, -r if a[0] < 0 else r)
            session.mi_setarcsegmentprop(step, boundary, 0, 0)
            session.mi_clearselected()


def label(session, x, y, material, size, group, magdir=0):
    session.mi_addblocklabel(x, y)
    session.mi_selectlabel(x, y)
    session.mi_setblockprop(material, 0, size, "", magdir, group, 1)
    session.mi_clearselected()


def wire(tmp_path, j=2.0, iron=None):
    """A round conductor (radius 10 mm) in a round space (radius 40 mm, A = 0 outside)."""
    f = OwnSession()
    f.newdocument(0)
    f.mi_probdef(0, "millimeters", "planar", 1e-8, 100, 30)
    f.mi_addmaterial("Coil", 1, 1, 0, j)
    f.mi_addmaterial("Around", 1, 1)
    for b, h in iron or ():
        f.mi_addbhpoint("Around", b, h)
    f.mi_addboundprop("A0", 0, 0, 0, 0, 0, 0, 0, 0, 0)
    ring(f, 10), ring(f, 40, boundary="A0")
    label(f, 0, 0, "Coil", 1, 1), label(f, 25, 0, "Around", 1, 2)
    f.mi_saveas(str(tmp_path / "wire.fem"))
    f.mi_analyze(1)
    return f


def test_field_of_a_round_wire(tmp_path):
    f = wire(tmp_path)
    el, b = f.mo_getallelements(), f.mo_getallb()
    r = np.hypot(el[:, 3], el[:, 4])
    exact = np.where(r < 10, MU0 * 2e6 * r * 1e-3 / 2, MU0 * 2e6 * 1e-4 / (2 * np.maximum(r, 1e-9) * 1e-3))
    keep = (r > 2) & (abs(r - 10) > 1)
    # B is constant in an element of 1 mm: off by up to size · gradient, a tenth of the field at the wire's surface
    assert np.abs(np.hypot(*b.T) - exact)[keep].max() < 0.1 * MU0 * 2e6 * 10e-3 / 2
    assert np.average(np.hypot(*b.T)[keep] / exact[keep], weights=el[keep, 5]) == pytest.approx(1, abs=3e-3)
    assert f.sol.info["residual"] < 1e-9


def test_nonlinear_solution_fulfils_amperes_law(tmp_path):
    """Around the wire H·2πr = I whatever the material; B follows from its curve."""
    h = np.linspace(0, 3e4, 40)[1:]
    f = wire(tmp_path, j=20.0, iron=[(1.8 * x / (x + 800) + MU0 * x, x) for x in h])
    el = f.mo_getallelements()
    hv, _j, _mu = f.element_hj()
    r, out = np.hypot(el[:, 3], el[:, 4]), el[:, 6] == 2
    keep = out & (r > 12)
    exact = 20e6 * math.pi * 1e-4 / (2 * math.pi * r[keep] * 1e-3)
    assert np.average(np.hypot(*hv.T)[keep] / exact, weights=el[keep, 5]) == pytest.approx(1, abs=5e-3)
    assert f.sol.info["iterations"] > 1 and f.sol.info["residual"] < 1e-9


def test_curve_is_monotonic_and_holds_its_points():
    b = np.array([0, 0.5, 1.0, 1.4, 1.7, 2.0])
    h = np.array([0, 50, 120, 600, 5000, 40000.0])
    bb, hh, s = curve_slopes(b, h, 1.0)
    x = np.linspace(0, 2.5, 5000)
    assert (np.diff(curve_h((bb, hh, s), x)) > 0).all() and (s > 0).all()
    assert curve_h((bb, hh, s), bb) == pytest.approx(hh)
    assert curve_slopes(b, h, 0.95)[0][-1] < bb[-1]  # (the insulation between the sheets carries less)


def test_periodic_nodes_share_an_unknown():
    dof, sign, n = unknowns(6, np.array([[0, 1, 1], [1, 2, 0], [3, 4, 0]]), np.array([0, 0, 0, 0, 1, 0], bool))
    assert n == 2 and dof[0] == dof[1] == dof[2] and dof[3] == dof[4] == -1 and dof[5] >= 0
    assert sign[0] * sign[1] == -1 and sign[1] == sign[2]


def test_meshing_survives_a_change_of_the_locale(tmp_path):
    """The C runtime's locale changes inside a Python process: the numbers of the model file must still be read (they
    came out as 0 at random before the mesher stopped using C++ streams for them)."""
    import locale

    old = locale.setlocale(locale.LC_ALL)
    n = set()
    try:
        for name in ("C", "", "C", ""):
            locale.setlocale(locale.LC_ALL, name)
            f = wire(tmp_path, j=1.0)
            f.write_file()
            n.add(f.mo_numelements())
            n.add(len(make_mesh(f.doc.path).tri))
    finally:
        locale.setlocale(locale.LC_ALL, old)
    assert len(n) == 1


def test_what_is_not_supported_says_so():
    f = OwnSession()
    with pytest.raises(ValueError, match="own field solver|Own field solver"):
        f.newdocument(1)
    f.newdocument(0)
    with pytest.raises(ValueError, match="planar"):
        f.mi_probdef(50, "millimeters", "planar", 1e-8, 1, 30)
    with pytest.raises(ValueError, match="isotropic"):
        f.mi_addmaterial("x", 1, 5)
    with pytest.raises(AttributeError):
        f.mi_addcircprop("A", 1, 1)


@pytest.fixture
def precise_femm(monkeypatch):
    """FEMM iterates to 1e-12 instead of 1e-8, where single small elements are still off by up to 0.2 T."""
    femm = pytest.importorskip("femm")
    old = femm.FemmSession.mi_probdef
    monkeypatch.setattr(femm.FemmSession, "mi_probdef", lambda s, f, u, t, _p, *a: old(s, f, u, t, 1e-12, *a))


def both(type_id, analyses, tmp_path):
    from torqueforge.engine import new_session

    out = []
    for solver in ("femm", "own"):
        s = new_session("radial", type_id)
        s.set("field_solver", solver)
        s.run(*analyses, workdir=str(tmp_path / solver))
        out.append(s.results.study if hasattr(s.results, "study") else s._study)
    return out


@pytest.mark.femm
@needs_femm
@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "outer_spmsm", "double_spmsm"])
def test_same_results_as_femm(type_id, tmp_path, precise_femm):
    a, b = both(type_id, ["static"], tmp_path)
    a, b = a.static, b.static
    assert (a.elements == b.elements).all() and np.abs(a.nodes - b.nodes).max() < 1e-9  # the same mesh
    assert b.torque_nm == pytest.approx(a.torque_nm, rel=1e-8, abs=1e-6)
    assert b.flux_linkage == pytest.approx(a.flux_linkage, abs=1e-7 * max(map(abs, a.flux_linkage)))
    for name, tol in (("gap_br", 1e-6), ("gap_bt", 1e-6), ("a_elements", 1e-6), ("j_elements", 1e-9), ("b_vectors", 1e-4)):
        x, y = getattr(a, name), getattr(b, name)
        assert np.abs(x - y).max() <= tol * np.abs(x).max(), name


@pytest.mark.femm
@needs_femm
def test_axial_slices_same_as_femm():
    pytest.importorskip("torqueforge3d")
    from torqueforge3d.afm.params import default_params
    from torqueforge3d.afm.slices import solve_slices

    p = default_params("sssr") | {"slice_mesh": "coarse"}
    a, b = (solve_slices(p | {"field_solver": k}, [1.0], n_slices=2, instances=2, gap_points=30)[0]
            for k in ("femm", "own"))
    assert b.torque == pytest.approx(a.torque, rel=1e-6) and b.psi == pytest.approx(a.psi, rel=1e-6, abs=1e-8)
    for x, y in zip(a.slices, b.slices, strict=True):
        assert np.abs(np.array(x.gap_b) - np.array(y.gap_b)).max() < 1e-5


def test_no_excitation_gives_no_field(tmp_path):
    """Without current and magnets the field is zero, also after a solution with current on the same mesh (the start from
    that one never got below a relative limit)."""
    f = wire(tmp_path)
    f.mi_modifymaterial("Coil", 4, 0)
    f.mi_analyze(1)
    assert np.abs(f.mo_getallb()).max() == 0


@pytest.mark.parametrize("extra", ["double", "unused"])
def test_rings_of_the_air_gap_survive_dropped_nodes(tmp_path, extra):
    """The mesher drops nodes that lie on another one and nodes no element uses, and numbers the rest anew. The rings of
    the air-gap element have to follow (an imported V-magnet machine had half its torque, without an error)."""
    from torqueforge.api import Model
    from torqueforge.femm.runner import open_session, write_model

    session = open_session(True, "own")
    write_model(session, Model("ipmsm_v").femm_model())
    path = tmp_path / "machine.fem"
    session.write_file(str(path))
    session.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    at = next(i for i, s in enumerate(lines) if s.startswith("[NumPoints]"))
    n = int(lines[at].split("=")[1])
    first = lines[at + 1].split()
    x, y = float(first[0]), float(first[1])
    x, y = (x + 1e-7, y) if extra == "double" else (-5.0, -5.0)  # (outside the sector)
    lines[at] = f"[NumPoints] = {n + 1}"
    lines.insert(at + 1 + n, "\t".join([repr(x), repr(y), *first[2:]]))
    plain = make_mesh(str(path))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    mesh = make_mesh(str(path))
    assert len(mesh.gaps) == 1 and mesh.gaps[0].n == plain.gaps[0].n
    for g, r in ((mesh.gaps[0].inner, mesh.gaps[0].r_in), (mesh.gaps[0].outer, mesh.gaps[0].r_out)):
        p = mesh.nodes[g]
        assert np.hypot(*p.T) == pytest.approx(r, rel=1e-6)
        assert (np.diff(np.arctan2(p[:, 1], p[:, 0])) > 0).all()


def test_wrong_ring_nodes_are_an_error(tmp_path, monkeypatch):
    """Should the mesher ever give wrong rings again, there is an error instead of a wrong field."""
    from torqueforge.api import Model
    from torqueforge.femm.own import native
    from torqueforge.femm.runner import open_session, write_model

    session = open_session(True, "own")
    write_model(session, Model("ipmsm_v").femm_model())
    session.write_file(str(tmp_path / "machine.fem"))
    session.close()
    real = native.lib()

    class Wrong:
        def __getattr__(self, name):
            return getattr(real, name)

        def tf_mesh_ages(self, h, names, par, cnt, ring):
            real.tf_mesh_ages(h, names, par, cnt, ring)
            native.ct.cast(ring, native.ct.POINTER(native.ct.c_int32))[3] += 1

    monkeypatch.setattr(native, "lib", lambda: Wrong())
    with pytest.raises(RuntimeError, match="not on its circle"):
        make_mesh(str(tmp_path / "machine.fem"))
