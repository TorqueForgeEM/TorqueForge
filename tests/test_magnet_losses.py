"""Magnet eddy-current losses: 2D post-processing, segmentation and end correction against analytical solutions."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.magnet_losses import (
    MagnetLossData,
    axial_factor,
    effective_integral,
    magnet_integrals,
    magnet_layout,
    magnet_losses,
    mode_factor,
)
from torqueforge.femm.model import MAGNET_GROUP, Symmetry

B_W, H_T, Y0 = 20.0, 5.0, 30.0  # magnet width, thickness [mm], inner edge


def _mesh(nx=80, ny=10):
    """Triangulated rectangular magnet b × h (x across the width)."""
    xs, ys = np.linspace(-B_W / 2, B_W / 2, nx + 1), np.linspace(Y0, Y0 + H_T, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    nid = lambda i, j: i * (ny + 1) + j
    tri = np.array([t for i in range(nx) for j in range(ny)
                    for t in ((nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)), (nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)))])
    cen = nodes[tri].mean(axis=1)
    area = np.full(len(tri), (B_W / nx) * (H_T / ny) / 2)
    return nodes, tri, cen, area


def _sweep(a_of_x, f1=100.0, depth=100.0, n=64):
    """Fake full-period rotation of a machine that is only the rectangular magnet, A_z(x, t) = a_of_x(x)·cos(ωt)."""
    nodes, tri, cen, area = _mesh()
    corners = ((-B_W / 2, Y0), (B_W / 2, Y0), (B_W / 2, Y0 + H_T), (-B_W / 2, Y0 + H_T))
    model = SimpleNamespace(symmetry=Symmetry("full", 360.0, 12, 2, 1), depth_mm=depth, pole_pairs=1, slots=12,
                            magnet_pieces=(corners,))
    base = SimpleNamespace(element_groups=np.full(len(tri), MAGNET_GROUP), element_centroids=cen, elements=tri,
                           nodes_unrotated=nodes, element_areas=area)
    t = np.arange(n) / n
    a = [a_of_x(cen[:, 0] * 1e-3) * math.cos(2 * math.pi * tk) for tk in t]
    return SimpleNamespace(span_el=360.0, model=model, base=base, a_steps=a, speed_rpm=f1 * 60.0)


def _thin_plate(bdot, b, l, sigma=1.0, m_max=400, n_max=801):
    """Loss of a thin plate b × l (per unit thickness, peak field change ``bdot(x)``), 2D (l → ∞, per length · l) and
    3D, by the double sine series of the stream function (∇²ψ = σ·Ḃ, ψ = 0 on the edges)."""
    x = np.linspace(0.0, b, 4001)
    m = np.arange(1, m_max + 1)
    g = 2.0 / b * np.trapezoid(sigma * bdot(x)[None, :] * np.sin(np.outer(m, x) * math.pi / b), x, axis=1)
    alpha = m * math.pi / b
    p2d = (g**2 / alpha**2).sum() * b / 2 * l / sigma
    n = np.arange(1, n_max + 1, 2)
    beta = n * math.pi / l
    d = 4.0 / (n * math.pi)
    p3d = ((g[:, None] ** 2) * (d[None, :] ** 2) / (alpha[:, None] ** 2 + beta[None, :] ** 2)).sum() * b * l / 4 / sigma
    return p2d, p3d


def test_uniform_field_2d_and_width_segments():
    """Uniform B_y(t) = B̂·cos ωt: 2D loss per volume σ·(ωB̂)²/2·b²/12 per segment, so 1/N_c² with N_c segments."""
    b0, f1 = 0.1, 100.0
    sw = _sweep(lambda x: -b0 * x, f1)
    for nc in (1, 2, 4):
        r = magnet_losses(sw, MagnetLossData(conductivity_ms_m=1.0, segments_width=nc))
        b = B_W / nc * 1e-3
        exact = 1e6 * (2 * math.pi * f1 * b0) ** 2 / 2 * b**2 / 12 * (B_W * H_T * 1e-6 * 0.1)
        assert r.total_2d == pytest.approx(exact, rel=2e-3)


def test_mode_factors_give_the_torsion_function():
    """For a uniform field the end corrections of the width modes add up to the torsion function of the rectangle."""
    for b, l in ((1.0, 1.0), (1.0, 3.0), (2.0, 1.0)):
        m = np.arange(1, 400, 2)
        w = 1.0 / m**4  # uniform field: width modes of the current ∝ 1/m², loss ∝ 1/m⁴
        assert (w * mode_factor(b / (m * l))).sum() / w.sum() == pytest.approx(axial_factor(b, l), rel=1e-4)
    assert axial_factor(1.0, 1.0) == pytest.approx(0.4217, abs=2e-4)  # square: torsion constant 0.1406·a⁴


@pytest.mark.parametrize(("wavelength", "n_ax"), [(None, 1), (None, 5), (None, 20), (8.0, 1), (8.0, 5), (5.0, 10)])
def test_end_correction_matches_the_thin_plate(wavelength, n_ax):
    """Uniform and alternating (slot-harmonic-like) fields: the 3D loss of the segments against the analytical
    thin-plate solution – the alternating field closes its currents within the magnet and keeps most of its 2D loss."""
    if wavelength is None:
        bdot, a_of_x = (lambda x: np.ones_like(x)), (lambda x: -x)
    else:
        k = 2 * math.pi / (wavelength * 1e-3)
        bdot, a_of_x = (lambda x: np.cos(k * (x - B_W / 2e3))), (lambda x: -np.sin(k * x) / k)
    sw = _sweep(a_of_x, depth=100.0)
    r = magnet_losses(sw, MagnetLossData(conductivity_ms_m=1.0, segments_axial=n_ax))
    p2d, p3d = _thin_plate(bdot, B_W * 1e-3, 0.1 / n_ax)
    assert r.total / r.total_2d == pytest.approx(p3d / p2d, rel=0.02)


def test_segmentation_never_increases_the_loss_of_a_uniform_field():
    sw = _sweep(lambda x: -0.1 * x)
    p = [[magnet_losses(sw, MagnetLossData(segments_width=nc, segments_axial=na)).total for na in (1, 3, 10)]
         for nc in (1, 2, 4)]
    p = np.array(p)
    assert (np.diff(p, axis=0) < 0).all() and (np.diff(p, axis=1) < 0).all()


def test_loss_map_integrals_match_the_rotation_result():
    """The material-independent integrals of the loss map give the same loss as the direct evaluation."""
    f1 = 150.0
    k = 2 * math.pi / 6e-3
    sw = _sweep(lambda x: -x * 0.05 - np.sin(k * x) / k * 0.02, f1)
    m, b = sw.model, sw.base
    lay = magnet_layout(m, b.element_groups, b.element_centroids)
    a = np.stack([s[lay.elements] for s in sw.a_steps])
    s = magnet_integrals(a, lay, b.element_areas[lay.elements] * 1e-6)
    for data in (MagnetLossData(), MagnetLossData(segments_width=3, segments_axial=4, factor=1.3)):
        direct = magnet_losses(sw, data).total
        assert data.sigma * f1**2 * effective_integral(s, lay.width_mm, m, data) == pytest.approx(direct, rel=1e-9)


def test_speed_scaling_and_density():
    sw = _sweep(lambda x: -0.1 * x, 100.0)
    data = MagnetLossData(segments_axial=3)
    r1 = magnet_losses(sw, data)
    sw.speed_rpm *= 3
    r3 = magnet_losses(sw, data)
    assert r3.total == pytest.approx(9 * r1.total, rel=1e-9)
    b = sw.base
    integral = np.nansum(r3.density * b.element_areas * 1e-6) * sw.model.depth_mm * 1e-3
    assert integral == pytest.approx(r3.total, rel=1e-9)
    assert magnet_losses(sw, replace(data, conductivity_ms_m=0.0)).total == 0.0


def test_layout_joins_layers_and_cut_magnets():
    """Two layers of one magnet (north / south half) form one piece; halves cut by the sector edges are joined."""
    from shapely.geometry import Polygon

    lower = ((-10.0, 30.0), (10.0, 30.0), (10.0, 32.5), (-10.0, 32.5))
    upper = ((-10.0, 32.5), (10.0, 32.5), (10.0, 35.0), (-10.0, 35.0))
    model = SimpleNamespace(symmetry=Symmetry("full", 360.0, 12, 2, 1), magnet_pieces=(lower, upper))
    pts = np.array([[0.0, 31.0], [0.0, 34.0], [-9.0, 31.0], [9.0, 34.0]])
    lay = magnet_layout(model, np.full(4, MAGNET_GROUP), pts)
    assert lay.n_pieces == 1 and lay.width_mm[0] == pytest.approx(20.0)
    assert lay.s[2] == pytest.approx(0.05) and lay.s[3] == pytest.approx(0.95)
    # spoke magnet on the sector edges of a 90° antiperiodic sector: half at 0°, half at 90°
    half0 = Polygon([(30, 0), (50, 0), (50, 2), (30, 2)])
    # the other half lies in the previous sector (y < 0); turned by +90° it is the piece on the 90° edge
    half1 = Polygon([(-y, x) for x, y in np.asarray(half0.exterior.coords)[:-1] * np.array([1, -1])])
    model = SimpleNamespace(symmetry=Symmetry("antiperiodic", 90.0, 3, 1, 4),
                            magnet_pieces=(tuple(half0.exterior.coords)[:-1], tuple(half1.exterior.coords)[:-1]))
    pts = np.array([[40.0, 1.0], [1.0, 40.0]])
    lay = magnet_layout(model, np.full(2, MAGNET_GROUP), pts)
    assert lay.n_pieces == 1
    assert sorted(lay.sign) == [-1.0, 1.0]


@pytest.mark.parametrize("type_id,kw", [("spmsm_halbach", {}), ("outer_spmsm_halbach", {}),
                                        ("double_spmsm_halbach", {}),
                                        ("double_spmsm_halbach", {"halbach_magnetization": "ideal"}),
                                        ("ipmsm_spoke", {})])
def test_layout_keeps_halbach_segments_at_the_sector_edge_apart(type_id, kw):
    """Halbach segments on the sector edges only touch – the loss model keeps them one segment wide (not
    joined into one magnet of twice the width: the eddy-current loss ∝ b²); cut magnets (spoke) are still joined: the
    widths of the sector model are those of the full machine."""
    import warnings

    from torqueforge.api import Model

    def widths(m):
        fm = m.femm_model()
        pts = []
        for poly in fm.magnet_pieces:  # one point inside every drawn piece stands in for the mesh elements
            c = np.mean(np.asarray(poly), axis=0)
            pts += [tuple(0.7 * np.asarray(v) + 0.3 * c) for v in poly]
        lay = magnet_layout(fm, np.full(len(pts), MAGNET_GROUP), np.array(pts))
        return sorted(set(np.round(lay.width_mm, 1).tolist()))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model(type_id).set_rotor(**kw)
        assert widths(m) == widths(m.set_femm(extent="full"))


def test_fractional_slots_per_pole_pair_use_the_rate_inside_the_period():
    """12 slots / 10 poles: the rotor field repeats only after 5 periods. Every element sees one 1-period window of
    the 5-period history (element j = window j); summed over the elements, the rate spectrum of the windows gives
    the loss of the whole history – a Fourier series of the windows would see a jump at every window end."""
    from torqueforge.femm.magnet_losses import rate_spectrum, rotor_periodic

    assert not rotor_periodic(SimpleNamespace(slots=12, pole_pairs=5))
    assert rotor_periodic(SimpleNamespace(slots=48, pole_pairs=4))
    n, k = 240, 5
    t = np.arange(n * k) / n  # 1 Hz fundamental, k periods
    x = 0.3 + 0.02 * np.cos(2 * np.pi * 2.4 * t) + 0.005 * np.sin(2 * np.pi * 12.4 * t + 0.3)
    exact = 0.5 * ((2 * np.pi * 2.4 * 0.02) ** 2 + (2 * np.pi * 12.4 * 0.005) ** 2)  # mean (dx/dt)²
    windows = x.reshape(k, n).T  # (N positions, k elements)
    spec, w = rate_spectrum(windows, periodic=False)
    assert (w[:, None] * np.abs(spec) ** 2).sum(axis=0).mean() == pytest.approx(exact, rel=0.01)
    spec, w = rate_spectrum(windows, periodic=True)  # Fourier series of the windows: spurious harmonics
    assert (w[:, None] * np.abs(spec) ** 2).sum(axis=0).mean() > 3 * exact


def test_fractional_slots_dominant_order_is_the_line_not_the_bin():
    """12 slots / 10 poles, the slot harmonic at 2.4·f₁ – the bins of one period split it over orders 2 and 3
    (and bin 0); the dominant order is found at 2.4 on the grid f₁/5 of the full repetition."""
    from torqueforge.femm.magnet_losses import dominant_window_order, rotor_period, window_rate_spectrum

    assert rotor_period(SimpleNamespace(slots=12, pole_pairs=5)) == 5
    assert rotor_period(SimpleNamespace(slots=54, pole_pairs=3)) == 1
    assert rotor_period(SimpleNamespace(slots=9, pole_pairs=4)) == 4
    n, k = 72, 5
    t = np.arange(n * k) / n
    x = 0.02 * np.cos(2 * np.pi * 2.4 * t) + 0.002 * np.sin(2 * np.pi * 7.2 * t + 0.3)
    windows = x.reshape(k, n).T  # (N positions, k elements): element j sees window j of the history
    area, seg = np.ones(k), np.zeros(k, dtype=int)
    assert dominant_window_order(windows, seg, area, 1, 5) == pytest.approx(2.4)
    bins = (np.abs(window_rate_spectrum(windows)) ** 2).sum(axis=1)
    assert int(np.argmax(bins[1:])) + 1 in (2, 3)  # the bins of one period: the line falls between them


def test_fractional_slots_rotor_iron_amplitudes():
    """Rotor iron of a fractional machine: the eddy-current integral Σ (k·B_k)² of the windows matches the history."""
    from torqueforge.femm.losses import harmonic_amplitudes

    n, k = 240, 5
    t = np.arange(n * k) / n
    bx = 1.2 + 0.05 * np.cos(2 * np.pi * 2.4 * t)
    b = np.stack([bx.reshape(k, n).T, np.zeros((n, k))], axis=-1)  # (N, k elements, 2)
    bk = harmonic_amplitudes(b, periodic=False)
    order = np.arange(len(bk))[:, None]
    assert ((order * bk) ** 2).sum(axis=0).mean() == pytest.approx(2.4**2 * 0.05**2, rel=0.01)


# ---------------------------------------------------------------------------------------------- rotor sleeve
def _ring_sweep(order: int, kind: str = "antiperiodic", f1: float = 100.0, depth: float = 100.0, n: int = 64):
    """Fake rotation of a thin ring (sector of a sleeve, R = 50 mm, t = 0.5 mm) in a travelling wave
    A_z = Â·cos(ν·θ − ω_1·t) (mechanical order ν)."""
    from torqueforge.femm.model import SLEEVE_GROUP

    span = 45.0 if kind != "full" else 360.0
    r = np.array([50.0, 50.25, 50.5])
    th = np.radians(np.linspace(0.0, span, 721))
    R, T = np.meshgrid(r, th, indexing="ij")
    nodes = np.c_[(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]
    nid = lambda i, j: i * len(th) + j
    tri = np.array([t for i in range(len(r) - 1) for j in range(len(th) - 1)
                    for t in ((nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)), (nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)))])
    p = nodes[tri]
    cen = p.mean(axis=1)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
    sym = {"antiperiodic": Symmetry("antiperiodic", 45.0, 6, 1, 8), "periodic": Symmetry("periodic", 45.0, 6, 1, 8),
           "full": Symmetry("full", 360.0, 48, 8, 1)}[kind]
    model = SimpleNamespace(symmetry=sym, depth_mm=depth, pole_pairs=4, slots=48)
    base = SimpleNamespace(element_groups=np.full(len(tri), SLEEVE_GROUP), element_centroids=cen, elements=tri,
                           nodes_unrotated=nodes, element_areas=area)
    phi = np.arctan2(cen[:, 1], cen[:, 0])
    a = [1e-3 * np.cos(order * phi - 2 * math.pi * k / n) for k in range(n)]
    return SimpleNamespace(span_el=360.0, model=model, base=base, a_steps=a, speed_rpm=f1 * 60 / 4), area


@pytest.mark.parametrize(("order", "kind"), [(4, "antiperiodic"), (52, "antiperiodic"), (8, "periodic"),
                                             (3, "full")])
def test_sleeve_travelling_wave_matches_thin_ring(order, kind):
    """Thin ring in a travelling wave: 2D loss σ·(ω·Â)²/2 per volume, end correction k(πR/(ν·l)) of its order."""
    from torqueforge.femm.sleeve import SleeveLossData, sleeve_losses

    sw, area = _ring_sweep(order, kind)
    res = sleeve_losses(sw, SleeveLossData(conductivity_ms_m=1.0))
    f1 = sw.speed_rpm / 60 * 4
    vol = area.sum() * 1e-6 * 0.1 * sw.model.symmetry.repeats
    exact_2d = 1e6 * (2 * math.pi * f1 * 1e-3) ** 2 / 2 * vol
    assert res.total_2d == pytest.approx(exact_2d, rel=5e-3)
    assert res.k_end == pytest.approx(float(mode_factor(math.pi * 50.25 / (order * 100.0))), rel=5e-3)
    sw.speed_rpm *= 2
    assert sleeve_losses(sw, SleeveLossData(conductivity_ms_m=1.0)).total == pytest.approx(4 * res.total, rel=1e-9)


def test_sleeve_net_current_of_the_ring_is_zero():
    """A uniform ∂A/∂t over the whole ring (a full model) drives no current: the ring is closed over its ends."""
    from torqueforge.femm.sleeve import SleeveLossData, sleeve_losses

    sw, _ = _ring_sweep(0, "full")
    assert sleeve_losses(sw, SleeveLossData(conductivity_ms_m=1.0)).total == pytest.approx(0.0, abs=1e-12)
