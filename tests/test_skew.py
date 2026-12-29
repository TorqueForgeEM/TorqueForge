"""Rotor step skew: inputs, the slices of the FEMM runs (jobs and the merge of their results), the axial magnet
segments, the 3D model – and with FEMM: the cogging torque of a skew by one slot pitch."""

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm import skew
from torqueforge.femm.settings import analysis_plan
from torqueforge.geometry.catalog import skew_magnet_segments, skew_offsets


def test_offsets_and_magnet_segments():
    assert skew_offsets({"skew_steps": 1, "skew_angle": 5.0}) == ()
    assert skew_offsets({"skew_steps": 3, "skew_angle": 0.0}) == ()
    assert skew_offsets({"skew_steps": 4, "skew_angle": 8.0}) == pytest.approx((-3.0, -1.0, 1.0, 3.0))
    sk = {"skew_steps": 3, "skew_angle": 6.0}
    assert skew_magnet_segments(sk, 1) == 3 and skew_magnet_segments(sk, 6) == 6 and skew_magnet_segments(sk, 4) == 3
    assert skew_magnet_segments(sk, 5) == 6 and skew_magnet_segments(sk, 8) == 9  # the nearest multiple
    assert skew_magnet_segments({}, 4) == 4


def test_model_and_plan():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model("ipmsm_v").set_stator(rotor_skew_steps=3, rotor_skew_angle=6.0)
    assert m.femm_model().skew_offsets == pytest.approx((-2.0, 0.0, 2.0))
    assert core.material_values(m.inputs)["magnet_seg_axial"] == 3  # the magnets are cut at the steps
    base = analysis_plan({"run_rotation": True})
    skewed = analysis_plan({"run_rotation": True, "skew_slices": 3})
    assert skewed["solutions"] == 3 * base["solutions"] and skewed["counts"]["rotation"] == 3 * base["counts"]["rotation"]
    assert m.plan()["skew_slices"] == 3


@dataclass
class _Job:
    rotor: float
    text: str = ""


@dataclass
class _Res:
    torque: np.ndarray
    flux_linkage: np.ndarray
    b: np.ndarray = field(default_factory=lambda: np.zeros(1))


def test_slices_turn_the_rotor_and_merge():
    model = type("M", (), {"skew_offsets": (-2.0, 0.0, 2.0)})()
    calls = []

    def make():
        jobs = [_Job(10.0), _Job(20.0)]
        k = len(calls)
        calls.append(k)

        def assemble(r, seconds):
            return _Res(np.array([float(x) for x in r]), np.array([[float(x)] * 3 for x in r]), np.full(1, k))

        return jobs, assemble

    jobs, asm = skew.skewed(model, make, skew.combine_sweep)
    assert [j.rotor for j in jobs] == [8.0, 18.0, 10.0, 20.0, 12.0, 22.0]  # the same jobs, the rotor turned
    out = asm([1, 2, 3, 4, 5, 6], 0.0)
    assert np.allclose(out.torque, [3.0, 4.0]) and np.allclose(out.flux_linkage[:, 0], [3.0, 4.0])
    assert out.b[0] == 1 and len(out.skew_slices) == 3  # fields of the middle slice, the slices kept
    unskewed = type("M", (), {"skew_offsets": ()})()
    jobs, _ = skew.skewed(unskewed, make, skew.combine_sweep)
    assert [j.rotor for j in jobs] == [10.0, 20.0]


def test_loss_map_ripple_from_the_mean_curve():
    @dataclass
    class LM:
        torque: np.ndarray
        torque_ripple: np.ndarray
        torque_steps: np.ndarray
        psi_d: np.ndarray
        psi_q: np.ndarray
        integrals: np.ndarray
        magnet_integrals: object = None
        sleeve_integrals: object = None
        wedge_integrals: object = None

    def lm(phase):
        steps = np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False) + phase)[None, None, None, :]
        return LM(np.zeros((1, 1, 1)), np.ptp(steps, axis=-1), steps, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)),
                  np.ones((1, 1, 1, 3, 3)) * (1 + phase))

    out = skew.combine_lossmap([lm(0.0), lm(np.pi)])  # opposite ripples cancel
    assert out.torque_ripple[0, 0, 0] == pytest.approx(0.0, abs=1e-12)
    assert out.integrals[0, 0, 0, 0, 0] == pytest.approx(1 + np.pi / 2)


def _maps(kind: str, scale: float):
    """A flux map of the given grid (polar / dq) with fluxes scaled by ``scale`` (one slice)."""
    from torqueforge.femm.fluxmap import FluxMapResult, PolarFluxMap

    model = type("M", (), {"pole_pairs": 3})()
    if kind == "polar":
        cur, gam = np.linspace(0.0, 10.0, 4), np.linspace(-90.0, 90.0, 5)
        ii, gg = np.meshgrid(cur, np.radians(gam), indexing="ij")
        i_d, i_q = -ii * np.sin(gg), ii * np.cos(gg)
        args = {"currents": cur, "gammas": gam}
        cls = PolarFluxMap
    else:
        ids, iqs = np.linspace(-10.0, 10.0, 5), np.linspace(0.0, 10.0, 4)
        i_d, i_q = np.meshgrid(ids, iqs, indexing="ij")
        args = {"i_d": ids, "i_q": iqs}
        cls = FluxMapResult
    psi_d, psi_q = scale * (0.1 + 0.002 * i_d), scale * 0.004 * i_q
    torque = 1.5 * 3 * (psi_d * i_q - psi_q * i_d)
    return cls(model=model, rotor_angle_mech=0.0, current_unit="A", psi_d=psi_d, psi_q=psi_q, torque=torque,
               psi_abc=np.zeros(psi_d.shape + (3,)), flux_linkage_per_turn=False, solve_seconds=1.0, i_rated=10.0,
               **args)


@pytest.mark.parametrize("kind", ["polar", "dq"])
def test_flux_maps_of_the_slices_are_averaged(kind):
    """ψ_d0, ψ_q0 and torque0 are properties of the flux maps (dataclasses.replace refused them): the map
    of a skewed rotor is the mean of the slices' maps, the no-load values follow from it."""
    from torqueforge.femm.fluxmap import FieldFluxMaps, angle_sweep_from_maps

    slices = [_maps(kind, s) for s in (0.9, 1.0, 1.4)]
    out = skew.combine_map(slices)
    assert type(out) is type(slices[0])
    assert np.allclose(out.psi_d, np.mean([m.psi_d for m in slices], axis=0))
    assert np.allclose(out.torque, np.mean([m.torque for m in slices], axis=0))
    assert out.psi_d0 == pytest.approx(0.1 * 1.1) and out.torque0 == pytest.approx(0.0)
    assert out.mtpa_at(10.0)["torque"] > 0 and angle_sweep_from_maps(out).psi_d0 == pytest.approx(0.11)
    field = skew.combine_map([FieldFluxMaps(maps=[m, m], i_f=np.array([0.0, 1.0]), field_unit="A") for m in slices])
    assert len(field.maps) == 2 and field.maps[-1].psi_d0 == pytest.approx(0.11)


def test_current_angle_sweep_of_the_slices_is_averaged():
    from torqueforge.femm.fluxmap import angle_sweep_from_maps

    sweeps = [angle_sweep_from_maps(_maps("polar", s), n=7) for s in (1.0, 2.0)]
    out = skew.combine_map(sweeps)
    assert out.psi_d0 == pytest.approx(0.15) and np.allclose(out.psi_d, 1.5 * sweeps[0].psi_d)


def test_skew_warning_when_the_slices_share_the_cogging_phase():
    """12 slots / 10 poles, five steps over one slot pitch (30°): the slices are 6° = one cogging period apart."""
    offs = lambda n, a: skew_offsets({"skew_steps": n, "skew_angle": a})
    assert skew.reduction(offs(5, 30.0), 6.0) == pytest.approx(1.0)
    msg = skew.skew_warning(12, 10, offs(5, 30.0))
    assert "cogging torque" in msg and "6°" in msg
    assert skew.skew_warning(12, 10, offs(5, 6.0)) == "" and skew.skew_warning(12, 10, offs(3, 30.0)) == ""
    assert skew.reduction(offs(5, 6.0), 6.0) == pytest.approx(0.0, abs=1e-12)
    assert skew.skew_warning(54, 6, offs(3, 20.0)) and "slot harmonics" in skew.skew_warning(54, 6, offs(3, 20.0))
    assert skew.skew_warning(54, 6, offs(3, 360.0 / 54)) == "" and skew.skew_warning(54, 6, ()) == ""


def test_demag_slices_join_the_positions():
    from torqueforge.femm.demag import DemagCase

    def case(v):
        return DemagCase(name="noload", i_d=0.0, i_q=0.0, hpar=np.full((2, 5), v, dtype=np.float32), psi_d=v,
                         psi_q=0.0, torque=v)

    c, full = skew.combine_demag([(case(1.0), "full"), (case(2.0), None), (case(3.0), None)])
    assert c.hpar.shape == (6, 5) and c.psi_d == pytest.approx(2.0) and full == "full"
    model = type("M", (), {"skew_offsets": (-1.0, 1.0)})()
    assert np.allclose(skew.rotor_angles(model, np.array([0.0, 5.0])), [-1.0, 4.0, 1.0, 6.0])


def test_every_slice_keeps_its_fields():
    """The field views can show any slice: the single position keeps every slice's solution (on the middle slice's
    mesh when it is the same), the map analyses every slice's field pictures – each at its own rotor angle (the
    points are noted before a slice's jobs are turned)."""
    from torqueforge.femm.snapshots import FieldSnapshot, FieldSnapshots

    @dataclass
    class Full:
        torque_nm: float
        flux_linkage: np.ndarray
        b_vectors: np.ndarray
        model: object = None
        elements: np.ndarray = field(default_factory=lambda: np.arange(6).reshape(2, 3))
        info: dict = field(default_factory=dict)
        field_flux_linkage: object = None

    model = type("M", (), {"skew_offsets": (-2.0, 0.0, 2.0)})()
    slices = [Full(float(k), np.zeros(3), np.full((2, 2), k, dtype=float), model) for k in range(3)]
    out = skew.combine_static(slices)
    assert out.torque_nm == pytest.approx(1.0) and len(out.skew_statics) == 3
    assert [s.b_vectors[0, 0] for s in out.skew_statics] == [0.0, 1.0, 2.0]  # each slice its own field
    assert all(s.elements is slices[1].elements for s in out.skew_statics)  # one mesh

    @dataclass
    class Map:
        psi_d: np.ndarray
        model: object
        fields: object = None

    def kept(k):
        snap = FieldSnapshot(label=f"no load {k}", rotor_angle_mech=10.0, torque=0.0, i_d=0.0, i_q=0.0,
                             b_vec=np.full((2, 2), k, dtype=np.float32))
        return FieldSnapshots(base=None, snapshots=[snap])

    out = skew.combine_map([Map(np.full(2, float(k)), model, kept(k)) for k in range(3)])
    assert len(out.fields.slices) == 3
    assert [f.snapshots[0].rotor_angle_mech for f in out.fields.slices] == pytest.approx([8.0, 10.0, 12.0])
    assert out.fields.snapshots[0].label == "no load 1" and out.fields.snapshots[0].rotor_angle_mech == 10.0
    plain = skew.combine_map([Map(np.zeros(2), model, None) for _ in range(3)])  # nothing kept: no slices
    assert plain.fields is None


def test_3d_model_shows_the_turned_segments_and_magnet_halves():
    pytest.importorskip("shapely")
    from torqueforge3d import build_model3d
    from torqueforge3d.surface import surface_mesh

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model("ipmsm_v").set_stator(rotor_skew_steps=3, rotor_skew_angle=6.0)
    s = surface_mesh(build_model3d(m.femm_model(), end_space=0.0), magnet_segments=(1, 3))
    assert sorted({round(b.ang, 6) for b in s.bodies}) == pytest.approx([-2.0, 0.0, 2.0])
    assert {"Magnet (N half)", "Magnet (S half)"} <= set(s.legend)


# ------------------------------------------------------------------------------------------------ with FEMM
@pytest.mark.femm
def test_skew_by_one_slot_pitch_cancels_the_cogging_torque(tmp_path):
    from .test_femm_model import _femm_available

    if not _femm_available():
        pytest.skip("FEMM not available")
    out = {}
    for steps, angle in ((1, 0.0), (3, 360.0 / 54)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Model("ipmsm_v").set_stator(rotor_skew_steps=steps, rotor_skew_angle=angle)
            m.set_analyses(run_rotation=False, run_open_circuit=True, open_circuit_span="sixth",
                           open_circuit_steps_per_60deg=24)
            r = m.run(workdir=str(tmp_path))
        out[steps] = r.open_circuit
    assert np.ptp(out[3].torque) < 0.15 * np.ptp(out[1].torque)
    assert len(out[3].skew_slices) == 3
    assert np.allclose(np.mean([s.torque for s in out[3].skew_slices], axis=0), out[3].torque)


def _skewed_rotation(speed: float = 1500.0):
    """A rotation of a rotor skewed in three slices (sinusoidal flux linkages shifted per slice), merged as a run."""
    from types import SimpleNamespace

    from torqueforge.femm.runner import SweepResult

    model = SimpleNamespace(pole_pairs=2, skew_offsets=(-2.0, 0.0, 2.0))
    base = SimpleNamespace(model=model, flux_linkage_per_turn=False)
    ang = np.arange(24) * 15.0

    def one(shift):
        psi = 0.1 * np.cos(np.radians(ang[:, None] + shift - np.array([0.0, 120.0, 240.0])))
        return SweepResult(base=base, angle_el=ang, rotor_angle_mech=ang / 2, torque=np.full(24, 1.0 + shift),
                           flux_linkage=psi, currents=np.zeros((24, 3)), current_unit="A", b_steps=[], b_vec_steps=[],
                           span_el=360.0, speed_rpm=speed, solve_seconds=1.0)

    return skew.combine_sweep([one(-4.0), one(0.0), one(4.0)])


@pytest.mark.parametrize("kind", ["flux_linkage", "back_emf", "line_voltage"])
def test_voltage_and_flux_linkage_of_every_slice(kind):
    """Flux linkage, phase and line voltage of a skewed rotor: every slice's curves (its three phases) drawn hidden,
    one greyed-out legend entry per slice – a click on it shows them; the voltages at the speed of the rotation."""
    from matplotlib.figure import Figure

    from torqueforge.femm import analysis, plots
    from torqueforge.gui import plot_toolbar

    sw = _skewed_rotation()
    sw.speed_rpm = 3000.0  # (set live in the window: the slices follow)
    fig = Figure()
    ax = fig.add_subplot()
    getattr(plots, f"plot_{kind}")(ax, sw)
    leg = ax.get_legend()
    texts = {t.get_text(): t for t in leg.get_texts()}
    labels = [f"slice {k + 1} ({o:+.3g}° mech.)" for k, o in enumerate((-2.0, 0.0, 2.0))]
    for label in labels:
        lines = plot_toolbar._artists_of(fig, label)
        assert len(lines) == 3 and not any(line.get_visible() for line in lines)
        assert texts[label].get_alpha() == plots.LEGEND_HIDDEN_ALPHA
    assert texts[next(t for t in texts if not t.startswith("slice"))].get_alpha() is None  # (the mean: shown)
    y = np.array(plot_toolbar._artists_of(fig, labels[0])[0].get_ydata())
    _, psi = sw.skew_slices[0].flux_linkage_full_period()
    ref = {"flux_linkage": psi, "back_emf": analysis.back_emf(psi, 2, 3000.0)}
    ref["line_voltage"] = ref["back_emf"] - np.roll(ref["back_emf"], -1, axis=1)
    np.testing.assert_allclose(y, ref[kind][:, 0], atol=1e-12)


def test_torque_of_every_slice_hidden_by_default():
    """The torque of a skewed rotor: one curve per slice, hidden, its legend entry greyed out until clicked."""
    from matplotlib.figure import Figure

    from torqueforge.femm import plots
    from torqueforge.gui import plot_toolbar

    sw = _skewed_rotation()
    fig = Figure()
    ax = fig.add_subplot()
    plots.plot_torque(ax, sw)
    texts = {t.get_text(): t for t in ax.get_legend().get_texts()}
    for k, o in enumerate((-2.0, 0.0, 2.0)):
        label = f"slice {k + 1} ({o:+.3g}° mech.)"
        (line,) = plot_toolbar._artists_of(fig, label)
        assert not line.get_visible() and texts[label].get_alpha() == plots.LEGEND_HIDDEN_ALPHA
        np.testing.assert_allclose(line.get_ydata()[:-1], sw.skew_slices[k].torque)
    assert all(t.get_alpha() is None for name, t in texts.items() if not name.startswith("slice"))


def test_unskewed_voltage_has_no_slice_entries():
    from matplotlib.figure import Figure

    from torqueforge.femm import plots

    sw = _skewed_rotation()
    sw.skew_slices = None
    fig = Figure()
    ax = fig.add_subplot()
    plots.plot_back_emf(ax, sw)
    assert not any(t.get_text().startswith("slice") for t in ax.get_legend().get_texts())
