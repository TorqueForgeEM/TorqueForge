"""Iron losses in the time domain (rainflow / Lavers), the Loss Models tab and its inputs."""

import math
import pickle

import numpy as np
import pytest

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.losses import (
    C_E,
    CoreLoss,
    IronLossModel,
    LossShape,
    loss_integrals,
    principal_axes,
    rainflow_sum,
    time_domain_terms,
)

N = 72
T = np.arange(N) / N
ONES = lambda b: (1.0, 1.0, 1.0)


def _integrals(b, method, alpha=1.8):
    a = LossShape(alpha, method=method) if method != "harmonic" else alpha
    region = np.zeros(b.shape[1], dtype=int)
    return loss_integrals(b, np.ones(b.shape[1]), region, (a, a))[0]


def _alternating(peak, angle):
    x = peak * np.sin(2 * math.pi * T)
    return np.stack([x * math.cos(angle), x * math.sin(angle)], axis=-1)[:, None, :]


@pytest.mark.parametrize("angle", [0.0, 0.5, 1.3])
def test_sinusoid_gives_the_harmonic_loss(angle):
    """A sinusoidal alternating field: all three evaluations give B̂^α, B̂², B̂^1.5 (the lamination fits apply)."""
    b = _alternating(1.4, angle)
    ref = _integrals(b, "harmonic")
    assert np.allclose(ref, [1.4**1.8, 1.4**2, 1.4**1.5], rtol=1e-9)
    for method in ("rainflow", "lavers"):  # (excess: ⟨|cos|^1.5⟩ sampled at 72 positions, 1e-4)
        assert np.allclose(_integrals(b, method), ref, rtol=[1e-9, 1e-9, 2e-4])
    assert C_E == pytest.approx(8.76, abs=0.01)


def test_eddy_current_term_is_the_harmonic_sum():
    """Parseval: ⟨|dB/dt|²⟩/(2π²) is the harmonic sum Σ (k·B_k)² for any periodic field."""
    rng = np.random.default_rng(1)
    k = np.arange(1, 20)
    coef = rng.normal(size=(len(k), 3, 2)) / k[:, None, None] ** 1.5
    b = np.einsum("km,nk->nm", coef.reshape(len(k), -1),
                  np.sin(2 * math.pi * np.outer(T, k) + 0.3)).reshape(N, 3, 2)
    for method in ("rainflow", "lavers"):
        assert np.allclose(_integrals(b, method)[1], _integrals(b, "harmonic")[1], rtol=1e-9)


def test_independent_of_the_coordinate_system():
    rng = np.random.default_rng(2)
    b = rng.normal(size=(N, 5, 2)).cumsum(axis=0)
    b -= np.linspace(0, 1, N)[:, None, None] * (b[-1] - b[0])  # (closed: periodic)
    th = 0.7
    rot = np.stack([b[..., 0] * math.cos(th) - b[..., 1] * math.sin(th),
                    b[..., 0] * math.sin(th) + b[..., 1] * math.cos(th)], axis=-1)
    for method in ("rainflow", "lavers"):
        m = IronLossModel(method)
        assert np.allclose(time_domain_terms(b, 1.7, ONES, m), time_domain_terms(rot, 1.7, ONES, m), rtol=1e-9)
    assert np.allclose(np.abs(principal_axes(_alternating(1.0, 0.9))[..., 1]), 0.0, atol=1e-12)


def test_rotating_field():
    """A circular rotating field: two equal loops (2·B̂^α), the harmonic model (√2·B̂)^α."""
    b = np.stack([np.cos(2 * math.pi * T), np.sin(2 * math.pi * T)], axis=-1)[:, None, :]
    assert _integrals(b, "rainflow")[0] == pytest.approx(2.0)
    assert _integrals(b, "harmonic")[0] == pytest.approx(2 ** 0.9)


def test_rainflow_counting():
    """Closed period from its maximum: the major loop and every minor loop; an open history: half loops."""
    x = np.array([0, 5, -5, 3, -3, 4, -4, 0.0])[:, None]
    assert rainflow_sum(x, lambda r, _i: r)[0] == pytest.approx(10 + 6 + 8)
    assert rainflow_sum(x, lambda r, _i: np.ones_like(r))[0] == pytest.approx(3)
    ramp = np.array([0.0, 1.0, 2.0, 3.0])[:, None]  # one rising half loop
    assert rainflow_sum(ramp, lambda r, _i: r, periodic=False)[0] == pytest.approx(1.5)
    # several signals in lockstep: each its own count
    sig = np.stack([np.sin(2 * math.pi * T), 0.5 * np.sin(4 * math.pi * T)], axis=1)
    assert np.allclose(rainflow_sum(sig, lambda r, _i: r), [2.0, 2.0])


def test_minor_loops_rainflow_and_lavers():
    """A sinusoid with small reversals: rainflow adds Σ(ΔB_i/2)^α, Lavers the factor 1 + k_L/B̂·ΣΔB_i."""
    n = 720
    t = np.arange(n) / n
    x = np.sin(2 * math.pi * t) + 0.04 * np.sin(2 * math.pi * 15 * t)
    b = np.stack([x, 0 * x], axis=-1)[:, None, :]
    r = time_domain_terms(b, 2.0, ONES, IronLossModel("rainflow"))[0][0]
    lv = time_domain_terms(b, 2.0, ONES, IronLossModel("lavers", 0.65))[0][0]
    amp = 0.5 * (x.max() - x.min())
    tv = np.abs(np.diff(np.concatenate([x, x[:1]]))).sum()
    minor = 0.5 * (tv - 4 * amp)
    assert minor > 0
    assert lv == pytest.approx(amp**2 * (1 + 0.65 * minor / amp), rel=1e-9)
    assert amp**2 < r < lv  # (the small loops cost little: ΔB² against Lavers' linear ΔB)


def test_loss_shape_and_core_loss_carry_the_method():
    s = LossShape(1.9, method="lavers", lavers_k=0.6)
    s2 = pickle.loads(pickle.dumps(s))
    assert float(s2) == 1.9 and s2.model == IronLossModel("lavers", 0.6) and s2.factors(1.0) == (1.0, 1.0, 1.0)
    inp = core.default_inputs("spmsm")
    mat = core.material_values(inp)
    assert core.core_loss(mat).model == IronLossModel()
    assert not hasattr(core.core_loss(mat).alpha[0], "method") or core.core_loss(mat).alpha[0].method == "harmonic"
    inp["losses"]["iron_loss_method"] = "rainflow"
    alpha = core.core_loss(core.material_values(inp)).alpha
    assert all(a.method == "rainflow" for a in alpha)
    with pytest.raises(ValueError):
        IronLossModel("steinmetz")
    assert isinstance(CoreLoss.uniform(core.core_loss(mat).stator).model, IronLossModel)


def test_efficiency_map_signature_and_live_keys():
    """The harmonic method keeps the signatures of earlier maps; a time-domain method (and k_L of Lavers) changes the
    efficiency map's signature (and the short-circuit map's, whose operating points come from it) only; the single operating point evaluates it live."""
    inp = core.default_inputs("spmsm")
    inp["analyses"]["run_effmap"] = True
    base = core.part_signatures(inp)
    inp["losses"]["lavers_k"] = 0.6  # (no effect with the harmonic method)
    assert core.part_signatures(inp) == base
    inp["losses"]["iron_loss_method"] = "rainflow"
    time = core.part_signatures(inp)
    changed = {p for p in base if base[p] != time.get(p)}
    assert "effmap" in changed and changed <= {"effmap", "effmap_temps", "demag_scmap"}  # (its operating points: the map's losses)
    inp["losses"]["iron_loss_method"] = "lavers"
    lav = core.part_signatures(inp)
    inp["losses"]["lavers_k"] = 0.7
    assert core.part_signatures(inp)["effmap"] != lav["effmap"]
    assert {"iron_loss_method", "lavers_k"} <= core.LIVE_KEYS
    assert core.complete({k: v for k, v in inp.items() if k != "losses"})["losses"]["iron_loss_method"] == "harmonic"


def test_api_and_scripts(tmp_path):
    from torqueforge import scripting

    m = Model("spmsm")
    m.set_iron_loss_method("lavers", lavers_factor=0.6)
    assert (m.get("iron_loss_evaluation"), m.get("lavers_factor")) == ("lavers", 0.6)
    with pytest.raises(ValueError):
        m.set_iron_loss_method("fft")
    text = scripting.python_script(m._inp)
    assert "model.set_losses(" in text and "iron_loss_evaluation='lavers'" in text
    path = tmp_path / "m.py"
    path.write_text(text, encoding="utf-8")
    loaded = scripting.load_script_model(str(path))
    loaded = loaded[0] if isinstance(loaded, tuple) else loaded
    assert loaded.get("iron_loss_evaluation") == "lavers" and loaded.get("lavers_factor") == 0.6
    assert "model.set_value('iron_loss_evaluation', 'lavers');" in scripting.matlab_script(m._inp)
    m.set_losses(iron_loss_evaluation="harmonic")
    assert m.get("iron_loss_evaluation") == "harmonic"


def test_iron_losses_of_a_rotation_follow_the_method_live():
    """FEMM: one rotation, the three evaluations without a new run; the eddy-current part is the same (constant
    coefficients), hysteresis and excess differ."""
    from .test_femm_model import _femm_available

    if not _femm_available():
        pytest.skip("FEMM 5 not installed")
    m = Model("spmsm").set("phase_current", 60.0)
    m.set_analyses(rotation_span="full")
    m.set("stator_iron_loss_model", "bertotti")
    m.set("rotor_iron_loss_model", "bertotti")
    m.run("rotation")
    out = {}
    for method in ("harmonic", "rainflow", "lavers"):
        m.set_iron_loss_method(method)
        res = m.results
        assert res is not None and not res.stale
        out[method] = res.iron_losses
        assert res.iron_losses.method == method
    h, r, lv = (out[k].components for k in ("harmonic", "rainflow", "lavers"))
    assert r["Eddy current"] == pytest.approx(h["Eddy current"], rel=1e-4)  # (the Nyquist line: no rate)
    assert r["Excess"] < h["Excess"] and r["Hysteresis"] != pytest.approx(h["Hysteresis"], rel=1e-3)
    assert lv["Excess"] == pytest.approx(r["Excess"], rel=1e-9)
    m.close()


# ------------------------------------------------------------------------------------------------------------- GUI
@pytest.fixture
def window():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    app = qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.app import MainWindow

    win = MainWindow()
    yield win
    win.close()
    win.deleteLater()
    app.processEvents()


def test_loss_models_tab(window):
    win = window
    names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert names.index("Loss Models") == names.index("Calibration") - 1
    tab = win.tabs.widget(names.index("Loss Models"))
    # the resistance, AC losses and the iron-loss inputs live in the tab
    for w in (win._resistance_box, win._ac_box, win.loss_model_form):
        assert tab.isAncestorOf(w)
    lam = win.material_forms["stator_lamination"]
    mirror = lam.mirrors[0]
    assert tab.isAncestorOf(mirror) and "stator_k_e" in lam._hidden
    # an edit in the tab reaches the material form (project file, signatures)
    lam.set_values({"stator_steel": "custom"})
    win.on_material_changed("stator_steel")
    mirror._widgets["stator_k_e"].setValue(0.002)
    assert win.material_values()["stator_k_e"] == pytest.approx(0.002)
    # set_values of the owner (projects, grade changes) reaches the tab
    lam.set_values({"stator_k_e": 0.003})
    assert mirror.values()["stator_k_e"] == pytest.approx(0.003)
    # the calibration factors of the losses moved: the Windings box of the Calibration tab is gone
    win._update_cal_visibility()
    titles = {box.title(): box for box, _ in win._cal_boxes}
    assert titles["Windings"].isHidden() and not titles["Stator lamination"].isHidden()
    # the method: material values, the Lavers factor shown with Lavers only, round trip through the project inputs
    win.loss_model_form.set_values({"iron_loss_method": "lavers"})
    win.on_loss_model_changed("iron_loss_method")
    assert win.loss_model_form._layout.isRowVisible(win.loss_model_form._rows["lavers_k"])
    assert win.material_values()["iron_loss_method"] == "lavers"
    inp = win._collect_inputs()
    assert inp["losses"]["iron_loss_method"] == "lavers"
    win.loss_model_form.set_values({"iron_loss_method": "harmonic"})
    win._apply_inputs(inp)
    assert win.loss_model_form.values()["iron_loss_method"] == "lavers"
    # boxes of components the machine has (SPMSM: magnets, no wedges)
    boxes = {box.title(): box for box, _ in win._loss_boxes}
    assert not boxes["Magnet Losses"].isHidden() and boxes["Wedge Losses"].isHidden()


def test_project_files_keep_the_method():
    """A loss map's α carries its method and an iron-loss result its CoreLoss: both survive a project file."""
    from torqueforge.project import _classes, _decode, _encode

    arrays, memo = [], {}
    shape = LossShape(1.8, (0.5, 1.5), (1.0, 1.1), (1.0, 0.9), (1.0, 1.2), 0.97, "lavers", 0.6)
    core_loss = CoreLoss.uniform(core.core_loss(core.material_values(core.default_inputs("spmsm"))).stator,
                                 IronLossModel("rainflow"))
    node = _encode({"alpha": (shape, shape), "core": core_loss}, arrays, memo)
    back = _decode(node, arrays, {}, _classes())
    a = back["alpha"][0]
    assert isinstance(a, LossShape) and float(a) == 1.8 and a.model == IronLossModel("lavers", 0.6)
    assert a.b == (0.5, 1.5) and a.stacking == 0.97
    assert back["core"].model == IronLossModel("rainflow")
