"""Material database: the JSON files, and the fitted loss models."""

import json
import os

import numpy as np
import pytest

from torqueforge.materials import SOFT_DIR, femm_curve, laminations, soft_materials, solids
from torqueforge.materials.lossfit import classical_kc, evaluate, fit_all


def test_every_material_is_complete():
    mats = soft_materials()
    assert len(laminations()) == 30 and not solids()
    for key, m in mats.items():
        with open(os.path.join(SOFT_DIR, f"{key}.json"), encoding="utf-8") as fh:
            assert json.load(fh)["id"] == key  # the id is the file name
        assert m.density > 1000 and m.source.get("kind") and m.source.get("notes")
        assert os.path.isfile(m.datasheet), f"data sheet of {key} missing: python -m tools.matdb.build"
        h, b = m.bh_curve()
        assert h[0] == 0 and b[0] == 0 and np.all(np.diff(h) > 0) and np.all(np.diff(b) > 0)
        assert 1.5 < b.max() < 3.1 and h.max() == pytest.approx(5e5)
        if m.category == "lamination" and m.loss_data:
            assert 0 < m.thickness_mm < 1 and m.conductivity_ms_m > 0
            bert = m.loss_models["bertotti"]
            assert bert["rms_rel"] < 0.2 and 1.5 <= bert["alpha"] <= 3.0
            assert {"bertotti_classic", "steinmetz"} <= set(m.loss_models)


def test_loss_fit_recovers_known_coefficients():
    true = {"k_h": 0.02, "alpha": 1.8, "k_c": 5e-5, "k_e": 4e-4}
    data = [{"f": f, "B": [0.2, 0.5, 0.8, 1.1, 1.4], "P": [float(evaluate("bertotti", true, b, f))
                                                          for b in (0.2, 0.5, 0.8, 1.1, 1.4)]}
            for f in (50.0, 100.0, 200.0, 400.0, 1000.0)]
    fit = fit_all(data, conductivity_ms_m=2.0, thickness_mm=0.35, density=7600.0)
    b = fit["bertotti"]
    assert b["alpha"] == pytest.approx(1.8, abs=0.011) and b["rms_rel"] < 0.01
    assert b["k_c"] == pytest.approx(5e-5, rel=0.05)
    assert fit["bertotti_classic"]["k_c"] == pytest.approx(classical_kc(2.0, 0.35, 7600.0))
    assert fit["bertotti_b"]["rms_rel"] < 0.05
    s = fit["steinmetz"]
    assert evaluate("steinmetz", s, 1.0, 400.0) == pytest.approx(evaluate("bertotti", true, 1.0, 400.0), rel=0.3)


def test_losses_of_a_grade():
    m = soft_materials()["m235-35a"]
    assert m.p_at(1.5, 50.0) == pytest.approx(2.18, rel=0.02)  # ≤ 2.35 W/kg guaranteed (EN 10106)
    assert evaluate("bertotti", m.loss_models["bertotti"], 1.0, 400.0) == pytest.approx(m.p_at(1.0, 400.0), rel=0.15)


def test_femm_curve_extends_into_saturation():
    h, b = femm_curve([20, 50, 100, 1000, 10000], [0.2, 0.8, 1.2, 1.5, 1.8])
    mu0 = 4e-7 * np.pi
    assert np.all(np.diff(b) > 0) and b[-1] - mu0 * h[-1] < 1.8 + 0.3  # J stays below J_s
    assert np.interp([20, 1000], h, b) == pytest.approx([0.2, 1.5])  # measured points kept


def test_rotor_grade_brings_its_mechanical_data():
    from torqueforge import core

    assert core.lamination_mechanics("no35") == {"mech_yield": 420.0, "mech_E_iron": 200.0}
    assert core.lamination_mechanics("cofe50-750-0.35mm")["mech_yield"] == 750.0
    assert core.lamination_mechanics("m235-35a") == {"mech_E_iron": 200.0}  # no yield strength in the data
    assert core.lamination_mechanics("linear") == {}


def test_cobalt_iron_is_one_grade_per_strength_class_and_thickness():
    """Generic CoFe50 grades: stronger means harder to magnetise and more loss, thicker means more loss."""
    cofe = {k: m for k, m in laminations().items() if m.grade_class == "CoFe"}
    assert sorted(cofe) == [f"cofe50-{c}mm" for c in (
        "240-0.10", "240-0.20", "240-0.35", "240-0.50", "400-0.20", "400-0.35", "750-0.20", "750-0.35")]
    b300 = lambda k: float(np.interp(300.0, cofe[k].bh_h, cofe[k].bh_b))
    for d in ("0.20", "0.35"):
        soft, medium, strong = (cofe[f"cofe50-{c}-{d}mm"] for c in (240, 400, 750))
        assert b300(soft.id) > b300(medium.id) > b300(strong.id)
        assert soft.p_at(1.5, 400.0) < medium.p_at(1.5, 400.0) < strong.p_at(1.5, 400.0)
        assert soft.raw["yield_strength_mpa"] < medium.raw["yield_strength_mpa"] < strong.raw["yield_strength_mpa"]
    for c in ("240", "400", "750"):
        p = [m.p_at(1.5, 400.0) for k, m in cofe.items() if k.startswith(f"cofe50-{c}-")]
        assert p == sorted(p)  # (the list is in order of the thickness)


def test_lamination_list_is_grouped():
    from torqueforge.femm.materials import lamination_choices, lamination_groups
    from torqueforge.gui.widgets import _choice_tree

    groups = lamination_groups()
    assert [g[0].split(" ")[0] for g in groups] == ["M…-A", "NO…-HP", "NO", "CoFe", "Own"]
    labels = dict(lamination_choices())
    leaves = []

    def walk(nodes):
        for key, rest in nodes:
            walk(rest) if isinstance(rest, tuple) else leaves.append(key)

    walk(_choice_tree(groups, labels))
    assert sorted(leaves) == sorted(labels)  # every grade exactly once


def test_magnet_grades():
    from torqueforge.femm.materials import (
        magnet_choices,
        magnet_conductivity,
        magnet_groups,
        magnet_properties,
    )
    from torqueforge.femm.settings import magnet_loss_data
    from torqueforge.materials import magnets

    mags = magnets()
    assert len(mags) == 97 and sum(m.material == "NdFeB" for m in mags.values()) == 72
    for m in mags.values():
        assert os.path.isfile(m.datasheet) and 1.0 <= m.mu_r <= 1.2 and m.hcj >= m.hcb > 0
    # list: temperature classes, B_r shown, no manufacturer
    groups = magnet_groups()
    assert [g[0].split(" ")[0] for g in groups] == ["NdFeB", "Ferrite", "Own"]
    assert [g[0].split(" ")[0] for g in groups[0][1]] == ["N", "M", "H", "SH", "UH", "EH", "AH"]
    labels = dict(magnet_choices())
    assert "B_r 1.33 T" in labels["n42sh"]
    # the conductivity comes from the grade (⊥ to the magnetisation, 150 µΩ·cm); custom: the input
    assert magnet_conductivity("n42sh") == pytest.approx(1 / 1.5, rel=1e-3)
    assert magnet_loss_data({"magnet": "n42sh", "magnet_sigma": 5.0}).conductivity_ms_m == pytest.approx(0.6667)
    assert magnet_loss_data({"magnet": "custom", "magnet_sigma": 5.0}).conductivity_ms_m == 5.0
    assert magnet_properties({"magnet": "n42sh"})["br"] == pytest.approx(1.33)


def test_ferrite_grades():
    from torqueforge.femm.materials import magnet_choices, magnet_density, magnet_groups
    from torqueforge.femm.settings import magnet_demag_data, magnet_loss_data
    from torqueforge.materials import magnets

    fer = {k: m for k, m in magnets().items() if m.material == "Ferrite"}
    assert len(fer) == 25 and "ferrite-y30h-2" in fer and "ferrite-y10t" not in fer  # anisotropic only
    for m in fer.values():
        assert os.path.isfile(m.datasheet) and 0.3 < m.br < 0.47 and m.conductivity_ms_m == 0.0
        assert m.hcj >= m.hcb > 0
        assert m.alpha_hcj > 0 > m.alpha_br  # H_cJ rises with the temperature
    y = fer["ferrite-y30h-2"]
    assert y.br == pytest.approx(0.405) and y.hcj == pytest.approx(310e3) and y.hcb == pytest.approx(275e3)
    groups = dict(magnet_groups())
    std, high = dict(groups[next(k for k in groups if k.startswith("Ferrite"))]).values()
    assert "ferrite-y30" in std and "ferrite-y30h-2" in high and "ferrite-y30bh" in high
    assert "B_r 0.405 T" in dict(magnet_choices())["ferrite-y30h-2"]
    vals = {"magnet": "ferrite-y30h-2", "magnet_sigma": 5.0}
    assert magnet_loss_data(vals).conductivity_ms_m == 0.0  # an insulator, whatever the custom input says
    assert magnet_density(vals) == 5000.0 and magnet_density({"magnet": "custom"}) == 7500.0
    assert magnet_demag_data(vals).alpha_hcj == pytest.approx(0.27)


def _solver_errors(key: str, stacking: float = 1.0):
    """Relative error of the loss model the solver uses (LossMaterial of the default loss model) at every measured
    point of a grade: (errors with B ≤ 1.5 T, errors above)."""
    from torqueforge.femm.materials import lamination

    loss = lamination({"stator_steel": key, "stator_stacking": stacking}, "stator")[2]
    m = laminations()[key]
    lo, hi = [], []
    for c in m.loss_data:
        for b, p in zip(c["B"], c["P"], strict=True):
            if b >= 0.05 and p > 0:
                (lo if b <= 1.5 + 1e-9 else hi).append(loss.specific_loss(b, c["f"]) / p - 1)
    return np.array(lo), np.array(hi)


def test_loss_model_matches_the_data_points_above_1_5_t():
    """The solver's loss model follows the losses of the data over their full B range."""
    from torqueforge.femm.materials import lamination

    for key, m in laminations().items():
        if not m.loss_data:
            continue
        lo, hi = _solver_errors(key)
        assert np.sqrt(np.mean(lo**2)) < 0.04 and np.abs(lo).max() < 0.15, key
        if len(hi):
            assert np.sqrt(np.mean(hi**2)) < 0.03 and np.abs(hi).max() < 0.08, key
        loss = lamination({"stator_steel": key, "stator_stacking": 1.0}, "stator")[2]
        bb = np.linspace(0.02, 2.4, 300)
        for f in (1.0, 50.0, 400.0, 1000.0, 5000.0):  # rises with B everywhere, also where it extrapolates
            assert np.all(np.diff(loss.specific_loss(bb, f)) > 0), (key, f)
    # single points well above 1.5 T
    for key, f, b in (("m330-35a", 400.0, 1.6), ("no50-hp1", 1000.0, 1.6), ("cofe50-240-0.50mm", 1000.0, 1.8)):
        loss = lamination({"stator_steel": key, "stator_stacking": 1.0}, "stator")[2]
        assert loss.specific_loss(b, f) == pytest.approx(laminations()[key].p_at(b, f), rel=0.05), key


def test_loss_fit_over_b_follows_a_saturation_rise():
    """bertotti_b recovers losses whose coefficients rise above 1.3 T (as measured data do); the constant fit
    up to 1.5 T does not."""
    rise = lambda b: 1.0 + 3.0 * np.maximum(b - 1.3, 0.0) ** 2
    true = lambda b, f: (0.02 * f * b**1.8 * rise(b) + 5e-5 * (f * b) ** 2 * rise(b) ** 2
                         + 4e-4 * (f * b) ** 1.5)
    bs = np.round(np.arange(0.1, 1.95, 0.1), 2)
    data = [{"f": f, "B": [float(b) for b in bs if f < 300 or b <= 1.6],
             "P": [float(true(b, f)) for b in bs if f < 300 or b <= 1.6]} for f in (50.0, 100.0, 200.0, 400.0, 1000.0)]
    fit = fit_all(data, conductivity_ms_m=2.0, thickness_mm=0.35, density=7600.0)
    tb = fit["bertotti_b"]
    assert tb["rms_rel"] < 0.01 and tb["max_rel"] < 0.03 and tb["n_out"] == 0 and tb["b_max"] == pytest.approx(1.9)
    assert fit["bertotti"]["n_out"] > 0 and fit["bertotti"]["max_out"] > 0.1  # the constant model extrapolates
    for b, f in ((1.9, 50.0), (1.6, 1000.0)):
        assert evaluate("bertotti_b", tb, b, f) == pytest.approx(true(b, f), rel=0.03)


def test_grade_info_shows_fit_quality_and_measured_range():
    """The grade info names each loss model's fit error (flagging poor fits) and the measured B range."""
    from torqueforge.femm.materials import fit_quality

    for key, top in (("m270-50a", "1.80 T at 50 Hz"), ("cofe50-240-0.50mm", "2.00 T at 50 Hz")):  # calculated data
        text = fit_quality(laminations()[key])
        assert text.startswith("Fit to the loss data (rms / max error): over B ") and f"Loss data up to {top}" in text
        assert "constant " in text and "extrapolates" in text and "easured" not in text
    assert "poor fit" not in fit_quality(laminations()["no25"]).split(";")[0]  # over B: a good fit


def test_database_is_generic():
    """No measured series in the database: every lamination and NdFeB grade says that its values are calculated."""
    from torqueforge.materials import magnets

    for m in (*soft_materials().values(), *(m for m in magnets().values() if m.material == "NdFeB")):
        assert m.source["kind"] == "generic, calculated typical values", m.id
        assert m.raw["manufacturer"].startswith("Generic"), m.id


def test_bh_calibration_scales_only_the_polarisation():
    """k_H multiplies the field the polarisation J needs, not μ0·H: B' = J(H/k_H) + μ0·H, slope μ0 in deep
    saturation, never above J_s + μ0·H."""
    from torqueforge.femm.materials import MU0, spec_curve

    h0, b0 = spec_curve({"curve": "m330-35a"})
    h, b = spec_curve({"curve": "m330-35a", "h_scale": 0.5})
    j = lambda hh: np.interp(hh, h0, b0) - MU0 * hh  # polarisation of the data-sheet curve
    assert np.interp(100e3, h, b) == pytest.approx(j(200e3) + MU0 * 100e3, rel=1e-6)  # 2.16 T
    assert np.all(np.diff(b) > 0) and h[0] == 0 and b[0] == 0
    for scale in (0.5, 2.0):
        h, b = spec_curve({"curve": "m330-35a", "h_scale": scale})
        slope = (b[-1] - b[-2]) / (h[-1] - h[-2])
        assert slope / MU0 == pytest.approx(1.0, abs=0.05)  # not 1/k_H


def test_magnet_line_ends_at_the_knee_and_warns_above_tw_max():
    """The demagnetisation line ends at the knee H_k(T) = k·H_cJ(T), the label names the
    temperature always and warns above T_w,max."""
    from torqueforge.femm.materials import magnet_line

    h, b, label = magnet_line({"magnet": "n42", "magnet_temp": 150.0})
    hk = 0.9 * 955e3 * (1 - 0.62 / 100 * 130)
    assert h[0] == pytest.approx(-hk) and b[0] > 0.5  # 167 kA/m, not down to −H_c
    assert "knee H_k = 167 kA/m" in label and "above T_w,max = 80 °C" in label and "at 150 °C" in label
    h, b, label = magnet_line({"magnet": "n42", "magnet_temp": 20.0})
    assert "at 20 °C" in label and "T_w,max" not in label and h[0] == pytest.approx(-0.9 * 955e3)
    # a knee beyond H_c: the line ends at B = 0
    h, b, label = magnet_line({"magnet": "custom", "magnet_br": 0.4, "magnet_mu_r": 1.1, "magnet_hcj": 2000.0})
    assert b[0] == pytest.approx(0.0, abs=1e-12) and "knee" not in label


def test_custom_magnet_and_winding_inputs_have_plausible_limits():
    """Plausibility limits of the custom magnet; the hint names the right tab."""
    from torqueforge.femm.settings import MATERIAL_GROUPS, MATERIAL_PARAMS

    p = {q.key: q for q in MATERIAL_PARAMS}
    assert p["magnet_br"].maximum == 1.6 and p["magnet_mu_r"].maximum == 1.5
    assert p["magnet_alpha_br"].maximum == 0.0 and p["magnet_alpha_br"].minimum == -0.5
    info = next(g.info for g in MATERIAL_GROUPS if g.id == "stator_winding")
    assert "Losses tab" not in info and "Windings tab" in info


def test_custom_lamination_from_a_grade():
    """The custom loss data started from a grade reproduce it (helper for the Materials tab)."""
    from torqueforge.femm.materials import custom_values, lamination

    vals = custom_values("m330-35a", "stator")
    assert vals["stator_thickness"] == 0.35 and vals["stator_bh"] == "m330-35a"
    custom = lamination(vals | {"stator_steel": "custom"}, "stator")[2]
    grade = lamination({"stator_steel": "m330-35a"}, "stator")[2]
    assert custom.specific_loss(1.5, 50.0) == pytest.approx(grade.p_ref, rel=1e-6)
    assert custom.specific_loss(1.0, 400.0) == pytest.approx(laminations()["m330-35a"].p_at(1.0, 400.0), rel=0.15)
    assert custom_values("linear", "stator") == {}


def test_own_loss_data_below_the_eddy_current_loss_is_reported():
    """P_ref below the classical eddy-current loss alone: k_h = 0 – a warning instead of a silent change."""
    from torqueforge.femm.losses import CoreLoss, excess_warnings
    from torqueforge.femm.materials import lamination

    vals = {"stator_steel": "custom", "stator_thickness": 0.65, "stator_conductivity": 3.0, "stator_p_ref": 1.0}
    loss = lamination(vals, "stator")[2]
    assert loss.k_h == 0 and loss.reference_missed == pytest.approx(loss.specific_loss(1.5, 50.0))
    assert loss.specific_loss(1.5, 50.0) == pytest.approx(1.53, abs=0.01)
    ok = lamination({"rotor_steel": "m330-35a"}, "rotor")[2]
    text = " ".join(excess_warnings(CoreLoss(loss, ok)))
    assert "Stator lamination: P_ref = 1 W/kg" in text and "Rotor lamination" not in text


def test_femm_curve_has_no_double_points():
    """Measured points that fall on the points of the resampled curve but for a rounding error (evenly spaced over log H)."""
    for n in (61, 97, 400):
        h = np.geomspace(1, 5e5, n)
        hh, bb = femm_curve(h, 4e-7 * np.pi * h + 1.82 * h / (480 + h))
        assert (np.diff(hh[1:]) / hh[2:]).min() > 1e-7 and (np.diff(bb) > 0).all()
