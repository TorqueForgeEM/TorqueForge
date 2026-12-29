import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model, default_values, model_symmetry
from torqueforge.femm.model import coil_excitation
from torqueforge.femm.sketch import Sketch
from torqueforge.geometry import MACHINE_TYPES
from torqueforge.winding import coil_span_options, generate_winding

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from


@pytest.mark.parametrize(
    ("slots", "poles", "kind", "angle", "n_slots", "n_poles", "repeats"),
    [
        (48, 8, "antiperiodic", 45.0, 6, 1, 8),
        (12, 10, "antiperiodic", 180.0, 6, 5, 2),
        (9, 8, "full", 360.0, 9, 8, 1),
        (36, 4, "antiperiodic", 90.0, 9, 1, 4),
        (18, 8, "periodic", 180.0, 9, 4, 2),
    ],
)
def test_model_symmetry(slots, poles, kind, angle, n_slots, n_poles, repeats):
    s = model_symmetry(slots, poles)
    assert (s.kind, s.angle_deg, s.n_slots, s.n_poles, s.repeats) == (kind, angle, n_slots, n_poles, repeats)


def test_sketch_splits_segments_and_arcs_at_nodes():
    sk = Sketch()
    sk.line((0, 0), (10, 0))
    sk.node((4, 0))
    sk.arc((0, 0), 5, 0, 90)
    sk.finalize()
    lengths = sorted(round(math.dist(s.a, s.b), 6) for s in sk.segments)
    assert lengths == [1.0, 4.0, 5.0]  # split at x=4 and at the arc start x=5
    assert len(sk.arcs) == 1


def _model(**femm):
    p = legacy_params("spmsm")
    w = generate_winding(48, 8, 6)
    return build_model("spmsm", p, w, default_values(WINDING_PARAMS + EXCITATION_PARAMS), default_values(FEMM_PARAMS) | femm)


def test_spmsm_sector_model_topology():
    m = _model()
    labels = [lb.material for lb in m.sketch.labels]
    assert labels.count("Magnet") == 1 and labels.count("Stator iron") == 1
    assert sum(lb.startswith("Coil") for lb in labels) == 12  # 6 slots x 2 coil sides
    periodic = [n for n, b in m.boundaries.items() if b["format"] == 5]
    assert len(periodic) == 5  # shaft, rotor iron, rotor air | stator air, stator iron
    assert m.boundaries["AGE"]["format"] == 7


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
@pytest.mark.parametrize("extent", ["sector", "full"])
def test_every_rotor_type_builds_a_clean_model(type_id, extent):
    """build_model runs the region check: each closed region has exactly one label."""
    p = legacy_params(type_id)
    Q, poles = p["N_slot"], 2 * p["Zp"]
    w = generate_winding(Q, poles, coil_span_options(Q, poles)[0][0])
    m = build_model(type_id, p, w, default_values(WINDING_PARAMS + EXCITATION_PARAMS), default_values(FEMM_PARAMS) | {"extent": extent})
    mats = [lb.material for lb in m.sketch.labels]
    assert "Rotor iron" in mats and "Stator iron" in mats
    if type_id in ("ipmsm_v", "ipmsm_double_v", "ipmsm_spoke"):
        assert "Magnet" in mats
    if type_id in ("eesm", "eesm_non_salient"):
        assert "Field +" in mats and "Field -" in mats and m.field_excitation["J"] > 0


def test_interior_magnets_point_into_their_pole():
    m = build_model("ipmsm_v", legacy_params("ipmsm_v"), generate_winding(48, 8, 6),
                    default_values(WINDING_PARAMS + EXCITATION_PARAMS), default_values(FEMM_PARAMS))
    pole_axis = 22.5  # first pole of the 45° sector (north)
    for lb in m.sketch.labels:
        if lb.material == "Magnet":
            # radial component positive, tangential component towards the pole axis
            assert math.cos(math.radians(lb.magdir - pole_axis)) > 0
            side = math.degrees(math.atan2(lb.y, lb.x)) - pole_axis
            assert math.sin(math.radians(lb.magdir - pole_axis)) * side < 0


def test_full_model_has_no_periodic_boundaries():
    m = _model(extent="full")
    assert m.symmetry.kind == "full"
    assert all(b["format"] in (0, 6) for b in m.boundaries.values())


def test_coil_excitation_turns_and_density():
    p = legacy_params("spmsm")
    w = generate_winding(48, 8, 6)  # single layer
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"turns_per_coil": 10, "current_peak": 50.0, "parallel_paths": 1}
    e = coil_excitation(p, w, exc)
    assert e["turns_per_side"] == 5  # one coil side (10 turns) fills both slot halves
    assert e["turns_per_coil"] == 10 and e["coils_per_phase"] == 8
    assert e["turns_per_phase"] == 80 == 48 * 10 / 6  # N_s = Q·N_slot/(6a)
    assert e["J_peak"] == pytest.approx(5 * 50 / e["coil_side_area_mm2"])
    e2 = coil_excitation(p, generate_winding(48, 8, 5), exc | {"parallel_paths": 4})  # double layer: N_slot = 2·N_c
    assert e2["turns_per_side"] == 10 and e2["turns_per_coil"] == 10 and e2["turns_per_slot"] == 20
    assert e2["coils_per_phase"] == 16 and e2["turns_per_phase"] == 40 and e2["parallel_ok"]
    assert e2["J_peak"] == pytest.approx(10 * 50 / 4 / e2["coil_side_area_mm2"])
    # 16 branches of one coil: the coils differ in phase (unequal branch voltages); a = 3 shares no 16 coils
    assert not coil_excitation(p, generate_winding(48, 8, 5), exc | {"parallel_paths": 16})["parallel_ok"]
    with pytest.raises(ValueError, match="cannot share the 16 coils"):
        coil_excitation(p, generate_winding(48, 8, 5), exc | {"parallel_paths": 3})


def test_parallel_path_options_follow_winding_theory():
    from torqueforge.winding import parallel_path_options, phase_branches

    assert parallel_path_options(generate_winding(48, 8, 6)) == [1, 2, 4]  # single layer: a | p
    assert parallel_path_options(generate_winding(48, 8, 5)) == [1, 2, 4, 8]  # double layer: a | 2p
    assert parallel_path_options(generate_winding(12, 10, 1)) == [1, 2]  # t = 1, Q/t even: a | 2t
    assert parallel_path_options(generate_winding(9, 8, 1)) == [1]
    w = generate_winding(54, 6, 8)
    for a in parallel_path_options(w):
        branches = phase_branches(w, a, phase=1)
        assert len(branches) == a and len({len(b) for b in branches}) == 1


def _femm_available() -> bool:
    from torqueforge.femm.locate import load_pyfemm

    try:
        load_pyfemm()
    except (ImportError, RuntimeError):
        return False
    return Path(r"C:\femm-qt\bin").exists() or shutil.which("femm_headless") is not None


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_stacking_factor_is_the_femm_lamination_fill():
    """The stacking factor is the FEMM lamination fill of the steel: without it FEMM takes a full stack (1.0), a
    thinner stack carries less flux."""
    from torqueforge.femm.runner import solve

    p = legacy_params("spmsm")
    w = generate_winding(48, 8, 6)
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"current_peak": 0.0}

    def psi(k, keep_library=False):
        st = default_values(FEMM_PARAMS) | {"stator_steel": "m270-35a", "rotor_steel": "m270-35a",
                                            "stator_stacking": k, "rotor_stacking": k}
        m = build_model("spmsm", p, w, exc, st)
        if keep_library:
            for name in ("Stator iron", "Rotor iron"):
                m.materials[name].pop("lam_fill")
        res, f = solve(m)
        f.close()
        return abs(res.flux_linkage[0])

    full = psi(1.0, keep_library=True)
    assert psi(1.0) == pytest.approx(full, rel=1e-9)
    assert psi(0.9) < full * 0.995


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_spmsm_solve_with_femm():
    from torqueforge.femm.runner import solve

    p = legacy_params("spmsm")
    w = generate_winding(48, 8, 6)
    st = default_values(FEMM_PARAMS)
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"current_peak": 0.0}
    res, f = solve(build_model("spmsm", p, w, exc, st))
    f.close()
    assert abs(res.torque_nm) < 0.5  # no-load: only cogging
    psi_a, psi_b, psi_c = res.flux_linkage
    assert psi_a == pytest.approx(-0.3356, rel=0.02)  # 80 turns, checked against the gap field
    assert psi_b == pytest.approx(psi_c, rel=1e-3)
    assert 0.9 < res.gap_br.max() < 1.3


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_ipmsm_reluctance_torque_with_femm():
    """V magnets moved close to the surface: magnet flux reaches the gap and the torque maximum lies
    in the field-weakening direction (reluctance torque), as expected for an IPM."""
    from torqueforge.femm.runner import solve

    p = legacy_params("ipmsm_v") | {"r_apex": 56.0, "l_barrier": 6.0}
    w = generate_winding(48, 8, 6)
    torque = {}
    for phi in (-90.0, -60.0):
        exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"angle_ref": "phase_a", "phase_angle": phi, "current_peak": 50.0}
        res, f = solve(build_model("ipmsm_v", p, w, exc, default_values(FEMM_PARAMS)))
        f.close()
        torque[phi] = res.torque_nm
    assert torque[-90.0] > 20
    assert torque[-60.0] > torque[-90.0] * 1.1


@pytest.mark.femm
@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_eesm_field_winding_creates_flux_with_femm():
    from torqueforge.femm.runner import solve

    p = legacy_params("eesm")
    w = generate_winding(48, 8, 6)
    exc = default_values(WINDING_PARAMS + EXCITATION_PARAMS) | {"current_peak": 0.0, "field_turns": 100, "field_current": 10.0}
    res, f = solve(build_model("eesm", p, w, exc, default_values(FEMM_PARAMS)))
    f.close()
    assert abs(res.flux_linkage[0]) > 0.1  # field flux on the phase-A axis (pole centre)
    assert res.flux_linkage[1] == pytest.approx(res.flux_linkage[2], rel=1e-2)


def test_field_plot_outlines_split_rotor_and_stator():
    import numpy as np

    from torqueforge.femm.plots import model_outlines

    m = _model()
    rotor, stator = model_outlines(m)
    p = legacy_params("spmsm")
    r_rotor, r_bore = p["r_iron_out"] + p["magnet_thickness"], p["R_in"]
    assert rotor and stator
    assert max(np.hypot(*ln.T).max() for ln in rotor) <= (r_rotor + r_bore) / 2 + 1e-6
    assert min(np.hypot(*ln.T).min() for ln in stator) >= (r_rotor + r_bore) / 2 - 1e-6
    radii = np.concatenate([np.hypot(*ln.T) for ln in rotor])
    assert np.isclose(radii, r_rotor, atol=1e-6).any()  # magnet surface
    assert np.isclose(radii, p["r_in"], atol=1e-6).any()  # shaft


@pytest.mark.parametrize("zp", [2, 3, 4, 5, 7, 9])
@pytest.mark.parametrize("extent", ["sector", "full"])
@pytest.mark.parametrize("notch", [(1.2, 1.0), (2.0, 0.5), (0.8, 1.5)])
def test_spoke_notch_models_build(zp, extent, notch):
    """The surface notch of the spoke rotor cuts through the rotor surface: no iron sliver under its opening, so
    every air region is labelled and both sector edges carry the same nodes (failed e.g. for 10 poles)."""
    if extent == "full" and zp > 4:
        pytest.skip("full models of many poles are slow to build")
    p = legacy_params("ipmsm_spoke")
    p |= {"N_slot": 12 * zp, "Zp": zp, "w_notch": notch[0], "d_notch": notch[1],
          "tooth_width": p["tooth_width"] * p["N_slot"] / (12 * zp)}  # the teeth keep their share of the pitch
    m = build_model("ipmsm_spoke", p, generate_winding(12 * zp, 2 * zp),
                    default_values(WINDING_PARAMS + EXCITATION_PARAMS), default_values(FEMM_PARAMS) | {"extent": extent})
    assert m.sketch.region_report() == []


def test_material_groups_feed_the_model():
    from torqueforge.femm.settings import MATERIAL_GROUPS, MATERIAL_PARAMS

    keys = [p.key for p in MATERIAL_PARAMS]
    assert len(keys) == len(set(keys))  # one editor per material parameter
    assert {"stator_steel", "rotor_steel", "magnet", "shaft", "winding_conductor"} <= set(keys)
    assert all(g.regions for g in MATERIAL_GROUPS)
    m = _model(stator_steel="linear", stator_mu_r=1500.0, rotor_steel="m400-50a", magnet="custom",
               magnet_br=1.1, magnet_mu_r=1.1, shaft="1010 Steel (hot rolled)")
    # every lamination carries its stacking factor as FEMM lamination fill (here the default 0.97)
    assert m.materials["Stator iron"] == {"mu": 1500.0, "Hc": 0.0, "J": 0.0, "lam_fill": 0.97}
    assert m.materials["Rotor iron"] == {"curve": "m400-50a", "lam_fill": 0.97}
    assert m.materials["Magnet"]["mu"] == 1.1
    assert m.materials["Shaft"] == {"library": "1010 Steel (hot rolled)"}
    # a database grade brings its own B–H curve; custom: the B–H curve of any database material
    m2 = _model(stator_steel="m400-50a", rotor_steel="custom", rotor_bh="cofe50-240-0.35mm")
    assert m2.materials["Stator iron"] == {"curve": "m400-50a", "lam_fill": 0.97}
    assert m2.materials["Rotor iron"] == {"curve": "cofe50-240-0.35mm", "lam_fill": 0.97}
    m3 = _model(stator_stacking=0.93, rotor_stacking=0.95)
    assert m3.materials["Stator iron"]["lam_fill"] == 0.93 and m3.materials["Rotor iron"]["lam_fill"] == 0.95


def test_lamination_grade_couples_bh_curve_and_loss_data():
    from torqueforge.femm.materials import DEFAULT_LAMINATION, lamination, laminations
    from torqueforge.femm.settings import core_loss

    assert DEFAULT_LAMINATION in laminations()
    for key, g in laminations().items():
        bh, mu_r, loss = lamination({"stator_steel": key}, "stator")
        assert bh == g.bh and mu_r is None and loss.kh_fit is not None and loss.kc_fit is not None
        # the fitted coefficients (default: over B) reproduce the measured loss at 1.5 T / 50 Hz
        assert loss.kb is not None and loss.specific_loss(1.5, 50.0) == pytest.approx(loss.p_ref, rel=0.08)
        constant = lamination({"stator_steel": key, "stator_loss_model": "bertotti"}, "stator")[2]
        assert constant.kb is None and constant.specific_loss(1.5, 50.0) == pytest.approx(loss.p_ref, rel=0.3)
        classic = lamination({"stator_steel": key, "stator_loss_model": "bertotti_classic"}, "stator")[2]
        if g.material.conductivity_ms_m > 0:
            assert classic.k_c == pytest.approx(math.pi**2 * loss.conductivity_ms_m * 1e6 * (loss.thickness_mm * 1e-3)
                                                ** 2 / (6 * loss.density), rel=1e-3)
    core = core_loss({"stator_steel": "m270-35a", "rotor_steel": "m800-50a", "rotor_stacking": 0.95})
    assert core.stator.thickness_mm == 0.35 and core.rotor.thickness_mm == 0.5
    assert core.rotor.specific_loss(1.5, 50) > 2.0 * core.stator.specific_loss(1.5, 50)  # 6.3 vs 2.4 W/kg
    assert core.rotor.stacking == 0.95 and core.stator.stacking == 0.97
    # linear / custom: the loss data as entered
    bh, mu_r, loss = lamination({"rotor_steel": "linear", "rotor_mu_r": 900.0, "rotor_p_ref": 6.0}, "rotor")
    assert bh is None and mu_r == 900.0 and loss.p_ref == 6.0


@pytest.mark.skipif(not _femm_available(), reason="FEMM 5 not installed")
def test_femm_material_library_curves():
    from torqueforge.femm.materials import bh_curve, laminations, library, magnet_line

    lib = library()
    assert "1010 Steel (hot rolled)" in lib
    for g in laminations().values():
        h, b = bh_curve(g.bh)
        assert len(h) > 10 and np.all(np.diff(b) > 0) and 1.5 < b.max() < 3.0  # saturating steel curves (500 kA/m)
    assert laminations()["m270-35a"].loss.thickness_mm == pytest.approx(0.35)
    h, b, _ = magnet_line({"magnet": "n42"})
    assert h[0] == pytest.approx(-0.9 * 955e3) and b[0] > 0.1  # ends at the knee 0.9·H_cJ, before H_c
    assert b[-1] == pytest.approx(1.33, rel=0.01)  # B_r of N42


def test_component_highlight_regions():
    from torqueforge.dimensions import region_dims
    from torqueforge.femm.settings import MATERIAL_GROUPS
    from torqueforge.geometry.machine import generate_machine

    for type_id in ("spmsm", "eesm", "synrm"):
        mach = generate_machine(type_id, legacy_params(type_id) | {"sleeve": True}, num_poles=2)
        for g in MATERIAL_GROUPS:
            if g.types is None or type_id in g.types:
                dims = region_dims(mach, g.regions, g.title)
                assert dims and dims[0].kind == "region" and dims[0].geom.area > 0, (type_id, g.id)

def _arrangement_model(type_id, **settings):
    p = legacy_params(type_id)
    Q, poles = p["N_slot"], 2 * p["Zp"]
    w = generate_winding(Q, poles, coil_span_options(Q, poles)[0][0])
    return build_model(type_id, p, w, default_values(WINDING_PARAMS + EXCITATION_PARAMS),
                       default_values(FEMM_PARAMS) | settings)


def test_outer_runner_rotates_the_outer_side_of_its_air_gap_element():
    m = _arrangement_model("outer_spmsm", rotor_angle=5.0)
    assert m.arrangement == "outer"
    assert [(a["name"], a["rotor_inside"]) for a in m.ages] == [("AGE", False)]
    assert (m.boundaries["AGE"]["ia"], m.boundaries["AGE"]["oa"]) == (0.0, 5.0)
    # the stator yoke lies inside the slots (slots open at R_out)
    p = legacy_params("outer_spmsm")
    assert m.yoke_band[0] == p["R_in"] and m.yoke_band[1] < p["R_out"]


def test_double_rotor_has_two_air_gaps_and_series_windings_on_both_stator_sides():
    m = _arrangement_model("double_spmsm")
    assert [(a["name"], a["rotor_inside"]) for a in m.ages] == [("AGE", True), ("AGE2", False)]
    outer = [cs for cs in m.coil_sides if cs.material.endswith(" o")]
    inner = [cs for cs in m.coil_sides if not cs.material.endswith(" o")]
    assert len(outer) == len(inner) > 0
    assert all(cs.group >= 20 for cs in outer) and all(cs.group < 20 for cs in inner)
    e = m.excitation
    # same ampere-turns on both sides, current density from the own coil-side area
    assert e["J_peak_outer"] * outer[0].area_mm2 == pytest.approx(e["J_peak"] * inner[0].area_mm2)
    assert m.materials["Coil A+ o"]["J"] == pytest.approx(e["phase_J_outer"][0])


def test_double_eesm_has_two_field_windings_in_series():
    m = _arrangement_model("double_eesm")
    assert {"Field +", "Field -", "Field o+", "Field o-"} <= set(m.materials)
    fe = m.field_excitation
    # same ampere-turns per pole in both rotors
    assert fe["J"] * fe["side_area_mm2"] == pytest.approx(fe["J_outer"] * fe["side_area_outer_mm2"])


def _yokeless(type_id="double_spmsm"):
    p = legacy_params(type_id)
    return p | {"stator_type": "yokeless", "N_slot": 12, "Zp": 4,
                "tooth_width": p["tooth_width"] * p["N_slot"] / 12}  # the teeth keep their share of the pitch


@pytest.mark.parametrize("extent", ["sector", "full"])
@pytest.mark.parametrize("type_id", ["double_spmsm", "double_ipmsm_v", "double_synrm", "double_eesm"])
def test_yokeless_segmented_stator_builds_a_clean_model(type_id, extent):
    p = _yokeless(type_id)
    w = generate_winding(12, 8, 1)  # tooth coils
    m = build_model(type_id, p, w, default_values(WINDING_PARAMS + EXCITATION_PARAMS),
                    default_values(FEMM_PARAMS) | {"extent": extent})
    labels = [lb for lb in m.sketch.labels if lb.material == "Stator iron"]
    # one label per tooth segment (sector: the cut teeth at both edges count separately)
    assert len(labels) == (12 if extent == "full" else m.symmetry.n_slots + 1)
    assert not any(cs.material.endswith(" o") for cs in m.coil_sides)  # one winding through the slots
    assert m.yoke_band[0] > m.yoke_band[1]  # no yoke
    assert len(m.ages) == 2


def test_calibration_and_magnet_temperature_enter_the_model():
    """k_H scales the B–H curve of its lamination (H × k_H), B_r follows temperature and k_Br."""
    from torqueforge.femm.materials import MU0, magnet_properties

    ref = _model(magnet="custom", magnet_br=1.2, magnet_mu_r=1.05)
    cal = _model(magnet="custom", magnet_br=1.2, magnet_mu_r=1.05, cal_bh_stator=2.0,
                 magnet_temp=120.0, magnet_alpha_br=-0.1, cal_br=0.95)
    assert cal.depth_mm == pytest.approx(ref.depth_mm)
    assert cal.materials["Stator iron"].get("h_scale") == 2.0 and "h_scale" not in cal.materials["Rotor iron"]
    br = 1.2 * (1 - 0.001 * 100) * 0.95
    assert cal.materials["Magnet"]["Hc"] == pytest.approx(br / (MU0 * 1.05))
    assert ref.materials["Magnet"]["Hc"] == pytest.approx(1.2 / (MU0 * 1.05))
    m = magnet_properties({"magnet": "custom", "magnet_br": 1.2, "magnet_temp": 20.0})
    assert m["br"] == pytest.approx(1.2) and m["factor"] == pytest.approx(1.0)


def test_iron_loss_build_factor():
    from torqueforge.femm.losses import LossMaterial

    a = LossMaterial("x", 0.5, 2.0, 7650.0, 3.0)
    b = LossMaterial("x", 0.5, 2.0, 7650.0, 3.0, factor=1.5)
    assert b.specific_loss(1.5, 50.0) == pytest.approx(1.5 * a.specific_loss(1.5, 50.0))
    assert b.scale == pytest.approx(1.5 * a.scale)


def test_field_units_without_field_current_at_the_operating_point():
    """The maps take the field levels up to I_f,max – also when the operating point has I_f = 0: the current density
    per ampere of both field windings of a double rotor (their own coil areas) is the same as with I_f > 0."""
    from torqueforge import core
    from torqueforge.api import Model
    from torqueforge.femm.runner import field_units

    def units(i_f):
        m = Model("double_eesm").set("field_current", i_f)
        inp = m._inp
        model = build_model(m.type_id, core.params(inp), m.winding, core.excitation_values(inp), core.femm_values(inp))
        return field_units(model)

    with_field, without = units(10.0), units(0.0)
    assert set(with_field) == set(without) and any(k.startswith("Field o") for k in without)
    for name, u in with_field.items():
        assert without[name] == pytest.approx(u, rel=1e-9), name


def test_no_room_for_the_field_coil():
    """A rotor without room for its field coils: the window shows its values (a division by zero ended the update),
    the copper losses name the reason."""
    from torqueforge.femm.copper import field_loss_coefficient
    from torqueforge.femm.model import field_excitation, field_side_area

    geom = legacy_params("eesm") | {"coil_width": 0.0}
    assert field_side_area("eesm", geom) == 0
    exc = default_values(EXCITATION_PARAMS) | {"field_mode": "turns_current", "field_turns": 100, "field_current": 10.0}
    assert field_excitation(exc, 0.0)["J"] == 0
    with pytest.raises(ValueError, match="no room for the field coils"):
        field_loss_coefficient("eesm", geom, exc, 100.0)
