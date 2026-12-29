"""Rotor slot wedges and pole separators: material database, FEMM model, eddy-current losses, settings."""

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, build_model, default_values
from torqueforge.femm.magnet_losses import MagnetLossData, magnet_integrals, magnet_losses
from torqueforge.femm.model import MAGNET_GROUP, ROTOR_GROUPS, WEDGE_GROUP, Symmetry
from torqueforge.femm.wedge import (
    DEFAULT_WEDGE,
    WedgeLossData,
    wedge_groups,
    wedge_layout,
    wedge_loss_data,
    wedge_losses,
    wedge_material,
)
from torqueforge.materials import WEDGE_CATEGORIES, wedges
from torqueforge.winding import coil_span_options, generate_winding

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from


def test_database_is_complete_and_consistent():
    db = wedges()
    assert len(db) >= 10 and DEFAULT_WEDGE in db
    assert {m.category for m in db.values()} == set(WEDGE_CATEGORIES)
    for m in db.values():
        assert os.path.isfile(m.datasheet), m.id
        assert m.density > 0 and m.E_gpa > 0 and 0 <= m.nu < 0.5 and m.strength_mpa > 0 and m.mu_r >= 1
        assert (m.conductivity_ms_m > 0) == (m.category == "metal"), m.id  # only metals carry eddy currents
        assert m.strength_kind in ("yield", "tensile", "flexural")
        assert m.source.get("kind") and m.source.get("notes")
    assert any(m.mu_r > 1 for m in db.values())  # a magnetic wedge
    listed = [k for _, keys in wedge_groups() for k in keys]
    assert sorted(listed) == sorted([*db, "custom"])


def test_material_from_the_values():
    assert wedge_material({}).id == DEFAULT_WEDGE
    assert wedge_material({"wedge_material": "removed-material"}).id == DEFAULT_WEDGE
    m = wedge_material({"wedge_material": "cube2"})
    assert m.conductivity_ms_m == pytest.approx(12.8, rel=0.01) and m.strength_kind == "yield"
    c = wedge_material({"wedge_material": "custom", "wedge_sigma": 5.0, "wedge_mu_r": 2.0, "wedge_rho": 3000.0,
                        "wedge_E": 50.0, "wedge_nu": 0.25, "wedge_strength": 400.0})
    assert (c.conductivity_ms_m, c.mu_r, c.density, c.E_gpa, c.nu, c.strength_mpa) == (5.0, 2.0, 3000.0, 50.0, 0.25,
                                                                                         400.0)
    d = wedge_loss_data({"wedge_material": "al-6082-t6", "cal_wd": 1.5})
    assert d.sigma == pytest.approx(25e6 * 1.5) and d.nc == 1 and d.segments_axial == 1


def _model(type_id, extent="sector", **values):
    p = legacy_params(type_id)
    q, poles = p["N_slot"], 2 * p["Zp"]
    w = generate_winding(q, poles, coil_span_options(q, poles)[0][0])
    return build_model(type_id, p, w, default_values(WINDING_PARAMS + EXCITATION_PARAMS),
                       default_values(FEMM_PARAMS) | {"extent": extent} | values)


@pytest.mark.parametrize(("type_id", "extent", "pieces"), [
    ("eesm_non_salient", "sector", 4), ("eesm_non_salient", "full", 32),
    ("eesm", "sector", 2), ("eesm", "full", 8),  # sector: the two halves of a separator at the edges
])
def test_wedges_are_their_own_regions_moving_with_the_rotor(type_id, extent, pieces):
    m = _model(type_id, extent, wedge_material="magnetic-epoxy")
    labels = [lb for lb in m.sketch.labels if lb.group == WEDGE_GROUP]
    assert len(labels) == pieces == len(m.wedge_pieces)
    assert all(lb.material == "Wedge" for lb in labels)
    assert WEDGE_GROUP in ROTOR_GROUPS
    assert m.materials["Wedge"]["mu"] == pytest.approx(3.4)
    assert _model(type_id, extent).materials["Wedge"]["mu"] == 1.0  # default: non-magnetic laminate


def test_rotors_without_wedges_have_no_wedge_region():
    m = _model("ipmsm_v")
    assert not any(lb.group == WEDGE_GROUP for lb in m.sketch.labels) and not m.wedge_pieces


# --------------------------------------------------------------------------------------------- losses
B_W, H_T, Y0 = 6.0, 2.0, 80.0  # wedge width, thickness [mm], inner edge


def _sweep(group, f1=200.0, n=64):
    """Fake full-period rotation of one rectangular conductor with A_z(x, t) = −(B̂·x + slot ripple)·cos ωt."""
    nx, ny = 60, 8
    xs, ys = np.linspace(-B_W / 2, B_W / 2, nx + 1), np.linspace(Y0, Y0 + H_T, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    nid = lambda i, j: i * (ny + 1) + j
    tri = np.array([t for i in range(nx) for j in range(ny)
                    for t in ((nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)), (nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)))])
    cen = nodes[tri].mean(axis=1)
    area = np.full(len(tri), (B_W / nx) * (H_T / ny) / 2)
    corners = ((-B_W / 2, Y0), (B_W / 2, Y0), (B_W / 2, Y0 + H_T), (-B_W / 2, Y0 + H_T))
    model = SimpleNamespace(symmetry=Symmetry("full", 360.0, 12, 2, 1), depth_mm=100.0, pole_pairs=1, slots=12,
                            magnet_pieces=(corners,), wedge_pieces=(corners,))
    base = SimpleNamespace(element_groups=np.full(len(tri), group), element_centroids=cen, elements=tri,
                           nodes_unrotated=nodes, element_areas=area)
    k = 2 * math.pi / 2e-3
    x = cen[:, 0] * 1e-3
    a = [-(0.2 * x + 0.01 * np.sin(k * x) / k) * math.cos(2 * math.pi * j / n) for j in range(n)]
    return SimpleNamespace(span_el=360.0, model=model, base=base, a_steps=a, speed_rpm=f1 * 60.0)


def test_wedge_losses_are_those_of_an_unsegmented_magnet_piece():
    """Every wedge is an insulated bar: net current zero, end correction over the stack length."""
    data = WedgeLossData(conductivity_ms_m=19.4, label="Al")
    wd = wedge_losses(_sweep(WEDGE_GROUP), data)
    pm = magnet_losses(_sweep(MAGNET_GROUP), MagnetLossData(conductivity_ms_m=19.4))
    assert wd.total == pytest.approx(pm.total, rel=1e-12) and wd.total > 0
    assert wd.wedges == 1 and wd.per_wedge.shape == (1,)
    assert 0 < wd.total < wd.total_2d  # the currents close over the ends
    # uniform field: 2D loss σ·(ωB̂)²/2·b²/12 per volume (plus the small ripple part)
    exact = 19.4e6 * (2 * math.pi * 200.0 * 0.2) ** 2 / 2 * (B_W * 1e-3) ** 2 / 12 * (B_W * H_T * 1e-6 * 0.1)
    assert wd.total_2d == pytest.approx(exact, rel=0.05)
    assert not any("magnet" in w for w in wd.warnings)


def test_insulating_wedges_have_no_losses_and_the_factor_scales():
    sw = _sweep(WEDGE_GROUP)
    assert wedge_losses(sw, WedgeLossData(conductivity_ms_m=0.0)) is None
    p1 = wedge_losses(sw, WedgeLossData(conductivity_ms_m=10.0)).total
    assert wedge_losses(sw, WedgeLossData(conductivity_ms_m=10.0, factor=2.0)).total == pytest.approx(2 * p1)


def test_loss_map_integrals_match_the_rotation_result():
    from torqueforge.femm.efficiency import LossMapResult

    sw = _sweep(WEDGE_GROUP)
    m, b = sw.model, sw.base
    lay = wedge_layout(m, b.element_groups, b.element_centroids)
    a = np.stack([s[lay.elements] for s in sw.a_steps])
    s = magnet_integrals(a, lay, b.element_areas[lay.elements] * 1e-6, nc_max=1)
    lm = LossMapResult.__new__(LossMapResult)
    lm.model, lm.torque = m, np.zeros((1, 1, 1))
    lm.wedge_integrals, lm.wedge_widths = s[None, None, None], lay.width_mm
    data = WedgeLossData(conductivity_ms_m=19.4, factor=1.2)
    assert lm.wedge_losses(sw.speed_rpm, data)[0, 0, 0] == pytest.approx(wedge_losses(sw, data).total, rel=1e-9)
    assert lm.wedge_losses(sw.speed_rpm, WedgeLossData(conductivity_ms_m=0.0))[0, 0, 0] == 0.0


# --------------------------------------------------------------------------------------------- settings, mechanics
def test_material_group_only_for_rotors_with_wedges():
    from torqueforge.femm.settings import MATERIAL_GROUPS

    g = next(g for g in MATERIAL_GROUPS if g.id == "rotor_wedges")
    assert {"eesm", "eesm_non_salient", "outer_eesm_non_salient", "double_eesm"} <= set(g.types)
    assert "outer_eesm" not in g.types and "ipmsm_v" not in g.types
    assert {p.key for p in g.params} >= {"wedge_material", "wedge_sigma", "wedge_mu_r"}


def test_mechanics_take_the_mass_of_the_field_conductor():
    from torqueforge import core
    from torqueforge.api import Model
    from torqueforge.femm.mechanics import default_materials

    rho = lambda **kw: default_materials(kw)["coil"].rho
    assert rho(cu_fill_field=0.6) == rho(cu_fill_field=0.6, field_conductor="copper") == pytest.approx(5820.0)
    assert rho(cu_fill_field=0.6, field_conductor="aluminium") == pytest.approx(2100.0)
    assert rho(cu_fill_field=0.8, field_conductor="aluminium") == pytest.approx(2400.0)

    # the conductor is live for the resistance, but a stored mechanics result does not fit another conductor
    m = Model("eesm")
    sig = lambda: core.part_signature("mechanics", core.plan_of(m.inputs), core.material_values(m.inputs),
                                      m.inputs["analyses"])
    model, part = core.signature_of(m.inputs), sig()
    m.set("field_conductor", "aluminium")
    assert core.signature_of(m.inputs) == model and sig() != part


def test_mechanics_take_the_wedge_material():
    from torqueforge.femm.mechanics import default_materials

    mat = default_materials({"wedge_material": "ti-6al-4v"})["wedge"]
    assert (mat.E, mat.nu, mat.rho) == (pytest.approx(114e9), 0.34, 4430.0)


def test_sleeve_and_wedge_of_the_same_alloy_have_the_same_strength():
    """An alloy that is both a sleeve preset and a wedge material carries the lower (guaranteed minimum)
    strength in both lists."""
    from torqueforge.femm.sleeve import SLEEVE_MATERIALS

    db = wedges()
    for sleeve_key, wedge_id, strength in (("titanium", "ti-6al-4v", 828.0), ("steel", "ss-1.4301", 190.0)):
        sl, wd = SLEEVE_MATERIALS[sleeve_key], db[wedge_id]
        assert sl.strength_mpa == wd.strength_mpa == strength, sleeve_key
        assert (sl.density, sl.E_gpa, sl.nu) == (wd.density, wd.E_gpa, wd.nu), sleeve_key
