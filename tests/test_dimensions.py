import math

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torqueforge.dimensions import dimensions, draw_dimensions
from torqueforge.geometry import default_params
from torqueforge.geometry.catalog import MACHINE_TYPES, outer_gap_radius, stator_params_for
from torqueforge.geometry.machine import generate_machine
from torqueforge.plotting import plot_machine


def _points(d):
    if d.kind in ("linear", "radius"):
        return [d.p1, d.p2]
    if d.kind == "angle":
        return [d.center]
    if d.kind in ("outline",):
        return d.path
    if d.kind == "callout":
        return [d.p1]
    return []


@pytest.mark.parametrize("type_id", list(MACHINE_TYPES))
def test_every_visible_parameter_has_a_dimension(type_id):
    p = default_params(type_id)
    m = generate_machine(type_id, p, num_poles=1)
    mt = MACHINE_TYPES[type_id]
    keys = [q.key for q in stator_params_for(type_id)] + [q.key for q in mt.rotor_params
                                                         if q.visible is None or q.visible(p)]
    r_max = p["R_out"] * 1.01
    if mt.arrangement != "inner":  # outer rotor: up to its outer radius
        r_max = max(m.rotor["iron"].bounds[2], outer_gap_radius(type_id, p)) * 1.01
    for key in keys:
        dims = dimensions(m, key)
        assert dims, key
        for d in dims:
            for x, y in _points(d):
                assert math.isfinite(x) and math.isfinite(y), key
                assert math.hypot(x, y) <= r_max, key  # inside the machine
    assert dimensions(m, "no_such_parameter") == []


def test_dimension_lengths_match_the_parameters():
    m = generate_machine("ipmsm_v", default_params("ipmsm_v"), num_poles=1)
    length = lambda d: math.dist(d.p1, d.p2)
    for key in ("h_m", "w_web", "l_barrier_in"):
        (d,) = dimensions(m, key)
        assert length(d) == pytest.approx(m.params[key], rel=1e-6), key
    (d,) = dimensions(m, "r_apex")
    assert math.hypot(*d.p2) == pytest.approx(m.params["r_apex"])
    m = generate_machine("eesm", default_params("eesm"), num_poles=1)
    for key in ("H_s0", "H_s1", "H_s2", "B_s0", "pole_width", "pole_depth"):
        (d,) = dimensions(m, key)
        assert length(d) == pytest.approx(m.params[key], rel=1e-6), key
    (d,) = dimensions(m, "air_gap")
    assert length(d) == pytest.approx(m.params["air_gap"], rel=1e-6)


def test_draw_dimensions_keeps_the_view():
    m = generate_machine("synrm", default_params("synrm"), num_poles=1)
    fig, ax = plt.subplots()
    plot_machine(m, ax)
    lim = ax.get_xlim(), ax.get_ylim()
    artists = draw_dimensions(ax, dimensions(m, "Dicke_1") + dimensions(m, "Zp") + dimensions(m, "num_layers"))
    ax.set_xlim(lim[0])
    ax.set_ylim(lim[1])
    fig.canvas.draw()
    assert len(artists) > 5
    for a in artists:
        a.remove()
    np.testing.assert_allclose(ax.get_xlim(), lim[0])
    plt.close(fig)


def test_yokeless_stator_parameters_have_dimensions():
    p = default_params("double_spmsm") | {"stator_type": "yokeless", "N_slot": 12, "Zp": 4}
    m = generate_machine("double_spmsm", p, num_poles=2)
    for q in stator_params_for("double_spmsm"):
        if q.visible is None or q.visible(p):
            assert dimensions(m, q.key), q.key
