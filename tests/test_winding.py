import math
from collections import Counter

import pytest

from torqueforge.winding import (
    coil_span_options,
    evaluate_cell,
    generate_winding,
    harmonic_analysis,
    is_balanced,
    winding_factor,
)

from .legacy import legacy_params  # the 48/8 templates the expected values were derived from


def kd(q, alpha_deg):  # distribution factor
    a = math.radians(alpha_deg)
    return math.sin(q * a / 2) / (q * math.sin(a / 2))


@pytest.mark.parametrize(
    ("slots", "poles", "y", "expected"),
    [
        (48, 8, 6, kd(2, 30)),  # q=2 full pitch: 0.9659
        (48, 8, 5, kd(2, 30) * math.sin(5 / 6 * math.pi / 2)),  # chorded 5/6: 0.9330
        (36, 4, 9, kd(3, 20)),  # q=3 full pitch: 0.9598
        (12, 10, 1, 0.9330),  # concentrated 12/10
        (9, 8, 1, 0.9452),  # concentrated 9/8
        (12, 8, 1, 0.8660),  # concentrated q=0.5
    ],
)
def test_fundamental_winding_factor(slots, poles, y, expected):
    assert winding_factor(slots, poles, y, 1) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(("slots", "poles", "y"), [(48, 8, 6), (48, 8, 5), (12, 10, 1), (36, 4, 7)])
def test_layout_is_balanced(slots, poles, y):
    w = generate_winding(slots, poles, y)
    conductors = list(w.top) + [b for b in w.bottom if b is not None]
    counts = Counter(c.phase for c in conductors)
    assert counts[0] == counts[1] == counts[2]
    # every phase has as many go as return conductors
    for ph in range(3):
        assert sum(c.sign for c in conductors if c.phase == ph) == 0


def test_single_layer_only_for_integer_full_pitch():
    assert generate_winding(48, 8, 6).single_layer
    assert not generate_winding(48, 8, 5).single_layer
    assert not generate_winding(12, 10, 1).single_layer


def test_layout_string_full_pitch():
    # slot 1 lies at 0° el., i.e. in the middle of the A+ sector (-30°..30°)
    assert generate_winding(12, 2, 6).layout_string == "A|c|c|B|B|a|a|C|C|b|b|A"


def test_coil_span_options_best_first():
    opts = coil_span_options(48, 8)
    assert opts[0][0] == 6 and opts[0][1] == pytest.approx(0.9659, abs=1e-4)
    assert [kw for _, kw in opts] == sorted((kw for _, kw in opts), reverse=True)


def test_harmonics_full_pitch_q2():
    spectrum, sigma = harmonic_analysis(48, 8, 6)
    kw = dict(spectrum)
    assert kw[5] == pytest.approx(kd(2, 5 * 30), abs=1e-6)
    assert 0 < sigma < 0.05


def test_coil_sides_get_phase_assignment():
    from torqueforge.geometry import generate_machine

    p = legacy_params("ipmsm_v")  # 48 slots, 8 poles
    w = generate_winding(48, 8, 5)
    m = generate_machine("ipmsm_v", p, full_machine=True, winding=w)
    a = m.coil_assignment()
    assert len(a) == len(m.coil_sides) == 96
    assert Counter(x["label"] for x in a) == {lbl: 16 for lbl in ("A+", "A-", "B+", "B-", "C+", "C-")}
    # each seed point lies inside its own coil side
    from shapely.geometry import Point

    assert all(cs["geometry"].contains(Point(cs["point"])) for cs in m.coil_sides)
    with pytest.raises(ValueError):
        generate_machine("ipmsm_v", p, winding=generate_winding(36, 4))


def test_matrix_cells():
    assert is_balanced(12, 16) and not is_balanced(10, 8) and not is_balanced(16, 4)
    assert evaluate_cell(48, 8).kind == "integer"
    assert evaluate_cell(12, 10).kind == "concentrated"
    assert evaluate_cell(10, 8).kind == "unbalanced"
    # only concentrated: tooth coils also for integer q, with their (low) winding factor
    c = evaluate_cell(48, 8, distributed=False)
    assert c.kind == "concentrated" and c.coil_span == 1 and 0 < c.kw < 0.3
    d = evaluate_cell(12, 10, concentrated=False)
    assert d.kind == "fractional" and d.coil_span >= 2
    assert evaluate_cell(48, 8, False, False).kind == "unselected"


def test_coil_groups_of_the_winding_diagram():
    from torqueforge.winding_plots import coil_groups

    single = coil_groups(generate_winding(36, 4, 9))  # q = 3: two groups of three coils per phase
    assert sorted(len(g) for g in single) == [3] * 6
    assert all(len({(c[2], c[3]) for c in g}) == 1 for g in single)
    double = coil_groups(generate_winding(36, 4, 8))
    assert sorted(len(g) for g in double) == [3] * 12
    assert sum(len(g) for g in coil_groups(generate_winding(12, 10, 1))) == 12


def test_connection_factors():
    from torqueforge.winding import line_current_factor, line_voltage_factor, phase_voltage_limit

    assert phase_voltage_limit(400, "star") == pytest.approx(400 / math.sqrt(3))
    assert phase_voltage_limit(400, "delta") == pytest.approx(400)
    assert line_voltage_factor("star") == pytest.approx(math.sqrt(3)) and line_voltage_factor("delta") == 1
    assert line_current_factor("delta") == pytest.approx(math.sqrt(3)) and line_current_factor("star") == 1


def test_connection_plot_all_phases():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from torqueforge.winding import generate_winding
    from torqueforge.winding_plots import plot_connection, plot_winding_diagram

    w = generate_winding(36, 6)
    for conn in ("star", "delta"):
        fig, ax = plt.subplots()
        plot_connection(ax, w, 10, 2, conn)
        texts = {t.get_text() for t in ax.texts}
        assert {"A", "B", "C"} <= texts
        assert any("star point" in t for t in texts) == (conn == "star")
        plot_winding_diagram(ax, w, (0, 1, 2), True, 1, conn)
        plt.close(fig)


def test_fractional_slot_spectrum_has_sub_and_inter_harmonics():
    spectrum, sigma = harmonic_analysis(12, 10, 1)
    kw = dict(spectrum)
    assert kw[1] == pytest.approx(0.9330, abs=1e-4)
    near = lambda nu: next(k for v, k in spectrum if abs(v - nu) < 1e-9)
    assert near(0.2) > 0.05 and near(1.4) > 0.05  # sub- and inter-harmonic
    assert sigma == pytest.approx(0.966, abs=0.002)  # literature: 96.6 %
    assert harmonic_analysis(48, 8, 6)[1] == pytest.approx(0.0284, abs=0.001)


@pytest.mark.parametrize("slots,poles", [(84, 10), (132, 2), (108, 22), (24, 4), (12, 10)])
def test_phase_belts_are_balanced(slots, poles):
    from collections import Counter

    w = generate_winding(slots, poles)
    counts = Counter((c.phase, c.sign) for c in w.top)
    assert len(set(counts.values())) == 1 or len({sum(v for (ph, _), v in counts.items() if ph == k)
                                                  for k in range(3)}) == 1


def _axes():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(16, 10))
    return plt, fig, ax


def test_connection_view_names_impossible_parallel_paths_without_covering_the_title():
    """a = 3 with the 4 coils of a 12/10 phase is no winding – the view says so with the text of
    parallel_paths_problem (inside the axes, not over the title) and gives no fractional N_s; unequal branch
    voltages (54/6, a = 9) are drawn with a = 1 and the title gives the N_s the model computes with."""
    from torqueforge.winding_plots import plot_connection

    plt, fig, ax = _axes()
    plot_connection(ax, generate_winding(12, 10, 1), 10, 3)
    warn = [t for t in ax.texts if "cannot share the 4 coils" in t.get_text()]
    assert warn and warn[0].get_transform() == ax.transData  # (in the drawing, below the title)
    title = ax.get_title()
    assert "\n" in title and "13.3" not in title and "a = 3 is no winding" in title
    plot_connection(ax, generate_winding(54, 6, 9), 10, 9)
    assert any("unequal branch voltages" in t.get_text() for t in ax.texts)
    assert "the model uses a = 9: N_s = 10 series turns" in ax.get_title()
    plot_connection(ax, generate_winding(54, 6, 9), 10, 3)
    assert "N_s = 30 series turns per phase" in ax.get_title() and not any("Drawn" in t.get_text() for t in ax.texts)
    plt.close(fig)


def test_spectrum_says_where_it_is_cut_and_keeps_the_slot_harmonics():
    """51/46 has 460 orders up to ν = 30: the first 40 are drawn plus the slot harmonics beyond them
    (ν = Q/p + 1 = 3.22, |k_w| = k_w1), and the title says so."""
    from torqueforge.winding_plots import MAX_BARS, plot_harmonics, slot_harmonic_orders

    plt, fig, ax = _axes()
    spectrum, _ = harmonic_analysis(51, 46, 1)
    plot_harmonics(ax, spectrum, 51, 46)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert len(ax.patches) > MAX_BARS and "3.22" in labels
    assert f"first {MAX_BARS} of {len(spectrum)} orders" in ax.get_title() and "slot harmonics" in ax.get_title()
    kw = dict(spectrum)
    for nu in slot_harmonic_orders(51, 46)[:2]:
        assert kw[next(v for v in kw if abs(v - nu) < 1e-9)] == pytest.approx(kw[1])
    plot_harmonics(ax, harmonic_analysis(48, 8, 6)[0], 48, 8)  # short spectrum: all of it, no note
    assert "first" not in ax.get_title()
    plt.close(fig)


def test_stator_view_is_numbered_like_the_cross_section_and_titles_fit():
    """Slot 1 next to the +x axis, numbered counter-clockwise as in the cross-section (not mirrored).
    The slot-layout title has two lines and names the layers as everywhere (top layer = go sides)."""
    from torqueforge.winding_plots import plot_slot_layout, plot_stator_winding

    plt, fig, ax = _axes()
    w = generate_winding(12, 10, 1)
    plot_stator_winding(ax, w)
    pos = {t.get_text(): t.get_position() for t in ax.texts}
    angle = lambda s: math.degrees(math.atan2(pos[s][1], pos[s][0]))
    assert angle("1") == pytest.approx(15.0) and angle("2") == pytest.approx(45.0) and angle("4") == pytest.approx(105)
    plot_slot_layout(ax, w)
    title = ax.get_title()
    assert "\n" in title and "top layer (go sides" in title and "slot opening" not in title
    plt.close(fig)
