"""Conductors drawn into a slot: copper area, position inside the slot, hairpins only for parallel slots."""

import math
import os

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.model import stator_slot_section
from torqueforge.geometry.catalog import MACHINE_TYPES
from torqueforge.slot_fill import HAIRPIN, MAX_DRAWN_TURNS, ROUND, SlotSection, hairpins, round_wires


def rect_section(width=8.0, depth=30.0, yoke_up=True) -> SlotSection:
    y0 = 50.0 if yoke_up else 20.0
    return SlotSection(left=box(-width / 2, y0, 0, y0 + depth), right=box(0, y0, width / 2, y0 + depth),
                       iron=box(-20, 0, 20, 100), opening=box(-1, y0 - 2, 1, y0) if yoke_up
                       else box(-1, y0 + depth, 1, y0 + depth + 2), slot_type="parallel_slot", yoke_up=yoke_up)


@pytest.mark.parametrize("single_layer", [True, False])
def test_round_wires_have_the_copper_area_and_stay_inside_without_overlap(single_layer):
    sec = rect_section()
    fill = round_wires(sec, 10, 0.45, single_layer)
    assert fill.placed == 10
    assert fill.copper_area == pytest.approx(0.45 * sec.area / 10)
    assert math.pi * fill.width**2 / 4 == pytest.approx(fill.copper_area)
    for x, y in fill.centers:
        assert sec.slot.contains(Point(x, y).buffer(fill.width / 2 * 0.999))
    dist = np.linalg.norm(fill.centers[:, None] - fill.centers[None, :], axis=-1)
    assert dist[np.triu_indices(10, 1)].min() >= fill.width * 0.999
    if single_layer:
        assert set(fill.layers) == {0}
    else:  # top layer in the left half, bottom layer in the right one
        assert (fill.centers[fill.layers == 0, 0] < 0).all() and (fill.centers[fill.layers == 1, 0] > 0).all()
        assert (fill.layers == 0).sum() == (fill.layers == 1).sum() == 5


@pytest.mark.parametrize("yoke_up", [True, False])
@pytest.mark.parametrize(("turns", "k_cu", "single_layer"), [(60, 0.7, True), (10, 0.45, True), (1, 0.05, True),
                                                             (10, 0.45, False), (37, 0.5, True)])
def test_round_wires_lie_on_the_slot_bottom(turns, k_cu, single_layer, yoke_up):
    sec = rect_section(yoke_up=yoke_up)
    fill = round_wires(sec, turns, k_cu, single_layer)
    assert fill.placed > 0
    r = fill.width / 2
    gap = (sec.slot.bounds[3] - (fill.centers[:, 1].max() + r) if yoke_up
           else fill.centers[:, 1].min() - r - sec.slot.bounds[1])
    assert gap == pytest.approx(0.0, abs=1e-4)
    for x, y in fill.centers:
        assert sec.slot.buffer(1e-9).contains(Point(x, y).buffer(r * 0.999))


def test_round_wires_go_as_far_as_a_narrowing_slot_lets_them():
    slot = Polygon([(-6, 20), (6, 20), (2, 60), (-2, 60)])  # narrows towards the bottom at +y
    sec = SlotSection(left=slot.intersection(box(-9, 0, 0, 99)), right=slot.intersection(box(0, 0, 9, 99)),
                      iron=box(-20, 0, 20, 100), opening=box(-1, 18, 1, 20), slot_type="parallel_tooth", yoke_up=True)
    fill = round_wires(sec, 1, 0.15, True)  # Ø 7.8 mm: fits only where the slot is wide enough
    x, y = fill.centers[0]
    assert fill.width > 4
    assert sec.slot.exterior.distance(Point(x, y)) == pytest.approx(fill.width / 2, abs=1e-4)
    assert y > 35


def test_round_wires_that_do_not_fit_are_reported_at_their_true_size():
    fill = round_wires(rect_section(width=8.0), 1, 0.45, True)  # Ø 11.7 mm in an 8 mm slot
    assert fill.placed == 0 and fill.width == pytest.approx(2 * math.sqrt(0.45 * 240 / math.pi))
    many = round_wires(rect_section(), 40, 0.9, True)
    assert 0 < many.placed < 40


@pytest.mark.parametrize("yoke_up", [True, False])
@pytest.mark.parametrize("turns", [1, 2, 7, 12])
def test_hairpins_have_the_copper_area_and_an_even_clearance(turns, yoke_up):
    sec = rect_section(yoke_up=yoke_up)
    fill = hairpins(sec, turns, 0.6, turns == 1)
    assert fill.shape == HAIRPIN and fill.placed == turns and fill.max_fill is None
    assert fill.width * fill.height == pytest.approx(fill.copper_area, rel=1e-6)
    assert (fill.centers[:, 0] == 0).all()
    assert fill.width == pytest.approx(8.0 - 2 * fill.clearance, abs=1e-4)
    ys = np.sort(fill.centers[:, 1])
    if turns > 1:
        assert np.diff(ys) == pytest.approx(fill.height + fill.clearance)
    bottom = 50.0 if yoke_up else 20.0
    assert ys[0] - fill.height / 2 == pytest.approx(bottom + fill.clearance)


def test_double_layer_hairpins_top_layer_next_to_the_opening():
    for yoke_up in (True, False):
        fill = hairpins(rect_section(yoke_up=yoke_up), 8, 0.6, False)
        top, bottom = fill.centers[fill.layers == 0, 1], fill.centers[fill.layers == 1, 1]
        assert len(top) == len(bottom) == 4
        assert (top.max() < bottom.min()) if yoke_up else (top.min() > bottom.max())


def test_hairpins_in_a_rounded_slot_stay_inside_and_report_the_reachable_fill():
    slot = box(-4, 50, 4, 80).buffer(-2).buffer(2)  # corner radius 2 mm
    sec = SlotSection(left=slot.intersection(box(-9, 0, 0, 99)), right=slot.intersection(box(0, 0, 9, 99)),
                      iron=box(-20, 0, 20, 100), opening=box(-1, 48, 1, 50), slot_type="parallel_slot", yoke_up=True)
    fill = hairpins(sec, 6, 0.99, False)
    assert fill.max_fill is not None and 0.5 < fill.max_fill < 0.99
    assert fill.clearance == 0.0
    for x, y in fill.centers:
        assert sec.slot.buffer(1e-6).contains(box(x - fill.width / 2, y - fill.height / 2, x + fill.width / 2,
                                                  y + fill.height / 2))


def test_too_many_conductors_are_not_drawn():
    for layout in (round_wires, hairpins):
        fill = layout(rect_section(), MAX_DRAWN_TURNS + 1, 0.45, True)
        assert fill.not_drawn and fill.placed == 0


@pytest.mark.parametrize("type_id", sorted(MACHINE_TYPES))
def test_every_machine_type_gives_a_slot_on_the_y_axis(type_id):
    mt = MACHINE_TYPES[type_id]
    sec = stator_slot_section(type_id, core.femm_geom(Model(type_id)._inp))
    assert sec.area > 0
    assert abs(sec.slot.centroid.x) < 1e-6 and sec.slot.centroid.y > 0
    assert sec.left.centroid.x < 0 < sec.right.centroid.x
    assert sec.yoke_up == (mt.arrangement != "outer")
    assert round_wires(sec, 10, 0.45, False).placed > 0
    assert sec.opening.distance(sec.slot) < 1e-3  # its own opening; not the slots of the other stator surface
    assert sec.opening.bounds[3] - sec.opening.bounds[1] < sec.iron.bounds[3] - sec.iron.bounds[1]
    if mt.arrangement == "double" and sec.surfaces == 2:
        assert sec.opening.geom_type == "Polygon"


def test_panel_offers_hairpins_only_for_parallel_slots_and_shows_the_demo_button(monkeypatch):
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.winding_panel import WindingPanel

    panel = WindingPanel()
    panel.set_config(24, 4, 5)  # (double layer: hairpins need two layers)
    panel._tabs.setCurrentIndex(4)
    panel.set_slot_fill(rect_section(), 0.45)
    assert panel.conductor_shape == ROUND and panel.hairpin_btn.isHidden()

    panel.set_conductor_shape(HAIRPIN)
    assert panel.conductor_shape == HAIRPIN and not panel.hairpin_btn.isHidden()
    assert panel.ax_slot.collections  # drawn

    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: shown.append(a[1:]))
    panel.hairpin_btn.click()
    assert shown and "Demo" in shown[0][1]

    tapered = SlotSection(**{**rect_section().__dict__, "slot_type": "parallel_tooth"})
    panel.set_slot_fill(tapered, 0.45)  # no hairpins in a tapered slot – the choice comes back with a parallel one
    assert panel.conductor_shape == ROUND and panel.hairpin_btn.isHidden() and panel.hairpin_reason
    assert panel.wanted_conductor_shape == HAIRPIN
    panel.set_slot_fill(rect_section(), 0.45)
    assert panel.conductor_shape == HAIRPIN and not panel.hairpin_reason

    panel.set_conductor_shape(ROUND)
    assert panel.wanted_conductor_shape == ROUND and panel.hairpin_btn.isHidden()


def test_hairpins_need_a_double_layer_and_plausible_conductors():
    """No hairpins for a single-layer winding (the choice comes back with a double-layer span); thin or flat
    hairpin conductors are warned (Windings tab and Slot Fill), the table gets their size."""
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.winding_panel import WindingPanel
    from torqueforge.slot_fill import (
        DEFAULT_ENAMEL_MM,
        DEFAULT_LINER_MM,
        MAX_HAIRPIN_ASPECT,
        MIN_HAIRPIN_MM,
        hairpin_problem,
    )

    panel = WindingPanel()
    panel.set_config(24, 4, 5)  # double layer
    panel._tabs.setCurrentIndex(4)
    panel.set_slot_fill(rect_section(), 0.45)
    panel.set_conductor_shape(HAIRPIN)
    assert panel.conductor_shape == HAIRPIN
    panel.span_combo.setCurrentIndex(panel.span_combo.findData(6))  # full pitch of 24/4: single layer
    assert panel.layout.single_layer
    assert panel.conductor_shape == ROUND and panel.hairpin_reason
    assert "double-layer" in panel.hairpin_reason and panel.wanted_conductor_shape == HAIRPIN
    panel.span_combo.setCurrentIndex(panel.span_combo.findData(5))
    assert panel.conductor_shape == HAIRPIN  # (the choice comes back)

    sec = rect_section()  # 8 mm wide: N_c = 2 (4 conductors) plausible, N_c = 40 (80 conductors) far too flat
    assert panel.fill_problem(sec, 0.45, 2) == ""
    assert panel.hairpin_size() is not None and min(panel.hairpin_size()) > MIN_HAIRPIN_MM
    text = panel.fill_problem(sec, 0.45, 40)
    w, h = panel.hairpin_size()
    assert "implausible" in text and (h < MIN_HAIRPIN_MM or w / h > MAX_HAIRPIN_ASPECT)
    fill = hairpins(sec, 80, 0.45, False, DEFAULT_LINER_MM, DEFAULT_ENAMEL_MM)  # (the panel checks with insulation)
    assert hairpin_problem(fill) == text
    panel.set_conductor_shape(ROUND)
    panel.fill_problem(sec, 0.45, 2)
    assert panel.hairpin_size() is None  # (round wire: the equivalent diameter)


def test_round_wires_fill_rows_without_a_gap():
    """In a slot that narrows towards the opening, the wires fill rows from the bottom without leaving an
    empty row before the last wire (default 54/6 slot: 10 wires); the wire diameter stays that of A_Cu."""
    m = Model("ipmsm_v")
    sec = stator_slot_section("ipmsm_v", core.femm_geom(m.inputs))
    for turns, single in ((10, True), (13, True), (37, True), (7, True), (20, False)):
        fill = round_wires(sec, turns, 0.45, single)
        assert math.pi * fill.width**2 / 4 == pytest.approx(0.45 * sec.area / turns)
        for layer in set(fill.layers):
            c = fill.centers[fill.layers == layer]
            ys = np.unique(np.round(c[:, 1], 6))
            if len(ys) > 2:  # rows evenly spaced: no gap of an empty row
                gaps = np.diff(ys)
                assert gaps.max() < 1.5 * np.median(gaps), (turns, single, gaps)


# ---------------------------------------------------------------------------------------------- insulation
@pytest.mark.parametrize("single_layer", [True, False])
def test_round_wires_keep_their_copper_and_fit_with_enamel_inside_the_liner(single_layer):
    sec, liner, enamel = rect_section(), 0.25, 0.045
    fill = round_wires(sec, 10, 0.3, single_layer, liner, enamel)
    assert fill.placed == 10 and (fill.liner, fill.enamel) == (liner, enamel)
    assert fill.copper_area == pytest.approx(0.3 * sec.area / 10)  # k_Cu stays the bare-copper share
    assert math.pi * fill.width**2 / 4 == pytest.approx(fill.copper_area)
    assert fill.outer_width == pytest.approx(fill.width + 2 * enamel)
    lined = sec.slot.buffer(-liner, join_style="mitre")
    for x, y in fill.centers:
        assert lined.buffer(1e-9).contains(Point(x, y).buffer(fill.outer_width / 2 * 0.999))
    dist = np.linalg.norm(fill.centers[:, None] - fill.centers[None, :], axis=-1)
    assert dist[np.triu_indices(10, 1)].min() >= fill.outer_width * 0.999


def test_insulation_lowers_the_fill_that_fits():
    from torqueforge.slot_fill import achievable_fill

    sec = rect_section()
    bare = achievable_fill(sec, ROUND, 20, True)
    insulated = achievable_fill(sec, ROUND, 20, True, 0.25, 0.045)
    assert 0.3 < insulated < bare < 0.95
    assert round_wires(sec, 20, insulated, True, 0.25, 0.045).placed == 20
    assert round_wires(sec, 20, insulated + 0.01, True, 0.25, 0.045).placed < 20
    k = 0.5 * (insulated + bare)  # fits as bare copper, not with liner and enamel
    assert round_wires(sec, 20, k, True).placed == 20 and round_wires(sec, 20, k, True, 0.25, 0.045).placed < 20


def test_hairpins_with_enamel_and_liner():
    """Hairpins: the enamel on the rectangle and the liner along the slot – the reachable k_Cu of a rectangular
    slot in closed form, the copper of a fitting conductor unchanged."""
    from torqueforge.slot_fill import achievable_fill

    sec, liner, enamel, n = rect_section(), 0.25, 0.1, 6  # 8 × 30 mm
    k_max = n * (8 - 2 * liner - 2 * enamel) * ((30 - 2 * liner) / n - 2 * enamel) / sec.area
    assert achievable_fill(sec, HAIRPIN, n, False, liner, enamel) == pytest.approx(k_max, rel=1e-5)
    full = hairpins(sec, n, 0.95, False, liner, enamel)
    assert full.max_fill == pytest.approx(k_max, rel=1e-5) and full.clearance == 0.0
    fill = hairpins(sec, n, 0.6, False, liner, enamel)
    assert fill.max_fill is None and fill.width * fill.height == pytest.approx(fill.copper_area, rel=1e-6)
    assert fill.outer_width == pytest.approx(8 - 2 * liner - 2 * fill.clearance, abs=1e-4)
    lined = sec.slot.buffer(-liner, join_style="mitre").buffer(1e-6)
    for x, y in fill.centers:
        w, h = fill.outer_width, fill.outer_height
        assert lined.contains(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    bare = hairpins(sec, n, 0.6, False)
    assert bare.clearance > fill.clearance and bare.width * bare.height == pytest.approx(fill.width * fill.height)


def test_fill_warning_names_the_insulation():
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge.gui.winding_panel import WindingPanel
    from torqueforge.slot_fill import achievable_fill

    panel = WindingPanel()
    panel.set_config(24, 4, 6)  # full pitch: single layer, N_slot = N_c
    sec = rect_section()
    k = 0.5 * (achievable_fill(sec, ROUND, 20, True, 0.25, 0.045) + achievable_fill(sec, ROUND, 20, True))
    assert panel.fill_problem(sec, k, 20, insulation=(0.0, 0.0)) == ""
    text = panel.fill_problem(sec, k, 20, insulation=(0.25, 0.045))
    assert "slot liner 0.25 mm" in text and "enamel 0.045 mm" in text and "fit up to k_Cu" in text
    panel._tabs.setCurrentIndex(4)
    panel.set_slot_fill(sec, k, insulation=(0.25, 0.045))
    assert "Fits up to k_Cu" in panel.slot_note.text() and not panel.slot_warning.isHidden()
    assert "copper-based" in panel.slot_note.text()


def test_insulation_inputs_change_no_result():
    """Liner and enamel only enter the fit check (and the thermal slot model): R_s and the fingerprints of the FEMM
    results stay as they are – also
    for a project saved before these inputs existed."""
    from torqueforge.naming import public_name

    assert (public_name("slot_liner"), public_name("wire_enamel")) == ("slot_liner_thickness",
                                                                        "conductor_enamel_thickness")
    m = Model("ipmsm_v")
    w = m._inp["winding"]
    assert (w["slot_liner"], w["wire_enamel"]) == (0.25, 0.045)
    r_s, sig, parts = m.copper()["R_s"], core.signature_of(m._inp), core.part_signatures(m._inp)
    old = {**m._inp, "winding": {k: v for k, v in w.items() if k not in ("slot_liner", "wire_enamel")}}
    assert core.signature_of(old) == sig
    w["slot_liner"], w["wire_enamel"] = 0.5, 0.1
    assert m.copper()["R_s"] == r_s
    new = core.part_signatures(m._inp)
    # the electromagnetic results stay; the thermal model takes the liner as a resistance of the slot
    assert core.signature_of(m._inp) == sig and {k: v for k, v in new.items() if k != "thermal"} == {
        k: v for k, v in parts.items() if k != "thermal"}
