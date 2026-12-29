"""Field pictures kept by the map analyses (flux maps, current angle sweep, loss maps, demagnetisation): the choice of
the characteristic points, the project file and the Fields tab."""

import math
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.runner import _FieldKeeper, _Point
from torqueforge.femm.snapshots import FieldSnapshot, FieldSnapshots

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _Study:
    """What the keeper needs of a FemmStudy (no FEMM): rated current, units, the mesh, J per element."""

    amplitude, current_unit, field_value, field_unit = 10.0, "A", None, ""

    def __init__(self, base):
        self.base, self._local = base, threading.local()

    def field_base(self, candidate=None):
        return self.base

    def j_elements(self, groups, phase, scale, field=1.0):
        return np.full(len(groups), scale, dtype=np.float32)


def _base(m=3):
    return SimpleNamespace(element_groups=np.zeros(m, int), model=None, n_elements=m)


def _keep(points):
    """Offer ``points`` (i_d, i_q, torque) to a keeper (as the workers do: only where it wants them)."""
    keeper = _FieldKeeper(_Study(_base()))
    for k, (i_d, i_q, torque) in enumerate(points):
        pt = _Point(k, i_d, i_q, 0.0, 0.0, math.hypot(i_d, i_q) / 10.0)
        if keeper.wants(pt, torque):
            keeper.offer(pt, torque, np.full((3, 2), float(k)), np.full(3, float(k)))
    return keeper.result()


def test_characteristic_points_of_a_dq_map():
    """No load, the largest torque up to Î (MTPA at Î), the largest torque of the map, the strongest field weakening;
    the same i_d from another angle (last digits differ) does not beat the pure d-axis current."""
    i_rated = 10.0
    pts = []
    for i_d in (-15.0, 0.0, 15.0):
        for i_q in (0.0, 7.5, 15.0):
            torque = 2.0 * i_q * (1 - 0.02 * i_d)  # reluctance torque: negative i_d helps
            # i_d from the current angle of the point (as the map does): -15.000000000000002 at 45°
            amp, g = math.hypot(i_d, i_q), math.atan2(-i_d, i_q)
            pts.append((-amp * math.sin(g), amp * math.cos(g), torque))
    fs = _keep(pts)
    by = {s.label.split(":")[0]: s for s in fs.snapshots}
    assert list(by) == ["No load", "Max. torque up to Î_max", "Max. torque of the map", "Strongest field weakening"]
    assert by["Max. torque up to Î_max"].i_d == pytest.approx(0.0) and by["Max. torque up to Î_max"].i_q == 7.5  # |I| ≤ Î
    assert (by["Max. torque of the map"].i_d, by["Max. torque of the map"].i_q) == pytest.approx((-15, 15))
    weak = by["Strongest field weakening"]
    assert weak.i_d == pytest.approx(-15) and abs(weak.i_q) < 1e-12
    assert "i_d = -15, i_q = 0 A" in weak.label  # no -0 or 1e-15
    assert by["No load"].label == "No load: T = 0 Nm"
    np.testing.assert_array_equal(weak.b_vec, 0.0)  # the field of that point (the first one offered)
    assert weak.j == pytest.approx([1.5] * 3)  # J of its current
    assert i_rated == _Study.amplitude


def test_a_map_up_to_the_rated_current_names_its_peak_once():
    """Current angle sweep at Î: the largest torque is the MTPA point – one entry, not twice."""
    fs = _keep([(0.0, 0.0, 0.0)] + [(-10 * math.sin(math.radians(g)), 10 * math.cos(math.radians(g)),
                                     20 * math.cos(math.radians(g - 20))) for g in (0, 20, 40, 60, 90)])
    labels = [s.label.split(":")[0] for s in fs.snapshots]
    assert labels == ["No load", "Max. torque up to Î_max", "Strongest field weakening"]
    assert fs.snapshots[1].i_d == pytest.approx(-10 * math.sin(math.radians(20)))


def test_load_cases_are_all_kept_and_survive_the_project_file():
    from torqueforge import project

    keeper = _FieldKeeper(_Study(_base()))
    for k, (name, i_d) in enumerate((("No load", 0.0), ("Overcurrent", -20.0), ("Short circuit", -50.0))):
        keeper.offer(_Point(k, i_d, 0.0, 1.5, 0.0, abs(i_d) / 10, label=name), 0.1 * k, np.ones((3, 2)), None,
                     {"b_mean": np.ones(3, np.float32), "b_max": np.ones(3, np.float32)})
    fs = keeper.result()
    assert [s.label.split(":")[0] for s in fs.snapshots] == ["No load", "Overcurrent", "Short circuit"]
    assert fs.snapshots[1].rotor_angle_mech == 1.5 and fs.has_period
    # a project file stores the classes (the mesh here is no result class: only the snapshots)
    fs.base = None
    back = project.results_from_bytes(project.results_to_bytes(fs))
    assert back.labels == fs.labels and back.snapshots[2].b_vec.dtype == np.float32
    assert back.snapshots[0].b_mean == pytest.approx(1.0)


@pytest.fixture(scope="module")
def app():
    qt = pytest.importorskip("PySide6.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])


def _fields(period: bool) -> FieldSnapshots:
    """Two solutions on a two-element mesh (a full model)."""
    base = SimpleNamespace(
        nodes_unrotated=np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
        elements=np.array([[0, 1, 2], [0, 2, 3]]), element_groups=np.array([0, 0]),
        element_areas=np.array([50.0, 50.0]), element_centroids=np.array([[6.7, 3.3], [3.3, 6.7]]),
        h_vectors=None, mu_elements=None, b_vectors=None, model=SimpleNamespace(symmetry=SimpleNamespace(kind="full")))
    snaps = [FieldSnapshot(label=f"Point {k}: T = {k} Nm", rotor_angle_mech=0.0, torque=float(k), i_d=0.0, i_q=float(k),
                           b_vec=np.array([[0.5 + k, 0.0], [0.0, 1.0]], np.float32), a=np.array([0.0, 1e-3], np.float32),
                           j=np.zeros(2, np.float32), b_mean=np.array([0.4, 0.9]) if period else None,
                           b_max=np.array([0.6, 1.2]) if period else None) for k in range(2)]
    return FieldSnapshots(base=base, snapshots=snaps, positions=12 if period else 1)


def test_fields_tab_shows_the_kept_solutions(app):
    """The map analyses get a view with a point menu (the quantities as for one position, a loss map also the mean
    and largest |B| over the period); no animation; the point last shown in a view is shown again."""
    from torqueforge.gui.results_panel import VIEW_AS, VIEW_LM, ResultsPanel

    p = ResultsPanel()
    p.outline_check.setChecked(False)
    p.study = SimpleNamespace(angle_sweep=SimpleNamespace(fields=_fields(False)),
                              lossmap=SimpleNamespace(fields=_fields(True)), model=None)
    p.view_combo.addItems([VIEW_AS, VIEW_LM])
    p.view_combo.setCurrentText(VIEW_AS)
    p._draw_field_view()
    quantities = lambda: [p.quantity_combo.itemData(k) for k in range(p.quantity_combo.count())]
    assert p.point_combo.count() == 2 and not p.point_combo.isHidden()
    assert quantities() == ["B", "H", "A", "J"]
    assert p.slider.isHidden() and p.play_btn.isHidden()
    p.point_combo.setCurrentIndex(1)
    assert p.field_view.data.values[0] == pytest.approx(1.5) and "Point 1" in p.field_view.data.title
    p.view_combo.setCurrentText(VIEW_LM)
    assert quantities() == ["B", "H", "A", "J", "B_mean", "B_max"] and p.point_combo.currentIndex() == 0
    p.quantity_combo.setCurrentIndex(p.quantity_combo.findData("B_max"))
    assert p.field_view.data.values == pytest.approx([0.6, 1.2]) and "12 positions" in p.field_view.data.title
    p.view_combo.setCurrentText(VIEW_AS)
    assert p.point_combo.currentIndex() == 1 and p.quantity_combo.currentData() == "B"  # no period values here
