import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from torqueforge.gui.field_view import FieldData, FieldView


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _square(values):
    nodes = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    elements = np.array([[0, 1, 2], [0, 2, 3]])
    return FieldData(key="B", nodes=nodes, elements=elements, values=np.asarray(values, float), label="|B|", unit="T",
                     regions=np.array(["lower", "upper"]), extra={"B_r": (np.array([0.1, -0.2]), "T")})


def test_click_reads_the_element_value(app):
    fv = FieldView()
    fv.show(_square([0.5, 1.5]))
    fv._readout_at(8.0, 2.0)  # lower-right triangle
    assert "0.5 T" in fv.readout.text() and "lower" in fv.readout.text() and "B_r = 0.1 T" in fv.readout.text()
    fv._readout_at(2.0, 8.0)
    assert "1.5 T" in fv.readout.text() and "upper" in fv.readout.text()
    fv._readout_at(20.0, 20.0)
    assert "outside" in fv.readout.text()


def test_colour_limits_are_kept_per_quantity_and_reset_by_auto(app):
    fv = FieldView()
    fv.show(_square([0.5, 1.5]))
    assert fv.coll.get_clim() == (0.5, 1.5)
    fv.max_spin.setValue(1.0)
    assert fv.coll.get_clim() == (0.5, 1.0)
    fv.show(_square([0.2, 1.9]))  # same quantity, new values (e.g. next rotor position): limits stay
    assert fv.coll.get_clim() == (0.5, 1.0)
    fv._auto()
    assert fv.coll.get_clim() == (0.2, 1.9)


def test_node_values_are_recovered_exactly_from_element_means():
    from torqueforge.gui.results_panel import nodal_average

    rng = np.random.default_rng(0)
    xs, ys = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7))
    nodes = np.column_stack([xs.ravel(), ys.ravel()])
    from matplotlib.tri import Triangulation

    el = Triangulation(nodes[:, 0], nodes[:, 1]).triangles
    a = rng.normal(size=len(nodes))
    got = nodal_average(el, None, a[el].mean(axis=1), len(nodes))
    np.testing.assert_allclose(got, a, atol=1e-6)


def test_values_above_the_upper_limit_use_the_over_colour(app):
    from matplotlib.colors import to_rgba

    from torqueforge.gui.field_view import OVER_COLOR

    fv = FieldView()
    fv.show(_square([0.5, 1.5]))
    fv.max_spin.setValue(1.0)
    assert fv.coll.get_cmap()(np.inf) == to_rgba(OVER_COLOR)
    fv.coll.update_scalarmappable()
    assert tuple(fv.coll.get_facecolors()[1]) == pytest.approx(to_rgba(OVER_COLOR))


def test_flux_lines_follow_the_vector_potential(app):
    d = _square([0.5, 1.5])
    d.a_nodes = np.array([0.0, 1.0, 1.0, 0.0])
    fv = FieldView()
    fv.lines_check.setChecked(True)
    fv.lines_spin.setValue(5)
    fv.show(d)
    assert fv._contours is not None and len(fv._contours.levels) == 5


def test_field_quantities_from_one_solution():
    """|H| and the radial/tangential read-out from the H vectors; A in mWb/m; J signed; ranges symmetric."""
    from types import SimpleNamespace

    from torqueforge.gui.results_panel import _quantity_ranges, _quantity_values

    base = SimpleNamespace(element_centroids=np.array([[10.0, 0.0], [0.0, 10.0]]))
    step = {"b": np.array([1.0, 0.5]), "b_vec": np.array([[1.0, 0.0], [0.0, 0.5]]),
            "h": np.array([[3e5, 4e5], [0.0, -2e5]]), "a": np.array([0.01, -0.02]), "j": np.array([5.0, -2.0])}
    h, extra = _quantity_values(base, step, "H")
    assert h == pytest.approx([500.0, 200.0])
    assert extra["H_r"][0] == pytest.approx([300.0, -200.0])
    assert extra["H_θ"][0] == pytest.approx([400.0, 0.0])
    a, _ = _quantity_values(base, step, "A")
    assert a == pytest.approx([10.0, -20.0])
    rng = _quantity_ranges([step])
    assert rng["J"]["auto"] == (-5.0, 5.0) and rng["A"]["abs"] == pytest.approx(0.02)
    old = dict(step, h=None)  # results of an older version
    assert _quantity_values(base, old, "H")[0] is None


def test_field_coil_labels_follow_the_femm_rule():
    """CCW side of a north pole is F+, the sides alternate around the rotor."""
    from torqueforge.geometry import default_params, generate_machine
    from torqueforge.plotting import field_coil_signs

    for t in ("eesm", "outer_eesm", "double_eesm"):
        m = generate_machine(t, default_params(t), num_poles=2)
        signs = field_coil_signs(m)
        assert signs and {s for *_, s in signs} == {1, -1}
        first = min(signs, key=lambda s: np.arctan2(s[1], s[0]))  # CW side of the first (north) pole
        assert first[2] == -1


def test_dragging_the_range_bar_redraws_the_field_once_it_rests(app):
    """Big models: while a handle is dragged only the bar and the number fields follow; the field once released."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    fv = FieldView()
    fv.resize(800, 500)
    fv.show(_square([0.0, 2.0]))
    bar = fv.range_bar
    bar.resize(400, 30)

    def mouse(kind, x):
        ev = QMouseEvent(kind, QPointF(x, 15), QPointF(x, 15), Qt.MouseButton.LeftButton,
                         Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        getattr(bar, {QMouseEvent.Type.MouseButtonPress: "mousePressEvent", QMouseEvent.Type.MouseMove:
                      "mouseMoveEvent", QMouseEvent.Type.MouseButtonRelease: "mouseReleaseEvent"}[kind])(ev)

    x_hi = bar._x(bar.hi)
    mouse(QMouseEvent.Type.MouseButtonPress, x_hi)
    for x in np.linspace(x_hi, x_hi - 150, 20):
        mouse(QMouseEvent.Type.MouseMove, x)
    assert fv.max_spin.value() < 2.0  # the number field follows the handle
    assert fv.coll.get_clim()[1] == 2.0  # … the field not yet
    mouse(QMouseEvent.Type.MouseButtonRelease, x_hi - 150)
    assert fv.coll.get_clim()[1] == pytest.approx(fv.max_spin.value(), abs=1e-3)


def test_mean_flux_density_over_one_electrical_period():
    """Per-element mean and largest |B| over a full-period rotation (end point excluded: plain mean), none for a
    1/6 period; the CSV rows name the iron regions for the utilisation."""
    from types import SimpleNamespace

    from torqueforge.femm.model import ROTOR_IRON_GROUP, STATOR_IRON_GROUP
    from torqueforge.femm.report import _b_period_rows
    from torqueforge.femm.runner import SweepResult

    n = 8
    t = np.arange(n) / n
    b = [np.array([1.5 * abs(np.sin(np.pi * x)), 0.8, 2.0 * x]) for x in t]  # three elements
    model = SimpleNamespace(yoke_band=(50.0, 60.0), r_yoke_inner=50.0)
    base = SimpleNamespace(element_groups=np.array([STATOR_IRON_GROUP, STATOR_IRON_GROUP, ROTOR_IRON_GROUP]),
                           element_centroids=np.array([[55.0, 0.0], [45.0, 0.0], [20.0, 0.0]]),
                           element_areas=np.array([1.0, 2.0, 3.0]), model=model)
    sw = SweepResult(base=base, angle_el=t * 360, rotor_angle_mech=t * 90, torque=np.zeros(n),
                     flux_linkage=np.zeros((n, 3)), currents=np.zeros((n, 3)), current_unit="A", b_steps=b,
                     b_vec_steps=[], span_el=360.0, speed_rpm=1000.0, solve_seconds=0.0)
    mean, peak = sw.b_period_stats()
    assert mean == pytest.approx([np.mean([1.5 * abs(np.sin(np.pi * x)) for x in t]), 0.8, 2.0 * np.mean(t)])
    assert peak == pytest.approx([1.5, 0.8, 2.0 * t[-1]])
    rows = _b_period_rows(sw)
    assert [r[2] for r in rows] == ["stator yoke", "stator teeth", "rotor iron"]
    assert float(rows[1][6]) == pytest.approx(0.8)
    from dataclasses import replace

    sixth = replace(sw, span_el=60.0)
    assert sixth.b_period_stats() is None and _b_period_rows(sixth) == []


def test_period_quantities_only_for_a_rotation(app):
    """Mean and max |B| over the period are quantities of the rotation views (second menu); a single position falls
    back to |B|."""
    from torqueforge.gui.results_panel import PERIOD_QUANTITIES, QUANTITIES, ResultsPanel

    p = ResultsPanel()
    combo = p.quantity_combo
    p._sync_quantities(True)
    assert [combo.itemData(k) for k in range(combo.count())] == list(QUANTITIES) + list(PERIOD_QUANTITIES)
    combo.blockSignals(True)  # (no study here: a redraw would show the empty view and drop the rotation list)
    combo.setCurrentIndex(combo.findData("B_max"))
    combo.blockSignals(False)
    assert p._period_quantity()
    p._sync_quantities(True)  # unchanged list: the choice stays
    assert combo.currentData() == "B_max"
    p._sync_quantities(False)
    assert [combo.itemData(k) for k in range(combo.count())] == list(QUANTITIES) and combo.currentData() == "B"



def test_outlines_switch_on_and_off(app):
    from dataclasses import replace

    fv = FieldView()
    lines = [np.array([[0.0, 0.0], [10.0, 10.0]])]
    fv.show(replace(_square([0.5, 1.5]), outlines=(lines, lines)))
    assert len(fv._outline_artists) == 2
    fv.show(_square([0.5, 1.5]))  # "Outlines" unticked: same mesh, no borders
    assert fv._outline_artists == () and len(fv.ax.collections) == 1
    fv.show(replace(_square([0.5, 1.5]), outlines=(lines, lines)))
    assert len(fv._outline_artists) == 2


def _ring(turn_deg: float = 0.0, n: int = 24):
    """A ring of triangles; the inner nodes (the "rotor") turned by ``turn_deg``."""
    th = np.radians(np.linspace(0.0, 360.0, n, endpoint=False))
    inner = np.column_stack([5 * np.cos(th + np.radians(turn_deg)), 5 * np.sin(th + np.radians(turn_deg))])
    outer = np.column_stack([10 * np.cos(th), 10 * np.sin(th)])
    nodes = np.vstack([inner, outer])
    el = []
    for k in range(n):
        a, b = k, (k + 1) % n
        el += [[a, b, n + a], [b, n + b, n + a]]
    elements = np.array(el)
    values = np.linspace(0.0, 1.0, len(elements))
    return FieldData(key="B", nodes=nodes, elements=elements, values=values, label="|B|", unit="T")


def _pixels(fv):
    fv.canvas.draw()
    return np.asarray(fv.canvas.renderer.buffer_rgba()).copy()


def test_a_new_rotor_position_moves_the_vertices_in_place_with_the_same_picture(app):
    """The animation moves the corners of the triangles in the buffer their paths share (no path built again): the
    picture equals the field drawn from scratch at that position."""
    fv = FieldView()
    fv.resize(400, 400)
    fv.show(_ring(0.0))
    buf = fv._vbuf
    assert buf is not None and fv.coll.get_paths()[0].vertices.base is buf
    fv.show(_ring(7.5))
    assert fv._vbuf is buf  # moved in place
    moved = _pixels(fv)
    fresh = FieldView()
    fresh.resize(400, 400)
    fresh.show(_ring(7.5))
    assert np.array_equal(moved, _pixels(fresh))


def test_the_field_is_rendered_in_a_worker_and_changes_wait_for_the_frame(app):
    """A redraw of a shown field is rendered in a worker thread: the same pixels as a synchronous draw, its draw event
    in the window thread; a change of the figure first finishes the frame in progress."""
    import threading

    fv = FieldView()
    fv.resize(600, 450)  # (wide enough: the constrained layout is settled after one draw)
    fv.setVisible(True)
    seen = []
    fv.canvas.mpl_connect("draw_event", lambda _e: seen.append(threading.current_thread() is threading.main_thread()))
    fv.show(_ring(0.0))
    app.processEvents()
    for _ in range(400):  # the frame: rendered in the worker, shown when done
        if not fv.canvas.rendering() and not fv.canvas._draw_pending:
            break
        app.processEvents()
        threading.Event().wait(0.005)
    fv.canvas.finish_render()
    assert seen and all(seen)  # (the draw event in the window thread)
    async_pixels = np.asarray(fv.canvas.renderer.buffer_rgba()).copy()
    assert np.array_equal(async_pixels, _pixels(fv))
    started = []
    start = fv.canvas._start_render
    fv.canvas._start_render = lambda: (started.append(1), start())
    fv.canvas.draw_idle()
    app.processEvents()  # a frame in progress (in the worker) …
    assert started
    fv.show(_ring(15.0))  # … finished before the figure changes
    assert not fv.canvas.rendering()  # (the next frame starts from the event loop)
    fv.canvas.finish_render()
    assert not fv.canvas.rendering()
    import sys

    assert sys.getswitchinterval() == pytest.approx(0.005)  # (Python's own again once no frame is rendered)
    fv.setVisible(False)


def test_the_toolbar_icons_are_made_once(app):
    """Matplotlib's icon engine rendered the SVG of a button on every paint: the toolbar keeps the pixmaps."""
    from PySide6.QtCore import QSize

    fv = FieldView()
    icons = [a.icon() for a in fv.toolbar.actions() if not a.icon().isNull()]
    assert icons
    p1 = icons[0].pixmap(QSize(24, 24))
    p2 = icons[0].pixmap(QSize(24, 24))
    assert p1.cacheKey() == p2.cacheKey()
