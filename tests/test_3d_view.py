"""3D model view: display surface (numpy) and the view "3D Model" of the radial-flux machines in the 3D main
window (to look at – no 3D simulation)."""

import os

import numpy as np
import pytest
from matplotlib.colors import to_rgba as matplotlib_rgba

from torqueforge.api import Model
from torqueforge3d import ROTOR, build_model3d
from torqueforge3d.surface import surface_mesh


@pytest.fixture(scope="module")
def m3():
    return build_model3d(Model("ipmsm_v").femm_model(), rotor_length=120.0, end_space=0.0)


def _area(tri):
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def test_end_faces_cover_the_solid_regions(m3):
    s = surface_mesh(m3)
    flat = np.ptp(s.triangles[:, :, 2], axis=1) < 1e-9
    solid = sum(r.polygon.area for r in m3.layout.regions2d if r.material != "Air" and r.part != "gap")
    assert _area(s.triangles[flat]).sum() == pytest.approx(2 * solid, rel=1e-9)  # both end faces of every body
    assert s.colors.shape == (len(s.triangles), 4)


def test_full_machine_and_part_filter(m3):
    one, full = surface_mesh(m3), surface_mesh(m3, sectors="all")
    assert len(full.triangles) == m3.model2d.symmetry.repeats * len(one.triangles)
    rotor = surface_mesh(m3, parts=(ROTOR,))
    assert rotor.extent[0][2] == pytest.approx(-60.0) and rotor.extent[1][2] == pytest.approx(60.0)
    assert {"Stator iron", "Coil A+"}.isdisjoint(rotor.legend)


def test_antiperiodic_copy_swaps_the_poles(m3):
    from torqueforge.plotting import DEFAULT_COLORS

    one, two = surface_mesh(m3, sectors=1), surface_mesh(m3, sectors=2)
    assert {"Magnet (N half)", "Magnet (S half)"} <= set(two.legend)  # every magnet: north half red, south half green
    red, green = (np.array(matplotlib_rgba(DEFAULT_COLORS[k])) for k in ("magnetNorth", "magnetSouth"))

    def counts(s):  # triangles of the magnet halves by their (unshaded) colour
        base = s.colors[:, :3] / np.maximum(s.shade[:, None], 1e-9)
        return [int(np.sum(np.all(np.abs(base - c[:3]) < 1e-6, axis=1))) for c in (red, green)]

    (r1, g1), (r2, g2) = counts(one), counts(two)
    assert r2 == r1 + g1 and g2 == g1 + r1  # the anti-periodic copy swaps the halves


# ------------------------------------------------------------------------------------------------ GUI
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def win():
    pytest.importorskip("pyqtgraph.opengl", reason="3D view: uv sync --group 3d")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from torqueforge3d.gui import main_window

    w = main_window()
    yield w
    w.close()


def _show_3d(win):
    win.main_tabs.setCurrentWidget(win.extension.view3d_page)


def test_3d_model_is_a_view_next_to_the_cross_section(win):
    tabs = win.main_tabs
    shown = [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]
    assert shown[:2] == ["Cross-Section", "3D Model"]
    assert not hasattr(win.extension, "view_box") and not hasattr(win.extension, "fem_box")  # no Model View / 3D FEM in Topology
    # the drawing of the machine: no field / temperature colouring (that is Results › Fields › 3D)
    assert win.extension.view3d.field_check.isHidden()
    assert not hasattr(win.extension, "view3d_form")  # rotor overhang and offset: not used for now
    tabs.setCurrentWidget(win.extension._radial_cross_section)
    win.extension.view3d.set_message("")
    win.update_geometry()
    assert win.extension.view3d.info.text() == ""  # built only while it is shown
    _show_3d(win)
    win.extension.update_3d()
    assert "Active length 100 mm" in win.extension.view3d.info.text()
    ax = win.extension._model3d[1].axial
    assert ax.rotor_length == ax.stator_length and ax.rotor_offset == 0.0


def test_the_view_starts_with_the_whole_machine_and_a_quarter_cut_out(win):
    _show_3d(win)
    win._apply_inputs({k: v for k, v in win._collect_inputs().items() if k != "view3d"})
    win.extension.update_3d()
    page, view = win.extension.view3d_page, win.extension.view3d
    assert page.full() and view.active_cuts() == {"theta": (pytest.approx(270.0), False)}
    page.sector_group.button(0).click()  # one sector: whole
    win.extension.update_3d()
    assert view.active_cuts()["theta"][0] == pytest.approx(view._mesh.theta_range[1])
    page.sector_group.button(1).click()
    win.extension.update_3d()
    assert view.active_cuts()["theta"][0] == pytest.approx(270.0)
    # a cut of a project is kept by the first model after it
    inp = win._collect_inputs()
    page.sector_group.button(0).click()
    win.extension.update_3d()
    inp["view3d"]["cuts"]["theta"]["value"] = 200.0
    win._apply_inputs(inp)
    win.extension.update_3d()
    assert page.full() and view.active_cuts()["theta"][0] == pytest.approx(200.0)
    view.cut_check.setChecked(False)


def test_full_machine_and_hidden_components(win):
    _show_3d(win)
    page = win.extension.view3d_page
    page.set_full(False)
    win.extension.update_3d()
    n_sector = win.extension.view3d._mesh.n_body  # the cross-section bodies (end windings, housing: their own copies)
    assert "modelled sector" in win.extension.view3d.info.text()
    page.sector_group.button(1).click()  # Full machine
    win.extension.update_3d()
    assert "full machine" in win.extension.view3d.info.text()
    sym = win.extension._model3d[1].model2d.symmetry
    assert win.extension.view3d._mesh.n_body == sym.repeats * n_sector
    keys = [c.key for c in page.components.components]
    assert {"stator_iron", "rotor_iron", "magnets", "coils_A", "coils_B", "coils_C"} <= set(keys)
    page.components._on_kind("coils", False)  # all coils hidden
    win.extension.update_3d()
    assert "coils" not in {u.category for u in win.extension.view3d._mesh.units}
    assert "component(s) hidden" in win.extension.view3d.info.text()
    page.components._on_component("magnets", False)
    win.extension.update_3d()
    assert "magnets" not in {u.category for u in win.extension.view3d._mesh.units}
    page.components._on_show_all()
    page.set_full(False)
    win.extension.update_3d()
    assert {"coils", "magnets"} <= {u.category for u in win.extension.view3d._mesh.units}


# ------------------------------------------------------------------------------------------------ magnet segments
def _magnet_tris(s):
    cat = np.array([s.units[u].category for u in s.unit])
    return s.triangles[cat == "magnets"]


def _flat(tri):
    return tri[np.ptp(tri[:, :, 2], axis=1) < 1e-9]


@pytest.mark.parametrize("type_id", ["ipmsm_v", "spmsm"])  # straight magnets (two layers joined) / arc magnets
def test_magnet_strips_are_equal(type_id):
    from torqueforge3d.layout import regions_2d
    from torqueforge3d.viewer_segments import magnet_strips

    fm = Model(type_id).femm_model()
    regs = regions_2d(fm)
    magnets = [r for r in regs if r.material == "Magnet"]
    strips = magnet_strips(fm, regs, 4)
    assert set(strips) == {r.index for r in magnets}
    area: dict[tuple[int, int], float] = {}
    for ss in strips.values():
        for s in ss:
            area[s.piece, s.strip] = area.get((s.piece, s.strip), 0.0) + s.polygon.area
    pieces = {p for p, _ in area}
    assert {k for _, k in area} == {0, 1, 2, 3}
    for p in pieces:  # the strips of a piece fill it and have equal areas (equal widths)
        a = [area.get((p, k), 0.0) for k in range(4)]
        assert max(a) == pytest.approx(min(a), rel=0.02)
    assert sum(area.values()) == pytest.approx(sum(r.polygon.area for r in magnets), rel=1e-9)
    gapped = magnet_strips(fm, regs, 4, gap=0.5)
    for ss in gapped.values():  # neighbouring strips of a region keep the gap between them
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                assert a.polygon.distance(b.polygon) >= 0.5 - 1e-6


@pytest.mark.parametrize("type_id", ["spmsm_halbach", "outer_spmsm_halbach", "double_spmsm_halbach"])
def test_halbach_segments_at_the_sector_edge_stay_apart(type_id):
    """The Halbach segments at the end and the start edge of the sector only touch (different magnetisation):
    one segment wide each, as in the full machine – not one double-width magnet."""
    from torqueforge.femm.magnet_losses import _width_coordinate
    from torqueforge3d.layout import regions_2d
    from torqueforge3d.viewer_segments import _pieces

    def widths(m):
        fm = m.femm_model()
        pieces, _ = _pieces(fm, [r.polygon for r in regions_2d(fm) if r.material == "Magnet"])
        return sorted({round(_width_coordinate(p.shape, np.zeros(0), np.zeros(0))[1], 1) for p in pieces})

    m = Model(type_id)
    sector = widths(m)
    assert sector == widths(m.set_femm(extent="full"))


def test_magnets_drawn_in_segments(m3):
    whole = surface_mesh(m3)
    a_mag = _area(_flat(_magnet_tris(whole))).sum() / 2  # one end face of every magnet
    axial = surface_mesh(m3, magnet_segments=(1, 4))
    flat = _flat(_magnet_tris(axial))
    assert _area(flat).sum() == pytest.approx(2 * 4 * a_mag, rel=1e-9)  # both end faces of 4 segments each
    z = np.unique(np.round(flat[:, 0, 2], 6))
    assert len(z) == 8 and z[0] == pytest.approx(-60.0) and z[-1] == pytest.approx(60.0)
    lengths = z[1::2] - z[0::2]
    assert np.allclose(lengths, lengths[0]) and np.all(z[2::2] - z[1:-1:2] > 0)  # equal segments, gaps between
    across = surface_mesh(m3, magnet_segments=(3, 1))
    a3 = _area(_flat(_magnet_tris(across))).sum() / 2
    assert 0.9 * a_mag < a3 < a_mag  # the gaps between the strips
    assert across.segments == (3, 1)
    n_whole = len({u for u in whole.unit if whole.units[u].category == "magnets"})
    n_seg = len({u for u in across.unit if across.units[u].category == "magnets"})
    assert n_seg == 3 * n_whole  # every strip moves on its own in the exploded view


# ------------------------------------------------------------------------------------------------ exploded view
def test_explosion_moves_the_rotor_out_of_the_stator(m3):
    from torqueforge3d.surface import explode_offsets

    s = surface_mesh(m3, magnet_segments=(2, 3))
    assert not explode_offsets(s.units, 0.0).any()
    off = explode_offsets(s.units, 1.0)
    stator = np.array([u.category in ("stator", "coils") and not any(u.lift) for u in s.units])
    assert stator.any() and not off[stator].any()  # the stator stays
    moved = s.triangles + off[s.unit][:, None, :]
    rotor = ~stator[s.unit]
    assert moved[rotor][:, :, 2].min() > s.triangles[~rotor][:, :, 2].max()  # rotor out of the stator
    hi = s.extent_at(1.0)[1]
    assert hi[2] > s.extent[1][2] and np.allclose(s.extent_at(0.0)[0], s.extent[0])


def test_double_rotor_explodes_to_both_sides():
    from torqueforge3d.surface import explode_offsets

    s = surface_mesh(build_model3d(Model("double_ipmsm_v").femm_model(), end_space=0.0))
    lifts = {u.lift[2] for u in s.units if u.category in ("rotor", "magnets")}
    assert min(lifts) < 0 < max(lifts)
    off = explode_offsets(s.units, 1.0)
    assert off[:, 2].min() < -100 and off[:, 2].max() > 100


def test_many_segments_are_grouped():
    s = surface_mesh(build_model3d(Model("spmsm").femm_model(), end_space=0.0), sectors="all",
                     magnet_segments=(8, 20), max_units=100)
    assert len(s.units) <= 100


@pytest.mark.parametrize("type_id,split", [("ipmsm_v", False), ("spmsm", True)])
def test_magnet_halves_are_those_of_the_whole_magnet(type_id, split, monkeypatch):
    """Red north half, green south half per magnet: an interior magnet the rotor builder delivers as two regions
    (pole face / core face) gets one colour per region – not split again into four stripes; a whole magnet region
    (arc magnet) is split in two."""
    from collections import defaultdict

    from torqueforge3d import build_model3d
    from torqueforge3d import surface as S

    seen = defaultdict(set)
    orig = S._magnet_halves

    def spy(p):
        out = orig(p)
        seen[p.region.source].update(q.half for q in out)
        return out

    monkeypatch.setattr(S, "_magnet_halves", spy)
    S.surface_mesh(build_model3d(Model(type_id).femm_model(), end_space=0.0), magnet_segments=(2, 1))
    assert seen
    if split:
        assert all(h == {"N", "S"} for h in seen.values())
    else:
        assert all(len(h) == 1 for h in seen.values()) and set().union(*seen.values()) == {"N", "S"}


# ------------------------------------------------------------------------------------------------ 3D view controls
def test_explode_slider_moves_items_without_rebuilding(win, monkeypatch):
    import torqueforge3d.gui as gui3d

    _show_3d(win)
    win.extension.update_3d()
    view = win.extension.view3d
    items = [(it, line) for it, line, _u in view._items]
    meshdata = [it.opts["meshdata"] for it, _ in items]
    assert items and all(it.transform().isIdentity() for it, _ in items)
    calls = []
    monkeypatch.setattr(gui3d, "surface_mesh", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(gui3d, "build_model3d", lambda *a, **k: calls.append(1))
    view.explode_slider.setValue(70)
    assert view.explode == pytest.approx(0.7) and view.explode_label.text() == "70 %"
    assert [(it, line) for it, line, _u in view._items] == items  # the same items …
    assert [it.opts["meshdata"] for it, _ in items] == meshdata  # … with the same mesh data
    assert not calls
    units = view._mesh.units
    for it, line, u in view._items:
        moved = not it.transform().isIdentity()
        u_ = units[u]
        assert moved == any(np.any(v) for v in (u_.lift, u_.spread, u_.last, u_.radial)), u_  # the stator stays
        if line is not None:
            assert line.transform() == it.transform()
    view.set_explode(0.0)
    assert all(it.transform().isIdentity() for it, _ in items)


def test_opacity_per_category(win):
    _show_3d(win)
    win.extension.update_3d()
    view = win.extension.view3d
    menu = view.card.panel.widget()
    assert not view.opacity_panel.isVisibleTo(menu)  # the sliders behind the "Opacity" check box
    view.opacity_check.setChecked(True)
    assert view.opacity_panel.isVisibleTo(menu)
    view.opacity_sliders["stator"].setValue(30)
    for it, _line, _u in view._items:
        alpha = it.opts["meshdata"].faceColors()[:, 3]
        expected = 0.3 if it._category == "stator" else 1.0
        assert np.allclose(alpha, expected * it._base_colors[:, 3])
        assert it.depthValue() == (10 if it._category == "stator" else 0)  # translucent parts drawn last
    view.set_opacity("stator", 1.0)
    assert view.opacity_sliders["stator"].value() == 100
    view.opacity_check.setChecked(False)


def test_magnet_segments_follow_the_materials_step(win):
    _show_3d(win)
    win.material_forms["magnets"].set_values({"magnet_seg_width": 3, "magnet_seg_axial": 2})
    win.on_material_changed("magnet_seg_width")
    win.extension.update_3d()
    assert win.extension.view3d._mesh.segments == (3, 2)
    assert "3 × 2 segments" in win.extension.view3d.info.text()
    win.material_forms["magnets"].set_values({"magnet_seg_width": 1, "magnet_seg_axial": 1})
    win.on_material_changed("magnet_seg_axial")
    win.extension.update_3d()
    assert win.extension.view3d._mesh.segments == (1, 1)


def test_magnet_segments_are_a_multiple_of_the_skew_steps(win):
    spin = win.material_forms["magnets"]._widgets["magnet_seg_axial"]
    win.skew_form.set_values({"skew_steps": 3, "skew_angle": 6.0})
    win._on_skew_changed("skew_angle")
    assert spin.minimum() == 3 and spin.singleStep() == 3 and spin.value() == 3
    spin.setValue(5)  # typed: rounded to the nearest multiple
    assert spin.value() == 6
    win.skew_form.set_values({"skew_steps": 1})
    win._on_skew_changed("skew_steps")
    assert spin.minimum() == 1 and spin.singleStep() == 1 and spin.value() == 6
    spin.setValue(1)


def test_view_settings_survive_a_project_round_trip(win, tmp_path):
    _show_3d(win)
    page = win.extension.view3d_page
    page.set_full(True)
    page.components.set_hidden({"magnets"})
    win.extension.view3d.set_opacity("rotor", 0.4)
    win.extension.view3d.set_explode(0.25)
    win.extension.view3d.cut_check.setChecked(True)
    win.extension.view3d.cut_checks["z"].setChecked(True)
    win.extension.view3d.set_cut("z", 12.5)
    path = str(tmp_path / "view3d.tqf")
    assert win._write_project(path)
    page.set_full(False)
    page.components.set_hidden(())
    win.extension.view3d.set_opacity("rotor", 1.0)
    win.extension.view3d.set_explode(0.0)
    win.extension.view3d.cut_check.setChecked(False)
    win.open_project(path)
    assert page.full() and page.hidden() == {"magnets"}
    assert win.extension.view3d.opacity["rotor"] == pytest.approx(0.4) and win.extension.view3d.explode == pytest.approx(0.25)
    inputs = win._collect_inputs()
    assert win.extension.view3d.cut_check.isChecked() and win.extension.view3d.active_cuts()["z"] == (pytest.approx(12.5), False)
    assert set(inputs["view3d"]) == {"opacity", "explode", "full", "hidden", "cut", "cuts"}
    # projects of earlier versions: their 3D FEM settings and the overhang inputs are ignored
    win._apply_inputs(inputs | {"view3d": inputs["view3d"] | {"show_3d": True, "fem": {"fem_end_space": 3.0},
                                                              "rotor_overhang": 7.5, "rotor_offset": -2.0}})
    assert page.full()
    win._apply_inputs({k: v for k, v in win._collect_inputs().items() if k != "view3d"})  # e.g. a 2D project
    assert page.full() and win.extension.view3d.cut_check.isChecked() and not page.hidden()
    assert win.extension.view3d.opacity["rotor"] == 1.0 and win.extension.view3d.explode == 0.0


# ------------------------------------------------------------------------------------------------ temperature (3D)
def _fake_thermal(sector_deg=360.0, n_s=4, r_shaft=0.0, r_max=140.0, slope=(1.0, 0.0)):
    """A thermal result on a polar FE mesh of one sector (0 … sector_deg, r ≤ r_max): in slice s the temperature
    is 20 + 10·s + a·x + b·y (linear: exact on the elements); end nodes 3 K above slice 0 / 5 K below the last."""
    from types import SimpleNamespace

    from matplotlib.tri import Triangulation

    rr = np.linspace(r_shaft, r_max, 30)
    tt = np.radians(np.linspace(0.0, sector_deg, 73 if sector_deg >= 359 else 25))
    if sector_deg >= 359:
        tt = tt[:-1]
    R, T = np.meshgrid(rr, tt)
    xy = np.column_stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()])
    xy = np.unique(np.round(xy, 9), axis=0)
    tri = Triangulation(xy[:, 0], xy[:, 1]).triangles
    cen = xy[tri].mean(axis=1)
    keep = (np.hypot(*cen.T) > r_shaft + 1e-6)
    tri = tri[keep]
    a, b = slope
    slices = np.array([20 + 10 * s + a * xy[:, 0] + b * xy[:, 1] for s in range(n_s)])
    temps = {"winding.DE": 3.0, "winding.0": 0.0, "winding.NDE": -5.0, f"winding.{n_s - 1}": 0.0}
    temps.update({f"shaft.{s}": 50.0 + s for s in range(n_s)})
    sec = SimpleNamespace(nodes=xy, tri=tri, elem_region=np.zeros(len(tri), int), roles=["winding"],
                          sector_deg=sector_deg, port_radii={"rotor_back": r_shaft}, rotor_inside=True)
    op = SimpleNamespace(slice_temps=slices, section_temps=slices[0], temps=temps, speed_rpm=1000.0, torque=50.0)
    return SimpleNamespace(point=op, section=sec)


def test_temperature_field_interpolates_the_slices():
    from torqueforge3d.thermal3d import thermal_field_of

    f, why = thermal_field_of(_fake_thermal(sector_deg=90.0, r_shaft=10.0), 100.0)
    assert why == ""
    rng = np.random.default_rng(1)
    r, t = rng.uniform(15, 130, 200), np.radians(rng.uniform(1, 89, 200))
    x, y = r * np.cos(t), r * np.sin(t)
    for s, z in enumerate((-37.5, -12.5, 12.5, 37.5)):  # the slice centres: the slice field (exact, linear)
        v = f.values(np.column_stack([x, y, np.full(200, z)]))
        assert np.allclose(v, 20 + 10 * s + x, atol=1e-9)
    v = f.values(np.column_stack([x, y, np.zeros(200)]))  # halfway between slices 1 and 2
    assert np.allclose(v, 35 + x, atol=1e-9)
    # the stack ends: slice 0 + (DE end − slice mean), last slice + (NDE end − slice mean)
    assert np.allclose(f.values(np.column_stack([x, y, np.full(200, -50.0)])), 23 + x, atol=1e-9)
    assert np.allclose(f.values(np.column_stack([x, y, np.full(200, 50.0)])), 45 + x, atol=1e-9)
    # the next sector copy (the field repeats every 90°) and a skewed body turned back by its angle
    rot = np.column_stack([-y, x, np.full(200, -37.5)])  # turned by +90°
    assert np.allclose(f.values(rot), 20 + x, atol=1e-9)
    c, s_ = np.cos(np.radians(7.0)), np.sin(np.radians(7.0))
    skew = np.column_stack([c * x - s_ * y, s_ * x + c * y, np.full(200, -37.5)])
    assert np.allclose(f.values(skew, np.full(200, 7.0)), 20 + x, atol=1e-9)
    # the shaft (not meshed): the shaft nodes of the network per slice
    sh = f.values(np.array([[3.0, 2.0, -37.5], [0.0, 5.0, 0.0]]))
    assert sh == pytest.approx([50.0, 51.5])


def test_temperature_field_needs_the_fe_section():
    from types import SimpleNamespace

    from torqueforge3d.thermal3d import thermal_field_of

    assert thermal_field_of(None, 100.0)[0] is None
    no_fe = SimpleNamespace(point=SimpleNamespace(slice_temps=None), section=None)
    f, why = thermal_field_of(no_fe, 100.0)
    assert f is None and "FE cross-section" in why


def _results_3d(win):
    """The Fields tab of the results on the 3D model, with the machine's 2D model as the shown results."""
    from types import SimpleNamespace

    from torqueforge.femm import build_model

    rp = win.results_panel
    rp.study = None
    rp.set_field3d_on(True)
    assert rp.field3d_on() and rp.field_stack.currentWidget() is win.extension.field3d_page
    fm = build_model(win.type_id, win.params(), win.winding_panel.layout, win.excitation_values(), win.femm_values())
    rp.study = SimpleNamespace(model=fm)
    return rp, fm


def test_temperature_colours_the_3d_model_in_the_results(win):
    from torqueforge.gui.results_panel import VIEW_TH

    rp, _fm = _results_3d(win)
    page = win.extension.field3d_page
    page.components.set_hidden(())
    view = page.view3d
    ctx = {"view": VIEW_TH, "full": False, "outlines": True}
    rp.thermal = None
    win.extension._draw_field3d(None, "", ctx)
    assert view._field is None and "Run the thermal analysis first" in view.info.text()
    rp.thermal = _fake_thermal(slope=(0.0, 0.0))
    win.extension._draw_field3d(None, "", ctx)
    mesh = view._mesh
    assert view._field is not None and view._field.shape == (len(mesh.triangles), 3, 4)
    assert view.field_bar.isVisibleTo(view) and view.field_bar.unit == "°C"
    bar = view.field_bar
    # slices 20 … 50 °C, ends 23 / 45 °C; the shaft ends beyond the stack: their nodes (50 … 53 °C)
    assert 20.0 <= bar.vmin <= 23.0 and 50.0 <= bar.vmax <= 53.0
    assert "Temperatures at the thermal operating point 1000 rpm" in view.info.text()
    # the 3D Model view next to the cross-section stays in its material colours
    _show_3d(win)
    win.extension.update_3d()
    assert win.extension.view3d._field is None and not win.extension.view3d.field_bar.isVisibleTo(win.extension.view3d)
    rp.thermal = None
    rp.set_field3d_on(False)
    rp.study = None


def test_magnetic_field_on_the_3d_model_turns_the_rotor(win):
    """A field of the 2D results on the 3D model: the stator elements where they are, the rotor elements turned back
    by the rotor angle (the 3D view turns the rotor bodies instead); the parts beyond the active length grey."""
    from torqueforge.femm.model import ROTOR_GROUP, STATOR_GROUP
    from torqueforge.gui.field_view import FieldData
    from torqueforge.gui.results_panel import VIEW_STATIC

    rp, _fm = _results_3d(win)
    view = win.extension.field3d_page.view3d
    # one big square for the stator (value 1) and the same one for the rotor (value 2)
    sq = np.array([[-500.0, -500.0], [500.0, -500.0], [500.0, 500.0], [-500.0, 500.0]])
    nodes = np.vstack([sq, sq])
    el = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    fd = FieldData(key="B", nodes=nodes, elements=el, values=np.array([1.0, 1.0, 2.0, 2.0]), label="|B|", unit="T",
                   groups=np.array([STATOR_GROUP, STATOR_GROUP, ROTOR_GROUP, ROTOR_GROUP]), rotor_angle_deg=12.0, auto_range=(0.0, 2.0),
                   title="Flux density test")
    win.extension._draw_field3d(fd, "", {"view": VIEW_STATIC, "full": False, "outlines": False, "slice_offset": 0.0})
    mesh = view._mesh
    assert view.rotor_angle == pytest.approx(12.0)
    from torqueforge3d.field2d3d import SectionField, rotor_units, surface_values

    vals = surface_values(SectionField(fd, (ROTOR_GROUP,)), mesh)
    rotor = rotor_units(mesh)[mesh.unit[:mesh.bodies_end]]
    assert rotor.any() and (~rotor).any()
    assert np.all(vals[rotor] == 2.0) and np.all(vals[~rotor] == 1.0)
    assert "Flux density test" in view.info.text() and view.field_bar.label == "|B|"
    assert not any(line.visible() for _i, line, _u in view._items if line is not None)  # Outlines off
    # the rotor items are turned, the stator items not
    from PySide6.QtGui import QVector3D

    def direction(item):  # where the item puts the x axis (its explosion offset left out)
        t = item.transform()
        return t.map(QVector3D(1.0, 0.0, 0.0)) - t.map(QVector3D(0.0, 0.0, 0.0))

    turned = {bool(rotor_units(mesh)[u]): direction(item) for item, _l, u in view._items}
    assert turned[True].y() == pytest.approx(np.sin(np.radians(12.0)), abs=1e-6)
    assert turned[False].y() == pytest.approx(0.0, abs=1e-9)
    win.extension._draw_field3d(None, "No field for this view.", {"view": VIEW_STATIC, "full": False, "outlines": True})
    assert view._field is None and view.rotor_angle == 0.0
    rp.set_field3d_on(False)
    rp.study = None


def test_section_field_skew_and_outside():
    from types import SimpleNamespace

    from torqueforge3d.field2d3d import SectionField

    nodes = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    el = np.array([[0, 1, 2], [3, 4, 5]])
    fd = SimpleNamespace(values=np.array([5.0, 7.0]), nodes=nodes, elements=el, groups=np.array([0, 1]),
                         rotor_angle_deg=0.0)
    f = SectionField(fd, (1,))
    pts = np.array([[2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [-20.0, -20.0, 0.0]])
    assert np.allclose(f.at(pts, [False, True, False])[:2], [5.0, 7.0]) and np.isnan(f.at(pts, [False] * 3)[2])
    # a rotor body skewed by 90°: its point turned back into the field's rotor
    turned = np.array([[-2.0, 2.0, 0.0]])
    assert np.isnan(f.at(turned, [True])[0]) and f.at(turned, [True], [90.0])[0] == pytest.approx(7.0)




def test_field_values_taken_over_when_components_are_hidden(m3):
    """Hiding a component in the 3D field view builds a mesh of the same triangles minus some: the elements of its
    points are taken over from the mesh before (no new lookup) – exactly the values a fresh lookup gives."""
    from types import SimpleNamespace

    from torqueforge3d import field2d3d
    from torqueforge3d.field2d3d import SectionField, body_points, rotor_units, surface_values

    g = np.linspace(-200.0, 200.0, 41)
    xx, yy = np.meshgrid(g, g)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    n = len(g)
    quads = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(n - 1) for j in range(n - 1)]
    tri = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    nodes = np.vstack([grid, grid])
    el = np.vstack([tri, tri + len(grid)])
    fd = SimpleNamespace(values=np.arange(len(el), dtype=float), nodes=nodes, elements=el,
                         groups=np.r_[np.zeros(len(tri)), np.ones(len(tri))], rotor_angle_deg=7.0)
    field = SectionField(fd, (1,))
    field2d3d._INDEX.clear()
    full = surface_mesh(m3, refine=True)
    surface_values(field, full)
    calls = []
    orig = field.index
    field.index = lambda *a: (calls.append(len(a[0])), orig(*a))[1]
    for hidden in ({"stator_iron"}, {"magnets", "coils_A"}, set()):
        mesh = surface_mesh(m3, refine=True, hidden=hidden)
        got = surface_values(field, mesh)
        k = mesh.bodies_end
        rot = np.repeat(rotor_units(mesh)[mesh.unit[:k]], 3)
        ref = field.take(orig(body_points(mesh), rot, np.repeat(mesh.turn[:k], 3))).reshape(k, 3)
        assert np.array_equal(got, ref, equal_nan=True), hidden
    assert not calls  # every point found in a mesh before


def test_rotation_frames_share_the_locator_of_the_rotor_mesh():
    """Every frame of a rotation has the same rotor mesh, turned: turned back to rest it differs only by rounding –
    the same point locator serves every frame (also when a node lies on a rounding boundary)."""
    from types import SimpleNamespace

    from torqueforge3d.field2d3d import SectionField, _rot

    rng = np.random.default_rng(1)
    rest = rng.uniform(-50.0, 50.0, (400, 2))
    rest[0] = (12.345649999999, 3.0)  # (on a rounding boundary of 4 decimals)
    from matplotlib.tri import Triangulation

    el = Triangulation(rest[:, 0], rest[:, 1]).triangles
    meshes = set()
    for angle in (0.0, 1.6666666666666667, 3.3333333333333335, 5.0):
        nodes = _rot(rest, angle)  # the rotor at its position (FEMM)
        fd = SimpleNamespace(values=np.ones(len(el)), nodes=nodes, elements=el, groups=np.ones(len(el)),
                             rotor_angle_deg=angle)
        meshes.add(SectionField(fd, (1,)).mesh_key)
    assert len(meshes) == 1
    moved = SimpleNamespace(values=np.ones(len(el)), nodes=rest + 1e-3, elements=el, groups=np.ones(len(el)),
                            rotor_angle_deg=0.0)
    assert SectionField(moved, (1,)).mesh_key not in meshes  # another mesh (nodes moved): its own locator
