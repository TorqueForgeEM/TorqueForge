"""DXF export and import: arcs and circles read exactly (pole and slot count of CAD drawings),
fine polyline circles, the round trip export → import of the parametric machines, blocks on layer 0, an outline
that ends on itself, and the import dialog (screen size, discard question, decimal comma, table heading)."""

import math
import os
import warnings

import pytest
import shapely

ezdxf = pytest.importorskip("ezdxf")

from torqueforge.api import Model
from torqueforge.dxf_import import DxfImportError, RegionPoint, dxf_layers, import_dxf, read_dxf
from torqueforge.geometry import MACHINE_TYPES

R_SH, R_FE, R_M = 20.0, 50.0, 54.0  # hand-drawn SPM rotor: shaft, lamination, magnet surface [mm]
ROTOR_ROLE = {"iron": "iron", "shaft": "shaft", "magnets_north": "magnet", "magnets_south": "magnet",
              "coil_left": "coil", "coil_right": "coil", "coil": "coil", "wedge": "wedge",
              "separator_left": "wedge", "separator_right": "wedge"}
STATOR_ROLE = {"iron": "iron", "coil_left": "coil", "coil_right": "coil", "coil": "coil", "wedge": "wedge"}


def P(r, deg):
    return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))


def _spm_rotor(path, poles: int, variant: str) -> None:
    """An exactly periodic SPM rotor: shaft and lamination as CIRCLE entities ("circle"), as closed polylines of
    bulge arcs ("arcs") or of 720 chords ("poly720"); the magnets as bulge polylines (as chords for "chord")."""
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    half = 0.8 * 180.0 / poles
    for r in (R_SH, R_FE):
        if variant in ("circle", "chord"):
            msp.add_circle((0, 0), r)
        elif variant == "poly720":
            msp.add_lwpolyline([P(r, k * 0.5) for k in range(720)], close=True)
        else:  # bulge arcs between the magnet ends
            ang = sorted((c + s * half) % 360 for k in range(poles) for c in [k * 360 / poles] for s in (-1, 1))
            v = []
            for i, a in enumerate(ang):
                a2 = ang[(i + 1) % len(ang)] + (360.0 if i == len(ang) - 1 else 0.0)
                v.append((*P(r, a), 0, 0, math.tan(math.radians(a2 - a) / 4)))
            msp.add_lwpolyline(v, format="xyseb", close=True)
    b = math.tan(math.radians(2 * half) / 4)
    for k in range(poles):
        c = k * 360 / poles
        if variant == "chord":
            inner = [P(R_FE, c - half + 2 * half * j / 40) for j in range(41)]
            msp.add_lwpolyline(inner + [P(R_M, c - half + 2 * half * j / 40) for j in range(41)][::-1], close=True)
        else:
            msp.add_lwpolyline([(*P(R_FE, c - half), 0, 0, b), (*P(R_FE, c + half), 0, 0, 0),
                                (*P(R_M, c + half), 0, 0, -b), (*P(R_M, c - half), 0, 0, 0)], format="xyseb",
                               close=True)
    doc.saveas(path)


SPM_POINTS = [RegionPoint("rotor", "shaft", 0.0, 0.0), RegionPoint("rotor", "iron", 35.0, 0.0),
              RegionPoint("rotor", "magnet", (R_FE + R_M) / 2, 0.0)]


@pytest.mark.parametrize("poles", [4, 6, 10, 12, 16])
@pytest.mark.parametrize("variant", ["circle", "arcs", "chord", "poly720"])
def test_circles_arcs_and_fine_polylines_give_the_pole_count(poles, variant, tmp_path):
    """CIRCLE / ARC / bulges are read with every vertex on the circle (the Bézier approximation of
    ezdxf.path is 2.7e-4·r off, which breaks the symmetry); a 720-gon circle covers the full circle (the angular
    coverage is exact, not sampled)."""
    if variant == "poly720" and 720 % poles:
        pytest.skip("720 chords are not periodic for this pole count")
    path = str(tmp_path / f"spm_{poles}_{variant}.dxf")
    _spm_rotor(path, poles, variant)
    res = import_dxf(path, "rotor", SPM_POINTS)
    rot, det = res["rotor"], res["detections"]["rotor"]
    assert 2 * rot.zp == poles and det.full and not det.air
    assert rot.r_gap == pytest.approx(R_M, abs=1e-5) and res["warnings"] == []  # (nodes on a 1e-5 mm grid)
    mag = sum(shapely.Polygon(p["shell"]).area for p in rot.data["pieces"] if p["role"] == "magnet")
    exact = math.pi * (R_M**2 - R_FE**2) * 0.8 / poles
    assert mag == pytest.approx(exact, rel={"poly720": 2e-3, "chord": 1e-3}.get(variant, 2e-4))  # (chords: polygon)


def test_arc_vertices_lie_on_the_circle(tmp_path):
    """Every vertex read from an ARC, a CIRCLE and a bulge lies on its circle; arcs of one circle share the grid."""
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_circle((3.0, -2.0), 68.0)
    msp.add_arc((3.0, -2.0), 68.0, 10.0, 100.0)
    msp.add_lwpolyline([(*P(68.0, 200.0), 0, 0, -math.tan(math.radians(50) / 4)), (*P(68.0, 150.0), 0, 0, 0)],
                       format="xyseb")
    from torqueforge.dxf_import import _curve_points

    circle, arc, bulge = (_curve_points(e, 2e-3)[0] for e in msp)
    for pts, c in ((circle, (3.0, -2.0)), (arc, (3.0, -2.0)), (bulge, (0.0, 0.0))):
        r = [math.dist(p, c) for p in pts]
        assert max(abs(x - 68.0) for x in r) < 1e-9
    assert circle[0] == circle[-1] and len(circle) > 200
    key = lambda p: (round(p[0], 9), round(p[1], 9))
    assert {key(p) for p in arc[1:-1]} <= {key(p) for p in circle}  # the circle's own vertices
    assert bulge[0] == pytest.approx(P(68.0, 200.0)) and bulge[-1] == pytest.approx(P(68.0, 150.0))
    assert all(130.0 < math.degrees(math.atan2(y, x)) % 360 < 220.0 for x, y in bulge)  # clockwise: 200° → 150°


def test_stator_with_a_circle_outside_keeps_its_slots(tmp_path):
    """The outer contour of a 36-slot stator as a CIRCLE – 36 slots, R_out exactly."""
    m0 = Model("spmsm").set("slots", 36)
    src = str(tmp_path / "s.dxf")
    m0.export_geometry(src, full=True)
    doc = ezdxf.readfile(src)
    msp = doc.modelspace()
    ring = max((e for e in msp.query("LWPOLYLINE") if e.dxf.layer == "STATOR_IRON"),
               key=lambda e: max(math.hypot(x, y) for x, y in e.get_points("xy")))
    msp.delete_entity(ring)
    msp.add_circle((0, 0), 115.0, dxfattribs={"layer": "STATOR_IRON"})
    doc.saveas(src)
    pitch = 360.0 / 36
    pts = [RegionPoint("stator", "iron", *P(110.0, 0.5)), RegionPoint("stator", "coil", *P(85.0, pitch / 2 - 1.0))]
    res = import_dxf(src, "stator", pts)
    st = res["stator"]
    assert st.n_slot == 36 and st.r_gap == pytest.approx(73.0, abs=2e-5) and st.r_back == pytest.approx(115.0, abs=2e-5)
    assert not res["detections"]["stator"].air or all("look like" not in w for w in res["warnings"])


def _user_points(model: Model, path: str) -> list[RegionPoint]:
    """The points a user sets in the exported drawing: iron and shaft once, every other region of the first pole /
    the first slot pitch once."""
    mach = model.machine(full=True)
    window = {"rotor": 180.0 / mach.params["Zp"], "stator": 360.0 / mach.params["N_slot"]}
    out, seen = [], set()
    for f in read_dxf(path).faces:
        rp = f.representative_point()
        for part, regions, roles in (("rotor", mach.rotor, ROTOR_ROLE), ("stator", mach.stator, STATOR_ROLE)):
            key = next((k for k, g in regions.items() if k in roles and g is not None and not g.is_empty
                        and g.buffer(1e-6).contains(rp)), None)
            if key is None:
                continue
            role = roles[key]
            if role in ("iron", "shaft") and (part, role) in seen:
                break
            if role not in ("iron", "shaft") and math.degrees(math.atan2(rp.y, rp.x)) % 360.0 >= window[part]:
                break
            seen.add((part, role))
            out.append(RegionPoint(part, role, rp.x, rp.y))
            break
    return out


def _role_areas(mach) -> dict[str, float]:
    out = {}
    for part, regions, roles in (("rotor", mach.rotor, ROTOR_ROLE), ("stator", mach.stator, STATOR_ROLE)):
        for k, g in regions.items():
            if g is not None and not g.is_empty and k in roles:
                out[f"{part} {roles[k]}"] = out.get(f"{part} {roles[k]}", 0.0) + g.area
    return out


@pytest.mark.parametrize("type_id", ["spmsm", "ipmsm_v", "ipmsm_spoke", "synrm", "eesm", "hesm_v", "outer_spmsm",
                                     "outer_ipmsm_v"])
def test_export_import_round_trip_reproduces_the_machine(type_id, tmp_path):
    """The own DXF export, imported with one point per kind of region, is the parametric machine again – air
    gap, radii, poles, slots, the area of every material – valid and without warnings."""
    m0 = Model(type_id)
    path = str(tmp_path / f"{type_id}.dxf")
    m0.export_geometry(path, full=True)
    pts = _user_points(m0, path)
    spec = {}
    for p in pts:
        spec.setdefault(p.part, {}).setdefault(p.role, []).append((p.x, p.y))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = Model(type_id).import_dxf(path, "both", rotor=spec["rotor"], stator=spec["stator"])
    assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == []
    p0, mt = m0.machine(full=True).params, MACHINE_TYPES[type_id]
    rot, st = m.imports["rotor"], m.imports["stator"]
    assert (2 * rot.zp, st.n_slot) == (2 * p0["Zp"], p0["N_slot"])
    assert rot.r_gap == pytest.approx(mt.outer_radius(p0), abs=2e-5)  # (nodes on a 1e-5 mm grid)
    assert st.r_gap == pytest.approx(p0["R_out"] if mt.arrangement == "outer" else p0["R_in"], abs=2e-5)
    assert m.get("air_gap") == pytest.approx(m0.get("air_gap"), abs=3e-5)
    assert m.valid
    a0, a1 = _role_areas(m0.machine(full=True)), _role_areas(m.machine(full=True))
    assert set(a0) == set(a1)
    for k in a0:
        assert a1[k] == pytest.approx(a0[k], rel=1e-3), k


def test_spm_magnet_is_one_outline_and_one_point_marks_it(tmp_path):
    """The north / south halves of an SPM magnet are one outline in the export; one point anywhere in a
    magnet gives the whole magnet and the 1 mm air gap."""
    m0 = Model("spmsm")
    path = str(tmp_path / "spm.dxf")
    m0.export_geometry(path, full=True)
    doc = ezdxf.readfile(path)
    magnets = [e for e in doc.modelspace() if e.dxf.layer.startswith("ROTOR_MAGNETS")]
    assert len(magnets) == 2 * m0.get("pole_pairs")
    assert {e.dxf.layer for e in doc.modelspace() if "COIL" in e.dxf.layer} == {"STATOR_COIL"}  # one per slot
    # the circles of the model are exact arcs: bore, outside, rotor surface, shaft
    bulged = [e for e in doc.modelspace() if any(abs(b) > 0 for *_, b in e.get_points("xyseb"))]
    radii = {round(math.hypot(x, y), 9) for e in bulged for x, y, *_ in e.get_points("xyseb")}
    assert {73.0, 115.0, 72.0} <= radii
    parametric = sum(g.area for k, g in m0.machine(full=True).rotor.items() if k.startswith("magnets"))
    pitch = 360.0 / 54
    stator = {"iron": P(110, 0.5), "coil": P(85, pitch / 2 - 1.2), "wedge": P(75.4, pitch / 2)}
    for r in (69.0, 71.0):  # the inner or the outer half
        m = Model().import_dxf(path, "both", rotor={"iron": P(50, 1), "shaft": (0, 0), "magnet": P(r, 30)},
                               stator=stator)
        mach = m.machine(full=True)
        assert sum(g.area for k, g in mach.rotor.items() if k.startswith("magnets")) == pytest.approx(parametric,
                                                                                                      rel=1e-3)
        assert m.get("air_gap") == pytest.approx(1.0, abs=3e-5) and "barriers" not in mach.rotor
        # parallel magnetisation along the pole axis, as the parametric SPM in FEMM
        _, para, _ = m.imports["rotor"].build(6)
        for (x, y), ang in para["magnet_dirs"]:
            axis = (math.floor(math.degrees(math.atan2(y, x)) % 360 / 60) + 0.5) * 60
            assert min(abs((ang - axis + 180) % 360 - 180), abs((ang - axis) % 360 - 180)) < 1e-3


def test_halbach_segments_stay_separate(tmp_path):
    """Touching magnets of different magnetisation (Halbach segments) are not joined by the export."""
    m0 = Model("spmsm_halbach")
    path = str(tmp_path / "h.dxf")
    m0.export_geometry(path, full=True)
    doc = ezdxf.readfile(path)
    n = sum(1 for e in doc.modelspace() if e.dxf.layer.startswith("ROTOR_MAGNETS"))
    assert n == len(m0.machine(full=True).rotor_para["magnet_dirs"]) > 2 * m0.get("pole_pairs")


def test_blocks_on_layer_0_take_the_layer_of_the_insert(tmp_path):
    """Block entities on layer 0 lie on the layer of their INSERT (CAD convention)."""
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4
    blk = doc.blocks.new("MAG")
    half = 0.8 * 180.0 / 6
    b = math.tan(math.radians(2 * half) / 4)
    blk.add_lwpolyline([(*P(R_FE, -half), 0, 0, b), (*P(R_FE, half), 0, 0, 0), (*P(R_M, half), 0, 0, -b),
                        (*P(R_M, -half), 0, 0, 0)], format="xyseb", close=True, dxfattribs={"layer": "0"})
    msp = doc.modelspace()
    for r in (R_SH, R_FE):
        msp.add_circle((0, 0), r, dxfattribs={"layer": "ROTOR"})
    for k in range(6):
        msp.add_blockref("MAG", (0, 0), dxfattribs={"layer": "MAGNET", "rotation": 60.0 * k})
    path = str(tmp_path / "blocks.dxf")
    doc.saveas(path)
    assert {ly["name"] for ly in dxf_layers(path)} == {"ROTOR", "MAGNET"}
    res = import_dxf(path, "rotor", SPM_POINTS, layers=["ROTOR", "MAGNET"])
    assert 2 * res["rotor"].zp == 6


def _ring_rotor(path, gap: float = 0.0, spur: bool = False) -> None:
    """A rotor (shaft, lamination r = 72 mm with four pockets) and a stator bore circle r = 73 mm. ``gap``: the
    lamination's outline open by this gap; ``spur``: the outline ends just past its own start and runs on (the
    end lies 0.3 µm from its own line)."""
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_circle((0, 0), 20.0)
    msp.add_circle((0, 0), 73.0, dxfattribs={"layer": "STATOR"})
    ring = [P(72.0, k * 0.5) for k in range(720)]
    if spur:
        ring.insert(1, P(72.0, 0.0003 / 72.0 * 180 / math.pi))  # a vertex 0.3 µm after the start
        u = (ring[1][0] - ring[0][0], ring[1][1] - ring[0][1])
        n = math.hypot(*u)
        start = (ring[0][0] + 0.5 * u[0] / n, ring[0][1] + 0.5 * u[1] / n)  # the start pushed 0.5 mm on
        msp.add_lwpolyline([start, *ring[1:], ring[0]], close=False)
    elif gap:
        a = math.degrees(gap / 72.0)
        msp.add_arc((0, 0), 72.0, a, 360.0)
    else:
        msp.add_lwpolyline(ring, close=True)
    for k in range(4):
        c = 45.0 + 90.0 * k
        x0, y0 = P(60.0, c)
        msp.add_lwpolyline([(x0 + dx * math.cos(math.radians(c)) - dy * math.sin(math.radians(c)),
                             y0 + dx * math.sin(math.radians(c)) + dy * math.cos(math.radians(c)))
                            for dx, dy in ((-2, -8), (2, -8), (2, 8), (-2, 8))], close=True)
    doc.saveas(path)


RING_POINTS = [RegionPoint("rotor", "shaft", 0.0, 0.0), RegionPoint("rotor", "iron", 40.0, 1.0),
               RegionPoint("rotor", "magnet", *P(60.0, 45.0))]


def test_outline_ending_on_its_own_line_closes(tmp_path):
    """A lamination outline whose end lies within the tolerance of its own line (here 0.3 µm, with a spur
    of 0.5 mm) closes; the rotor ends at r = 72 mm (the air gap must not join the lamination)."""
    path = str(tmp_path / "spur.dxf")
    _ring_rotor(path, spur=True)
    d = read_dxf(path)
    assert d.open_contours == []
    res = import_dxf(path, "rotor", RING_POINTS)
    assert res["rotor"].r_gap == pytest.approx(72.0, abs=2e-5) and 2 * res["rotor"].zp == 4


@pytest.mark.parametrize("gap", [0.05, 0.5])
def test_open_lamination_outline_is_reported(gap, tmp_path):
    """A real gap in the lamination's outer outline is an open contour; the import is refused with it."""
    path = str(tmp_path / f"gap{gap}.dxf")
    _ring_rotor(path, gap=gap)
    d = read_dxf(path)
    assert len(d.open_contours) == 1 and d.open_contours[0]["gap"] == pytest.approx(gap, rel=1e-3)
    with pytest.raises(DxfImportError, match="Open contour"):
        import_dxf(path, "rotor", RING_POINTS)


def test_congruent_unmarked_regions_are_reported(tmp_path):
    """A region with the shape of a marked magnet that gets no role (wrong pole count given) is reported."""
    path = str(tmp_path / "spm.dxf")
    _spm_rotor(path, 6, "circle")
    res = import_dxf(path, "rotor", SPM_POINTS, poles=2)
    assert any("look like a marked magnet" in w for w in res["warnings"])


# ------------------------------------------------------------------------------------------------ dialog
@pytest.fixture
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    return qt.QApplication.instance() or qt.QApplication([])


def test_dialog_fits_the_screen_and_keeps_its_points_on_no(qt_app, tmp_path):
    """The start size is at most the free screen area, Import and Cancel in view. Declining the
    question on Import (discard the results?) keeps the dialog and its points."""
    from PySide6.QtWidgets import QDialogButtonBox

    from torqueforge.gui.dxf_dialog import DxfImportDialog

    path = str(tmp_path / "spm.dxf")
    _spm_rotor(path, 6, "circle")
    answers = []
    dlg = DxfImportDialog(path, part="rotor", points=list(SPM_POINTS), confirm=lambda: answers.pop(0))
    dlg.show()
    qt_app.processEvents()
    avail = dlg.screen().availableGeometry()
    assert dlg.width() <= avail.width() and dlg.height() <= avail.height()
    ok = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)
    bottom = ok.mapTo(dlg, ok.rect().bottomLeft()).y()
    assert ok.isVisible() and 0 < bottom <= dlg.height()
    dlg._timer.stop()
    dlg._detect()
    assert dlg.result is not None
    answers.append(False)  # "No": stays open, points kept
    dlg.accept()
    assert dlg.isVisible() and len(dlg.points) == 3 and dlg.result is not None
    answers.append(True)
    dlg.accept()
    assert not dlg.isVisible() and dlg.result is not None
    dlg.close()


def test_dialog_table_takes_a_decimal_comma_and_shows_its_heading(qt_app, tmp_path):
    """"12,5" in the point table is 12.5 (a wrong entry is reported, not dropped silently); the
    columns are at least as wide as their headings."""
    from torqueforge.gui.dxf_dialog import DxfImportDialog

    path = str(tmp_path / "spm.dxf")
    _spm_rotor(path, 6, "circle")
    dlg = DxfImportDialog(path, part="rotor", points=list(SPM_POINTS))
    dlg.show()
    qt_app.processEvents()
    dlg.table.item(1, 2).setText("36,5")
    assert dlg.points[1].x == 36.5 and dlg.table.item(1, 2).text() == "36.5"
    dlg.table.item(2, 4).setText("30,25")
    assert dlg.points[2].direction == 30.25
    dlg.table.item(1, 3).setText("abc")
    assert dlg.points[1].y == 0.0 and "no number" in dlg.info.text()
    head = dlg.table.horizontalHeader()
    fm = head.fontMetrics()
    for c in range(dlg.table.columnCount()):
        text = dlg.table.horizontalHeaderItem(c).text()
        assert head.sectionSize(c) >= fm.horizontalAdvance(text), text
    dlg.close()


def test_matrix_apply_says_when_the_machine_keeps_its_configuration(qt_app):
    """"Apply to Machine" refused by the machine (an imported drawing fixes slots and poles) says so – not
    "Applied …" – and the matrix keeps the machine's configuration."""
    from torqueforge.gui.winding_panel import WindingPanel

    panel = WindingPanel()
    panel.set_config(54, 6)
    refuse = lambda slots, poles: panel.set_config(54, 6)  # what MainWindow does for an import
    panel.config_selected.connect(refuse)
    panel._pending = (36, 12, 3)
    panel.apply_pending()
    assert "Not applied" in panel.pending_label.text() and (panel.slots, panel.poles) == (54, 6)
    panel.config_selected.disconnect(refuse)
    panel._pending = (36, 6, 5)
    panel.apply_pending()
    assert panel.pending_label.text().startswith("Applied") and (panel.slots, panel.poles) == (36, 6)
