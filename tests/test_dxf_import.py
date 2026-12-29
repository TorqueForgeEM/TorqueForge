"""DXF import: faces of a drawing, symmetry and pole / slot axis of parametric machines written as DXF (turned by
an odd angle), the imported machine in inputs, project files and scripts, and (FEMM) the torque of an imported
machine against the parametric one."""

import math
import os

import pytest
import shapely
from shapely import affinity
from shapely.geometry import Point

ezdxf = pytest.importorskip("ezdxf")

from torqueforge import core
from torqueforge.api import Model
from torqueforge.dxf_import import RegionPoint, import_dxf, read_dxf
from torqueforge.geometry import MACHINE_TYPES, default_params, generate_machine

ROTOR_ROLE = {"iron": "iron", "shaft": "shaft", "magnets_north": "magnet", "magnets_south": "magnet",
              "coil_left": "coil", "coil_right": "coil", "coil": "coil", "wedge": "wedge",
              "separator_left": "wedge", "separator_right": "wedge"}
STATOR_ROLE = {"iron": "iron", "coil_left": "coil", "coil_right": "coil", "wedge": "wedge"}
TURN = 17.0  # the drawing is the parametric machine turned by this angle


def _parts(g):
    if g is None or g.is_empty:
        return []
    return [q for q in shapely.get_parts(shapely.make_valid(g)) if q.geom_type == "Polygon" and q.area > 1e-6]


def write_machine_dxf(type_id: str, path, sector: bool = False, units: int = 4, layered: bool = False,
                      skip: tuple[str, ...] = ()) -> list[RegionPoint]:
    """The parametric machine as a DXF drawing (closed polylines, turned by TURN): the points a user would set –
    one in one region of every role. ``layered``: every region key on a layer of its own ("rotor_iron", …);
    ``skip``: region keys left out."""
    p, mt = default_params(type_id), MACHINE_TYPES[type_id]
    m = generate_machine(type_id, p, full_machine=True)
    r_gap = mt.outer_radius(p)
    disk = Point(0, 0).buffer(r_gap, 4096)
    clip = Point(0, 0).buffer(1e4, 64).difference(disk) if mt.arrangement == "outer" else disk  # as FEMM cuts
    if sector:  # exactly one pole (its slots: whole slots between two tooth centres)
        from torqueforge.dxf_import import _pie

        pole = _pie(0.0, 180.0 / p["Zp"], 1e4)
        m.rotor = {k: (g.intersection(pole) if g is not None else g) for k, g in m.rotor.items()}
        m.stator = {k: (g.intersection(pole) if g is not None else g) for k, g in m.stator.items()}
    scale = {4: 1.0, 6: 1e-3}[units]
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = units
    msp = doc.modelspace()
    points, clicked = [], set()
    for part, polys, roles in (("rotor", m.rotor, ROTOR_ROLE), ("stator", m.stator, STATOR_ROLE)):
        for key, g in polys.items():
            if key == "inter_magnet_air" or key in skip:
                continue
            if part == "rotor" and g is not None:
                g = g.intersection(clip)
            for q in _parts(g):
                q = affinity.rotate(q, TURN, origin=(0, 0))
                for ring in (q.exterior, *q.interiors):
                    msp.add_lwpolyline([(x * scale, y * scale) for x, y in list(ring.coords)[:-1]], close=True,
                                       dxfattribs={"layer": f"{part}_{key}"} if layered else None)
                role = roles.get(key)
                if role and (part, key) not in clicked:  # one click per kind of region
                    clicked.add((part, key))
                    rp = q.representative_point()
                    points.append(RegionPoint(part, role, rp.x, rp.y))
    doc.saveas(path)
    return points


def test_faces_units_and_construction_lines(tmp_path):
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6  # metres
    doc.linetypes.add("CENTER", pattern=[0.002, 0.001, -0.0005])
    doc.layers.add("AXES", linetype="CENTER")
    msp = doc.modelspace()
    msp.add_circle((0, 0), 0.010)
    msp.add_circle((0, 0), 0.020)
    msp.add_line((-0.03, 0), (0.03, 0), dxfattribs={"layer": "AXES"})  # a centre line through everything
    path = tmp_path / "rings.dxf"
    doc.saveas(path)
    d = read_dxf(str(path))
    areas = sorted(f.area for f in d.faces)
    assert len(d.faces) == 2  # the centre line does not cut the faces
    assert areas[0] == pytest.approx(math.pi * 10**2, rel=1e-3)  # mm
    assert areas[1] == pytest.approx(math.pi * (20**2 - 10**2), rel=1e-3)
    assert d.face_at(15.0, 0.5) is not None and d.face_at(30.0, 0.0) is None


@pytest.mark.parametrize("type_id", ["ipmsm_v", "eesm", "synrm", "ipmsm_spoke", "outer_spmsm", "outer_ipmsm_v"])
def test_symmetry_and_axes_of_parametric_machines(type_id, tmp_path):
    path = tmp_path / f"{type_id}.dxf"
    points = write_machine_dxf(type_id, path)
    res = import_dxf(str(path), "both", points)
    p = default_params(type_id)
    rot, sta = res["detections"]["rotor"], res["detections"]["stator"]
    assert (rot.poles, sta.slots) == (2 * p["Zp"], p["N_slot"])
    outer = MACHINE_TYPES[type_id].arrangement == "outer"
    assert rot.outer is outer and (sta.outer is outer)
    # the import turned back into the parametric frame: pole axis and slot axis where the parametric ones are
    for det, pitch in ((rot, 180.0 / p["Zp"]), (sta, 360.0 / p["N_slot"])):
        err = ((det.rotation + TURN) + pitch / 2) % pitch - pitch / 2
        assert abs(err) < 0.01, (det.part, err)
    assert res["rotor"].r_gap == pytest.approx(MACHINE_TYPES[type_id].outer_radius(p), abs=0.02)


def test_sector_drawing_and_units(tmp_path):
    path = tmp_path / "sector.dxf"
    points = write_machine_dxf("ipmsm_v", path, sector=True, units=6)  # the drawing in metres, the points in mm
    res = import_dxf(str(path), "both", points)
    p = default_params("ipmsm_v")
    assert not res["detections"]["rotor"].full
    assert (res["detections"]["rotor"].poles, res["detections"]["stator"].slots) == (2 * p["Zp"], p["N_slot"])


def test_imported_machine_in_inputs_projects_and_scripts(tmp_path):
    from torqueforge.project import load, save
    from torqueforge.scripting import python_script

    path = tmp_path / "m.dxf"
    points = write_machine_dxf("eesm", path)
    spec = {}
    for pt in points:
        spec.setdefault(pt.part, {}).setdefault(pt.role, []).append((pt.x, pt.y))
    m = Model("ipmsm_v").import_dxf(str(path), "both", rotor=spec["rotor"], stator=spec["stator"])
    assert m.type_id == "eesm"  # field coils, no magnets
    assert m.imports["rotor"] is not None and m.imports["stator"] is not None and m.check() == []
    machine = m.machine(full=True)
    assert machine.valid and machine.rotor["coil"].area > 0
    # project file: the import is plain data and gives the same machine
    save(str(tmp_path / "p.tqf"), m.inputs)
    again = Model.from_inputs(load(str(tmp_path / "p.tqf")).inputs)
    assert core.signature_of(again.inputs) == core.signature_of(m.inputs)
    assert again.imports["rotor"].source == "m.dxf"  # (no folders in the file, and the results stay valid)
    # model script: the import call with its points
    script = python_script(m.inputs)
    assert "model.import_dxf(" in script and "'both'" in script
    # rotor only: the parametric stator follows the imported rotor, the air gap stays
    gap = Model("eesm").get("air_gap")
    r = Model("eesm").import_dxf(str(path), "rotor", rotor=spec["rotor"])
    assert r.imports["stator"] is None and r.get("air_gap") == pytest.approx(gap, abs=1e-3) and r.valid
    back = r.remove_import("rotor")
    assert back.imports["rotor"] is None and back.valid and back.get("air_gap") == pytest.approx(gap, abs=1e-3)


def test_given_magnetisation_passes_on_to_the_copies(tmp_path):
    path = tmp_path / "v.dxf"
    points = write_machine_dxf("ipmsm_v", path)
    magnet = next(pt for pt in points if pt.role == "magnet")
    auto = import_dxf(str(path), "rotor", points)["rotor"]
    magnet.direction = 33.0  # a direction by hand (drawing frame)
    given = import_dxf(str(path), "rotor", points)["rotor"]
    a = {round(d, 3) for _, _, d in auto.pieces if d is not None}
    g = {round(d, 3) for _, _, d in given.pieces if d is not None}
    # the clicked magnet and its copies take the given direction, the other magnets stay automatic
    assert a != g and len(g) > len(a)


@pytest.mark.femm
@pytest.mark.parametrize("part", ["both", "rotor", "stator"])
def test_imported_machine_gives_the_parametric_torque(part, tmp_path):
    path = tmp_path / "ipm.dxf"
    points = write_machine_dxf("ipmsm_v", path)
    spec = {}
    for pt in points:
        spec.setdefault(pt.part, {}).setdefault(pt.role, []).append((pt.x, pt.y))
    ref = Model("ipmsm_v").run("static", workdir=str(tmp_path)).study.static.torque_nm
    m = Model("ipmsm_v").import_dxf(str(path), part, rotor=spec["rotor"] if part != "stator" else None,
                                    stator=spec["stator"] if part != "rotor" else None)
    t = m.run("static", workdir=str(tmp_path)).study.static.torque_nm
    assert t == pytest.approx(ref, rel=0.01)  # the drawing's bore is 9 µm wider than the exact arc of FEMM


def test_import_settings_layers_and_tolerance_are_kept(tmp_path):
    """Overrides, layers and tolerance of an import reach the project and the model script; the dialog keeps
    "rotor inside the stator" and the layers of an earlier import (Edit Import…)."""
    from torqueforge.scripting import python_script

    path = tmp_path / "m.dxf"
    points = write_machine_dxf("eesm", path)
    spec = {}
    for pt in points:
        spec.setdefault(pt.part, {}).setdefault(pt.role, []).append((pt.x, pt.y))
    m = Model("ipmsm_v").import_dxf(str(path), "both", rotor=spec["rotor"], stator=spec["stator"], rotor_outer=False,
                                    tolerance=2e-3)
    data = m.inputs["dxf"]["rotor"]
    assert data["settings"] == {"rotor_outer": False} and data["tolerance"] == 2e-3
    script = python_script(m.inputs)
    assert "rotor_outer=False" in script and "tolerance=0.002" in script

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.dxf_import import dxf_layers
    from torqueforge.gui.dxf_dialog import DxfImportDialog

    names = [ly["name"] for ly in dxf_layers(str(path))]
    dlg = DxfImportDialog(str(path), settings={"rotor_outer": False}, layers=names[:1])
    assert dlg.settings()["rotor_outer"] is False and dlg.layer_names() == names[:1]
    dlg.close()


def test_open_and_overshooting_outlines():
    """A gap wider than the tolerance is an open contour (where, how wide); lines running past a corner are not."""
    from torqueforge.dxf_import import faces_from_lines

    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    gap = faces_from_lines([[(0.05, 0), *square[1:], (0, 0)], [(-5, -5), (15, -5)]], layers=["POCKET", "OTHER"])
    assert not gap.faces and len(gap.open_contours) == 1
    oc = gap.open_contours[0]
    assert oc["layer"] == "POCKET" and oc["gap"] == pytest.approx(0.05) and (oc["x"], oc["y"]) == pytest.approx(
        (0.025, 0.0))
    assert "Open contour on layer POCKET near (0.025, 0.000) mm – gap 0.05 mm" in gap.warnings[0]
    # four lines crossing at the corners, 0.3 mm past them: one closed face, nothing open
    over = faces_from_lines([[(-0.3, 0), (10.3, 0)], [(10, -0.3), (10, 10.3)], [(10.3, 10), (-0.3, 10)],
                             [(0, 10.3), (0, -0.3)]])
    assert len(over.faces) == 1 and over.open_contours == [] and over.warnings == []
    # a sharp corner (10°): the two ends running 0.3 mm past it are only 0.05 mm apart – still no open contour
    c, s = math.cos(math.radians(10)), math.sin(math.radians(10))
    sharp = faces_from_lines([[(-0.3, 0), (20, 0)], [(-0.3 * c, -0.3 * s), (20 * c, 20 * s)], [(19.9, -1), (19.6, 5)]])
    assert len(sharp.faces) == 1 and sharp.open_contours == []


def _open_pocket_dxf(tmp_path, opened: bool = True):
    """An IPM rotor drawn as a CAD user would: the lamination with its pockets (no extra barrier outlines), one pocket
    left open by 0.05 mm (its first vertex moved along the first edge). Returns (path, points, gap position)."""
    import numpy as np

    path = tmp_path / ("gap.dxf" if opened else "closed.dxf")
    points = write_machine_dxf("ipmsm_v", path, layered=True, skip=("barriers",))
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()
    pocket = min(msp.query('LWPOLYLINE[layer=="rotor_iron"]'), key=lambda e: len(e))  # a hole ring of the iron
    p = np.array(pocket.get_points("xy"))
    u = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
    if opened:
        msp.add_lwpolyline(np.vstack([p[0] + 0.05 * u, p[1:], p[:1]]), close=False,
                           dxfattribs={"layer": "rotor_iron"})
        msp.delete_entity(pocket)
    doc.saveas(path)
    return str(path), points, p[0] + 0.025 * u


def test_open_pocket_is_reported_and_refused(tmp_path):
    from torqueforge.dxf_import import DxfImportError

    path, points, where = _open_pocket_dxf(tmp_path, opened=False)
    p = default_params("ipmsm_v")
    assert import_dxf(path, "both", points)["detections"]["rotor"].poles == 2 * p["Zp"]  # closed: fine

    path, points, where = _open_pocket_dxf(tmp_path)
    d = read_dxf(path)
    assert len(d.open_contours) == 1
    oc = d.open_contours[0]
    assert oc["layer"] == "rotor_iron" and oc["gap"] == pytest.approx(0.05, abs=1e-6)
    assert math.dist((oc["x"], oc["y"]), where) < 1e-3
    with pytest.raises(DxfImportError) as err:  # one pocket less: no pole symmetry – refused, not "1 poles"
        import_dxf(path, "both", points)
    msg = str(err.value)
    assert f"Open contour on layer rotor_iron near ({oc['x']:.3f}, {oc['y']:.3f}) mm – gap 0.05 mm" in msg
    assert "Only 1 pole found" in msg and isinstance(err.value, ValueError) and "rotor" in err.value.detections
    # the model API: a clear ValueError, the model stays as it was
    spec = {}
    for pt in points:
        spec.setdefault(pt.part, {}).setdefault(pt.role, []).append((pt.x, pt.y))
    m = Model("ipmsm_v")
    before = core.signature_of(m.inputs)
    with pytest.raises(ValueError, match="Open contour on layer rotor_iron"):
        m.import_dxf(path, "both", rotor=spec["rotor"], stator=spec["stator"])
    assert core.signature_of(m.inputs) == before and m.imports["rotor"] is None and m.valid


def test_dialog_refuses_an_open_pocket_and_says_why(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    app = qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui.dxf_dialog import DxfImportDialog

    path, points, _ = _open_pocket_dxf(tmp_path)
    dlg = DxfImportDialog(path, points=points)
    dlg._timer.stop()
    dlg._detect()
    ok = dlg.buttons.button(qt.QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled() and dlg.result is None
    assert "Open contour on layer rotor_iron" in dlg.info.text() and "Import is not possible" in dlg.info.text()
    assert "Open contour" in ok.toolTip()
    assert dlg._detections.get("rotor") is not None  # the preview still shows what was found
    dlg.accept()  # (Enter, a script): nothing is imported
    assert dlg.result is None
    # the result box is in view at the default size (under the drawing, not below the layer list)
    dlg.show()
    app.processEvents()
    box = dlg.info_scroll
    top_left = box.mapTo(dlg, box.rect().topLeft())
    assert box.isVisible() and box.height() >= 80 and 0 <= top_left.y() and top_left.y() + 80 <= dlg.height()
    dlg.close()
    # a closed drawing: Import on
    path, points, _ = _open_pocket_dxf(tmp_path, opened=False)
    dlg = DxfImportDialog(path, points=points)
    dlg._timer.stop()
    dlg._detect()
    assert dlg.buttons.button(qt.QDialogButtonBox.StandardButton.Ok).isEnabled() and dlg.result is not None
    dlg.close()
