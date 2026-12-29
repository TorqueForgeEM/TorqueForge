"""Exports and interop: CSV files that MATLAB / Python read as numbers with clear column names, the efficiency map as
a full grid, the Excel workbook, errors that are reported, and model scripts of earlier versions."""

import csv
import json
import math
import os
import sys
import warnings
import zipfile

import numpy as np
import pytest

from torqueforge.api import Model
from torqueforge.femm.efficiency import EFFICIENCY_QUANTITIES, EfficiencyMap
from torqueforge.femm.report import (
    _FULL_PRECISION,
    INFO_FILE,
    Table,
    _efficiency_tables,
    _f,
    previous_export_files,
    sheet_name,
    summary_table,
    write_csv_tables,
    write_xlsx_tables,
)
from torqueforge.xlsx import read_workbook, write_workbook

DATA = os.path.join(os.path.dirname(__file__), "data")


# ---------------------------------------------------------------------------------------------- summary table
def test_summary_values_are_exact_numbers_and_pairs_get_columns():
    """No rounded display text, no "a / b" text pairs, texts in their own column."""
    def rows():  # as report.summary_rows builds them
        return [("Rotation", "## Torque", "", ""),
                ("Rotation", "Mean torque", _f(15828.7123456), "W"),
                ("Rotation", "Torque min / max", f"{_f(52.2237902)} / {_f(57.8236213)}", "Nm"),
                ("Rotation", "  at speed / torque", f"{_f(2750.0)} / {_f(28.0297)}", "rpm / Nm"),
                ("Rotation", "Duration / samples", f"{_f(1800.0)} / 1801", "s / –"),
                ("Rotation", "Connection", "star (Y)", ""),
                ("Rotation", "Note", "a note\nover two lines", ""),
                ("Rotation", "Lift-off speed", _f(math.inf), "rpm")]

    shown = rows()
    assert shown[1][2] == "15829" and shown[1][2].value == 15828.7123456  # the table shows 3 digits, keeps the value
    assert shown[2][2] == "52.2 / 57.8"
    token = _FULL_PRECISION.set(True)
    try:
        exact = rows()
    finally:
        _FULL_PRECISION.reset(token)
    t = summary_table(shown, exact)
    assert t.header == ["section", "quantity", "value", "unit", "value_2", "unit_2", "text"]
    rows = {r[1]: r for r in t.rows}
    assert "## Torque" not in rows  # sub-headings left out
    assert rows["Mean torque"][2:4] == [15828.7123456, "W"]
    assert rows["Torque min / max"][2:6] == [52.2237902, "Nm", 57.8236213, "Nm"]  # exact, both in their own column
    assert rows["Torque min / max – at speed / torque"][2:6] == [2750.0, "rpm", 28.0297, "Nm"]  # named with its row
    assert rows["Duration / samples"][2:6] == [1800.0, "s", 1801.0, ""]
    assert rows["Connection"][2] == "" and rows["Connection"][-1] == "star (Y)"
    assert rows["Note"][-1] == "a note over two lines"  # one line per row (MATLAB readtable)
    assert rows["Lift-off speed"][2] == math.inf


def test_summary_csv_has_a_bom_and_raw_files_stay_ascii(tmp_path):
    """Excel reads °, Ω, … of summary.csv (BOM); the numeric files stay plain (csv.DictReader keys, numpy)."""
    summary = summary_table([("Model", "Phase resistance R_s", _f(0.1163865), "mΩ")])
    raw = Table("torque_speed", ["speed_rpm", "torque_Nm"], [[0.0, 10.0], [100.0, math.nan]])
    paths = write_csv_tables(str(tmp_path), [summary, raw], "ipmsm_v")
    assert [os.path.basename(p) for p in paths] == ["summary.csv", "torque_speed.csv", INFO_FILE]
    assert (tmp_path / "summary.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert not (tmp_path / "torque_speed.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    a = np.genfromtxt(tmp_path / "torque_speed.csv", delimiter=",", names=True)
    assert a.dtype.names == ("speed_rpm", "torque_Nm") and np.isnan(a["torque_Nm"][1])
    with open(tmp_path / "summary.csv", encoding="utf-8-sig") as fh:
        row = next(csv.DictReader(fh))
    assert float(row["value"]) == 0.1163865 and row["unit"] == "mΩ"
    info = (tmp_path / INFO_FILE).read_text(encoding="utf-8")
    assert "- summary.csv:" in info and "- torque_speed.csv: 2 rows × 2 columns" in info and "_peak" in info


def test_a_new_export_removes_only_the_files_of_the_earlier_export(tmp_path):
    """The files of an earlier export that the new one does not write (EESM -> IPM: field_levels.csv) go;
    files of the user stay."""
    one = [Table("summary", ["section"], [["a"]]), Table("field_levels", ["i_f_A"], [[1.0]])]
    write_csv_tables(str(tmp_path), one)
    (tmp_path / "my_notes.csv").write_text("x\n1\n")
    assert previous_export_files(str(tmp_path)) == {"summary.csv", "field_levels.csv", INFO_FILE}
    write_csv_tables(str(tmp_path), [Table("summary", ["section"], [["b"]])])
    assert sorted(os.listdir(tmp_path)) == [INFO_FILE, "my_notes.csv", "summary.csv"]


# ---------------------------------------------------------------------------------------------- efficiency map
def _effmap(generator: bool = False) -> EfficiencyMap:
    speeds = np.linspace(0.0, 7100.0, 4) + np.array([0.0, 0.0, 1e-12 * 7100, 0.0])  # rounding noise on the axis
    torques = np.linspace(0.0, 30.0, 3)
    keys = [k for k in EFFICIENCY_QUANTITIES if k not in ("i_f", "p_field", "p_pm", "p_sleeve", "p_wedge")]
    rng = np.random.default_rng(1)
    data = {k: rng.uniform(1.0, 100.0, (3, 4)) for k in keys}
    for k in keys:
        data[k][2, 3] = np.nan  # outside the limit
    env = np.array([30.0, 30.0, 25.0, 12.0])
    m = EfficiencyMap(speeds, torques, data, env, 300.0, 100.0, 0.01, 0.0, "A", False, generator=generator,
                      edge={k: rng.uniform(1.0, 2.0, 4) for k in keys})
    if not generator:
        m.generator_map = _effmap(True)
    return m


def test_efficiency_map_csv_is_the_full_grid_with_limit_curve_and_generator_part():
    """Every grid cell (NaN outside), reshapes to (speeds, torques); the limit curve and the generator
    part as files of their own; names say peak / rms, phase / line, with units."""
    em = _effmap()
    tables = {t.name: t for t in _efficiency_tables("me", em)}
    assert set(tables) == {"efficiency_map_me", "efficiency_map_me_limit", "efficiency_map_me_generator",
                           "efficiency_map_me_generator_limit"}
    t = tables["efficiency_map_me"]
    a = np.array(t.rows, dtype=float)
    assert a.shape == (12, len(t.header))
    col = {h: a[:, j] for j, h in enumerate(t.header)}
    assert np.array_equal(col["eta_pct"].reshape(4, 3).T, em.data["eta"], equal_nan=True)
    assert np.array_equal(col["voltage_phase_peak_V"].reshape(4, 3).T, em.data["voltage"], equal_nan=True)
    assert np.allclose(col["p_mech_W"].reshape(4, 3).T, 1e3 * em.data["p_mech"], equal_nan=True, rtol=1e-15)
    assert col["speed_rpm"][6] == 4733.333333333 or abs(col["speed_rpm"][6] - 14200 / 3) < 1e-6
    assert col["speed_rpm"][9] == 7100.0  # without the rounding noise of the axis
    for name in ("current_phase_peak_A", "current_phase_rms_A", "current_line_rms_A", "voltage_line_rms_V",
                 "gamma_deg_el", "psi_peak_Wb"):
        assert name in t.header
    assert "current" not in t.header and "voltage" not in t.header
    lim = np.array(tables["efficiency_map_me_limit"].rows, dtype=float)
    assert np.array_equal(lim[:, 1], em.envelope)
    g = np.array(tables["efficiency_map_me_generator"].rows, dtype=float)
    tq = g[:, 1].reshape(4, 3)
    assert np.all(tq <= 0) and np.all(np.diff(tq, axis=1) > 0)  # braking torque negative, ascending
    assert np.array_equal(g[:, 2].reshape(4, 3)[:, ::-1].T, em.generator_map.data["eta"], equal_nan=True)


# ---------------------------------------------------------------------------------------------- Excel workbook
def test_xlsx_workbook_holds_numbers_and_round_trips(tmp_path):
    """One sheet per table, numbers as numbers (no locale), NaN as an empty cell, valid sheet names."""
    path = str(tmp_path / "r.xlsx")
    write_workbook(path, [("summary", [["quantity", "value", "unit"], ["R_s", 25.1, "mΩ"], ["Solver time", 29.4, "s"],
                                       ["nan", math.nan, ""], ["ctrl\x01char <&>", 1e-12, None]]),
                          ("a/b:c" * 10, [["x"], [1]]), ("SUMMARY", [["y"], [True]])])
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert {"[Content_Types].xml", "xl/workbook.xml", "xl/styles.xml", "xl/worksheets/sheet3.xml"} <= set(z.namelist())
        assert '<v>25.1</v>' in z.read("xl/worksheets/sheet1.xml").decode()
    book = read_workbook(path)
    names = list(book)
    assert names[0] == "summary" and len(names[1]) <= 31 and "/" not in names[1] and names[2].lower() != "summary"
    rows = book["summary"]
    assert rows[1] == ["R_s", 25.1, "mΩ"] and rows[2][1] == 29.4
    assert rows[3] == ["nan"]  # NaN: empty cell
    assert rows[4] == ["ctrlchar <&>", 1e-12]


def test_results_workbook_has_a_sheet_per_table_and_info(tmp_path):
    tables = [summary_table([("Model", "Stack length", _f(90.0), "mm")]),
              Table("flux_density_period_open_circuit", ["element", "B_max_T"], [[0, 1.5]]),
              Table("efficiency_map_weighted_generator_limit", ["speed_rpm"], [[0.0]])]
    path = write_xlsx_tables(str(tmp_path / "results.xlsx"), tables, "ipmsm_v")
    book = read_workbook(path)
    assert list(book) == ["summary", "B_period_open_circuit", "effmap_weighted_gen_limit", "info"]
    assert all(len(sheet_name(t.name)) <= 31 for t in tables)
    assert book["summary"][1][2] == 90.0
    assert any("B_period_open_circuit: 1 rows" in (r[0] if r else "") for r in book["info"])


# ---------------------------------------------------------------------------------------------- GUI exports
@pytest.fixture
def panel(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui import results_panel as rpm

    shown = []
    monkeypatch.setattr(rpm.QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    rp = rpm.ResultsPanel()
    rp.study = object()  # (the exports below do not look into it)
    rp.losses = rp.torque_speed = rp.mech = rp.machine = rp.profile_result = None
    rp.effmaps = {}
    return rpm, rp, shown


def test_failed_csv_export_is_reported_with_file_and_cause(panel, monkeypatch, tmp_path):
    """A file open in Excel (PermissionError) – a message and an error status, not the old success."""
    rpm, rp, shown = panel
    rp.set_status("Exported 5 files to somewhere", "ok")
    monkeypatch.setattr(rpm.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rpm, "export_tables", lambda *a, **k: [Table("summary", ["section"], [["a"]])])

    def locked(folder, tables, type_id=None):
        raise PermissionError(13, "Permission denied", os.path.join(folder, "summary.csv"))

    monkeypatch.setattr(rpm, "write_csv_tables", locked)
    rp.type_id = "ipmsm_v"
    rp._export()
    assert rp.status.property("kind") == "error" and "summary.csv" in rp.status.toolTip() + rp.status.text()
    assert shown and "summary.csv" in shown[0] and "Excel" in shown[0]


def test_export_into_a_used_folder_asks_first(panel, monkeypatch, tmp_path):
    """Files that are replaced or removed are named before anything is written; No keeps them."""
    rpm, rp, _ = panel
    (tmp_path / "summary.csv").write_text("old")
    asked = []
    monkeypatch.setattr(rpm.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(rpm, "export_tables", lambda *a, **k: [Table("summary", ["section"], [["new"]])])
    monkeypatch.setattr(rpm.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or rpm.QMessageBox.StandardButton.No)
    rp.type_id = "ipmsm_v"
    rp._export()
    assert asked and "summary.csv" in asked[0] and (tmp_path / "summary.csv").read_text() == "old"


def test_export_all_plots_draws_the_graphs_with_a_colour_range(panel, monkeypatch, tmp_path):
    """The demagnetisation maps (drawn with their colour range) are exported as well."""
    rpm, rp, _ = panel
    monkeypatch.setattr(rpm.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    got = []

    def ranged(fig, lim):
        got.append(lim)
        fig.add_subplot().plot([0, 1])

    rp._graphs_all = [("Demagnetisation: d-q map", ranged), ("Torque", lambda fig: fig.add_subplot().plot([1, 0]))]
    rp._graph_opts = {"Demagnetisation: d-q map": {"crange"}}
    rp._graph_limits = {"Demagnetisation: d-q map": (0.0, 0.5)}
    rp._export_all()
    assert got == [(0.0, 0.5)] and len(list(tmp_path.glob("*.png"))) == 2
    assert rp.status.property("kind") == "ok"


def test_3d_table_export_has_numbers_inputs_and_reports_errors(monkeypatch, tmp_path):
    """The 3D table in the dialect of the 2D export, with the inputs; errors reported."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    try:
        from torqueforge3d import results3d
    except Exception as e:  # noqa: BLE001 – (3D group not installed)
        pytest.skip(f"3D view not available: {e}")
    shown = []
    monkeypatch.setattr(qt.QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    v = results3d.Flux3dResultsView()
    v._rows = [("Rotation", "Mean torque", _f(36.81234), "Nm"),
               ("Rotation", "Phase voltage (peak / rms)", "25.1 / 17.7", "V")]
    v._inputs = {"R_o": 100.0, "magnet_grade": "N42SH", "u_dc": 48.0, "template": {"a": 1}}
    path = str(tmp_path / "t.csv")
    monkeypatch.setattr(results3d.QFileDialog, "getSaveFileName", lambda *a, **k: (path, "CSV (*.csv)"))
    v._export_csv()
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by = {r["quantity"]: r for r in rows}
    assert float(by["Mean torque"]["value"]) == 36.81234
    assert by["Phase voltage (peak / rms)"]["value_2"] == "17.7"
    inputs = {r["quantity"]: r for r in rows if r["section"] == "Inputs"}
    r_o = next(r for q, r in inputs.items() if q.endswith("[R_o]"))
    assert float(r_o["value"]) == 100.0 and r_o["unit"] == "mm"
    assert any(r["text"] == "N42SH" for r in inputs.values()) and not any("[template]" in q for q in inputs)
    assert v.status.property("kind") == "ok"
    xlsx = str(tmp_path / "t.xlsx")
    monkeypatch.setattr(results3d.QFileDialog, "getSaveFileName", lambda *a, **k: (xlsx, "Excel workbook (*.xlsx)"))
    v._export_csv()
    assert read_workbook(xlsx)["results"][1][2] == 36.81234
    bad = str(tmp_path / "missing" / "t.csv")
    monkeypatch.setattr(results3d.QFileDialog, "getSaveFileName", lambda *a, **k: (bad, "CSV (*.csv)"))
    v._export_csv()
    assert v.status.property("kind") == "error" and shown


# ---------------------------------------------------------------------------------------------- scripts, files
def test_hand_written_scripts_keep_their_errors(tmp_path):
    """Only scripts TorqueForge wrote are read leniently: a typo in a script of the user still raises."""
    path = tmp_path / "mine.py"
    path.write_text("from torqueforge.api import Model\nmodel = Model('spmsm')\nmodel.set_stator(tooth_widht=4.0)\n")
    from torqueforge.scripting import load_script_model

    with pytest.raises(KeyError, match="tooth_widht"):
        load_script_model(str(path))


def test_script_keeps_an_imported_cycle_with_a_duty_profile(tmp_path, monkeypatch):
    """The import of a drive cycle does not switch a saved duty-type profile to the cycle. A file
    next to the script is written relative to the script's folder and found from any working directory."""
    from torqueforge.scripting import load_script_model

    cyc = tmp_path / "cycle.csv"
    cyc.write_text("time_s,speed_kmh\n0,0\n10,50\n20,0\n")
    m = Model("spmsm")
    m.import_drive_cycle(str(cyc))
    m.set_load_profile(load_profile=True, load_profile_source="duty")
    path = str(tmp_path / "s.py")
    m.export_script(path)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert "    'cycle.csv',\n" in text  # relative to the script's folder (no doubled backslashes)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # (the CSV is not in the working directory)
    n = load_script_model(path)
    assert n.inputs["load_profile"]["lp_source"] == "duty"
    assert n.inputs["load_data"]["cycle"] == m.inputs["load_data"]["cycle"]
    assert "import_drive_cycle(" in m.to_script("matlab")
    other = tmp_path / "other" / "s.py"  # a script written elsewhere names the file by its absolute path
    other.parent.mkdir()
    m.export_script(str(other))
    assert str(cyc).replace("\\", "/") in other.read_text(encoding="utf-8")


def test_script_keeps_the_current_of_an_invalid_geometry(tmp_path):
    """Current density driving and no valid geometry – the phase current cannot be derived on loading, so
    the script sets it too."""
    from torqueforge.scripting import load_script_model

    m = Model("ipmsm_v")
    m.set("current_density", 7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.set("slot_depth", 300.0)
    assert not m.valid
    path = str(tmp_path / "s.py")
    m.export_script(path)
    n = load_script_model(path)
    assert n.inputs == m.inputs
    assert n.inputs["excitation"]["current_drive"] == "density"


def test_scripts_are_refused_for_axial_and_transverse_flux_sessions():
    """No script of the hidden radial machine for an AFM / TFM session."""
    from torqueforge.scripting import matlab_script, python_script

    inp = Model("ipmsm_v").inputs | {"afm": {"machine_class": "axial"}}
    for writer in (python_script, matlab_script):
        with pytest.raises(ValueError, match="axial-flux"):
            writer(inp)


def test_load_profile_csv_keeps_long_times_exactly(tmp_path):
    """Times from 100000 s on are written exactly ("%g" would give 118000 for 118000.5)."""
    from torqueforge.loadprofile import LoadProfile, read_profile, write_profile

    t = np.arange(0.0, 200001.0, 0.5)[-5:]
    prof = LoadProfile("long", t, np.full(5, 1234.56789012), np.linspace(-1.0, 1.0, 5) / 3, "import")
    write_profile(str(tmp_path / "p.csv"), prof)
    back = read_profile(str(tmp_path / "p.csv"))
    assert np.array_equal(back.time + t[0], t) or np.array_equal(back.time, t - t[0])
    assert np.array_equal(back.speed_rpm, prof.speed_rpm) and np.array_equal(back.torque, prof.torque)


def test_geometry_json_export_works_for_regions_with_geometry(tmp_path):
    """Shapely regions of the dimensions are written as GeoJSON – no TypeError, no half file."""
    path = tmp_path / "g.json"
    Model("outer_spmsm").export_geometry(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data


def test_script_carries_the_imported_data_and_runs_without_the_files(tmp_path, monkeypatch):
    """A model script handed on without its CSV files still rebuilds the imported drive cycle and load
    profile – the Python and the MATLAB script carry the data (exact floats), the path stays as the origin."""
    from torqueforge.scripting import MAX_EMBEDDED_SAMPLES, load_script_model

    cyc, prof = tmp_path / "cycle.csv", tmp_path / "profile.csv"
    cyc.write_text("# My cycle\ntime_s,speed_kmh\n0,0\n10,50.123456789\n20,0\n")
    prof.write_text("time_s,speed_rpm,torque_Nm\n0,0,0\n1,1000,-5.5\n2,-1500,10\n")  # (reverse: mirrored)
    m = Model("spmsm").import_drive_cycle(str(cyc)).import_load_profile(str(prof))
    m.set_load_profile(load_profile=True, load_profile_source="cycle")
    path = tmp_path / "s.py"
    m.export_script(str(path))
    text = path.read_text(encoding="utf-8")
    assert "speed_kmh=[0.0, 50.123456789, 0.0]," in text and "torque=[0.0, -5.5, -10.0]," in text
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    (moved / "s.py").write_text(text, encoding="utf-8")  # handed on without the CSV files
    monkeypatch.chdir(moved)
    n = load_script_model(str(moved / "s.py"))
    for kind in ("cycle", "profile"):
        got, want = n.inputs["load_data"][kind], m.inputs["load_data"][kind]
        assert {k: v for k, v in got.items() if k != "path"} == {k: v for k, v in want.items() if k != "path"}
    assert n.load_profile().time.tolist() == m.load_profile().time.tolist()
    mat = m.to_script("matlab")
    assert "model.import_drive_cycle(" in mat and "'speed_kmh', py.list(num2cell([ ..." in mat
    assert "        0.0 50.123456789 0.0 ..." in mat and "'torque', py.list(num2cell([ ..." in mat
    # the API takes the data directly; the checks of the CSV import hold for them too
    with pytest.raises(ValueError, match="times must increase"):
        Model("spmsm").import_drive_cycle(time=[0, 0], speed_kmh=[1, 2])
    with pytest.raises(ValueError, match="same length"):
        Model("spmsm").import_load_profile(time=[0, 1], speed_rpm=[1], torque=[1, 2])
    assert MAX_EMBEDDED_SAMPLES >= 100_000


def test_clearing_the_results_draws_no_graph_of_them(panel, monkeypatch):
    """New / another topology while a graph is in front: hiding its tab showed the next one, which drew a graph of the
    results already gone (AttributeError)."""
    _, rp, _ = panel
    drawn, failed = [], []
    rp._graphs_all = [(name, lambda fig, n=name: drawn.append((n, rp.study))) for name in (
        "Flux Map: Torque", "Torque–Speed: Torque and Power", "Thermal: Network")]
    for cat in ("fluxmap", "torque_speed", "thermal"):
        rp.tabs.setTabVisible(rp._graph_tabs[cat], True)
    rp.tabs.setCurrentIndex(rp._graph_tabs["fluxmap"])
    assert [n for n, _ in drawn] == ["Flux Map: Torque"]
    drawn.clear()
    monkeypatch.setattr(sys, "excepthook", lambda *a: failed.append(a[1]))
    rp.clear()
    assert not failed and not drawn and rp.study is None
