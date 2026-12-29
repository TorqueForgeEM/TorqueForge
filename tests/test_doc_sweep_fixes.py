"""Documentation and command-line tools.

* the sources of the 3D PDF documentation describe the current GUI and machine classes;
* the tool CLIs answer ``--help`` and print into a pipe;
* the magnet data sheet names its linear-model H_cB as such.
"""

import json
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "docs" / "3d" / "pdf"


# ------------------------------------------------------------------------------------------------- 3D PDF
def _pdf_sources() -> dict[str, str]:
    files = [PDF_DIR / "title.html", *sorted((PDF_DIR / "chapters").glob("*.html"))]
    return {f.name: f.read_text(encoding="utf-8") for f in files}


def test_3d_pdf_sources_have_no_stale_state_or_gui():
    """No fixed old commit, no 3D FEM box / Solve 3D button (the GUI solves radial-flux machines with FEMM
    only), no blanket "no skew" and no "flux maps not available" without the radial-flux qualifier."""
    gui_src = (ROOT / "torqueforge3d" / "gui.py").read_text(encoding="utf-8")
    assert "FEM_PARAMS" not in gui_src and "Solve 3D" not in gui_src  # the GUI the old chapter described is gone
    for name, text in _pdf_sources().items():
        flat = " ".join(text.split())
        for stale in ("00e5f02", "not yet committed", "FEM_PARAMS", "<b>Solve 3D</b>",
                      "<b>No skew</b>", "tool for the radial-flux machines of TorqueForge."):
            assert stale not in flat, f"{name}: {stale}"
    gui = " ".join(_pdf_sources()["40_gui.html"].split())
    assert "3D FEM box" not in gui and "no 3D simulation" in gui
    lim = " ".join(_pdf_sources()["70_limitations.html"].split())
    assert "Radial-flux 3D results as numbers" in lim and "flux maps, the current angle sweep" in lim
    assert "tooth skew and magnet skew" in lim and "rotor step skew" in lim


def test_3d_pdf_has_a_transverse_flux_chapter_and_builds_without_missing_parts():
    """A TFM chapter from docs/3d/TFM.md; every chapter reference and image of the sources resolves."""
    sys.path.insert(0, str(PDF_DIR))
    try:
        import build_pdf
    finally:
        sys.path.remove(str(PDF_DIR))
    names = [f.name for f in build_pdf.chapter_files()]
    assert "65_transverse_flux.html" in names
    _doc, toc, missing = build_pdf.assemble(None)
    assert missing == []
    assert any(level == 1 and title == "Transverse-flux machines" for level, _num, title in toc)
    tfm = _pdf_sources()["65_transverse_flux.html"]
    from torqueforge3d.tfm.params import CORES

    assert len(CORES) == 6
    for key, label in CORES:  # the six cores of the code are those of the chapter
        short = label.split("(")[-1].rstrip(")")
        assert short in tfm, short


# ------------------------------------------------------------------------------------------------- CLIs
def test_tool_clis_answer_help_without_doing_their_job(capsys):
    """``make_scripting_reference.py --help`` writes no file, ``check_setup.py --help`` starts no FEMM."""
    gen = runpy.run_path(str(ROOT / "tools" / "make_scripting_reference.py"), run_name="sweep_test")
    out = Path(gen["OUT"])
    before = out.stat().st_mtime_ns if out.exists() else None
    with pytest.raises(SystemExit) as e:
        gen["main"](["--help"])
    assert e.value.code == 0
    assert (out.stat().st_mtime_ns if out.exists() else None) == before
    chk = runpy.run_path(str(ROOT / "scripts" / "check_setup.py"), run_name="sweep_test")
    with pytest.raises(SystemExit) as e:
        chk["main"](["--help"])
    assert e.value.code == 0
    assert "[OK" not in capsys.readouterr().out  # no check ran


# ------------------------------------------------------------------------------------------------- data sheet
def test_magnet_sheet_labels_the_linear_model_coercivity():
    """The N42 sheet shows the catalogue minimum H_cB = 860 kA/m and, in the temperature table,
    min(B_r/(μ0μr), H_cJ) ≈ 955 kA/m at 20 °C – the table column is labelled as the linear-model value."""
    pytest.importorskip("matplotlib")
    from tools.matdb.datasheet import MU0, magnet_temperature_table
    from torqueforge.materials import MAGNET_DIR

    rec = json.loads((Path(MAGNET_DIR) / "n42.json").read_text(encoding="utf-8"))
    header, rows, note = magnet_temperature_table(rec, (20, 80))
    assert "H_cB,lin" in header and "≈" not in header
    assert "catalogue" in note and "linear model" in note
    hcb_lin = min(rec["br_t"] / (MU0 * rec["mu_r"]), rec["hcj_ka_m"] * 1e3) / 1e3
    assert rows[0].split()[0] == "20" and float(rows[0].split()[-1]) == pytest.approx(hcb_lin, abs=0.5)
    assert abs(hcb_lin - rec["hcb_ka_m"]) > 50  # the two values differ: hence the label
