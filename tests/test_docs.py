"""Documentation against the program: disclaimer, solution counts, current limits, load-profile reference."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "docs" / "REFERENCE.md").read_text(encoding="utf-8")
# the handbook: its HTML chapters (TeX math in <span class="m">), as built into the Help window
MANUAL = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs" / "handbook" / "chapters").glob("*.html")))
BS = "\\"


def test_disclaimer_says_what_is_modelled_and_its_limits():
    """The start disclaimer no longer claims that magnet eddy-current losses and demagnetisation are not
    evaluated – it names the models and their limits."""
    text = " ".join((ROOT / "torqueforge" / "gui" / "resources" / "DISCLAIMER.txt").read_text(encoding="utf-8").split())
    assert "does not evaluate eddy-current losses in the magnets" not in text
    assert "irreversible demagnetisation of magnets" not in text
    for phrase in ("eddy-current losses in magnets", "linear demagnetisation line",
                   "only the onset of irreversible demagnetisation", "resistance limited",
                   "mechanical losses (friction, windage) are off unless selected", "temperatures are inputs",
                   "built-in field solver", "AC winding losses", "optional thermal model", "PolyForm Strict"):
        assert phrase in text, phrase


def test_efficiency_map_solution_counts_in_readme_and_manual_match_the_plan():
    """Points, positions, solutions and γ_min of the loss-map presets as the plan computes them."""
    from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan

    plan = {(res, half): analysis_plan({"run_static": False, "run_rotation": False, "run_effmap": True,
                                        "em_resolution": res, "half_wave": half})
            for res in ("fast", "standard", "accurate") for half in (False, True)}
    fast, acc = plan[("fast", False)], plan[("accurate", False)]
    std = plan[("standard", False)]
    m = re.search(r"\*Fast\*: (\d+) points × (\d+) positions; \*Medium\* \(the default\): (\d+) points .*?; "
                  r"\*Accurate\*: (\d+) points × ≥ (\d+) positions", README)
    assert tuple(map(int, m.groups())) == (fast["em_points"], fast["em_positions"], std["em_points"],
                                           acc["em_points"], acc["em_positions"])
    m = re.search(r"at 24 / 36 positions: Fast (\d+), Accurate (\d+) solutions", README)
    assert (int(m[1]), int(m[2])) == (plan[("fast", True)]["counts"]["effmap"],
                                      plan[("accurate", True)]["counts"]["effmap"])
    eff = (ROOT / "docs" / "handbook" / "chapters" / "140_eff.html").read_text(encoding="utf-8")
    for res, label in (("ultra", "Ultra fast"), ("fast", "Fast (estimate)"), ("standard", "Medium"),
                       ("accurate", "Accurate")):
        p = analysis_plan({"run_static": False, "run_rotation": False, "run_effmap": True, "em_resolution": res,
                           "half_wave": True})
        row = re.search(rf"<tr><td>{re.escape(label)}.*?</tr>", eff)
        assert row, label
        cells = re.findall(r'<td class="num">(\d+) / \d+</td>', row[0])
        assert int(cells[0]) == p["em_points"], label  # points (PM)
        if res in ("ultra", "fast"):  # positions independent of the machine: the solutions of the example too
            assert int(cells[1]) == p["counts"]["effmap"], label
    gamma_min = next(p.default for p in ANALYSIS_PARAMS if p.key == "em_gamma_min")
    assert f'(Standard <span class="m">{BS}gamma_{{min}} = {gamma_min:.0f}^{BS}circ' in MANUAL


def test_maps_are_documented_with_the_drive_limit_not_the_operating_current():
    """The map range is k·Î_max (Drive Limits), not k·Î of the single operating point."""
    assert not re.search(r"k·Î(?!_max)", README)
    assert not re.search(r"Î = 0 … Î(?!_max)", README)
    assert "Î_max" in README and "Drive Limits" in README
    assert not re.search(r"k" + re.escape(BS) + r"hat I(?!_\{max\})", MANUAL)
    assert not re.search(r"0" + re.escape(BS) + r"ldots" + re.escape(BS) + r"hat I(?!_\{max\})", MANUAL)


def test_scripting_docs_cover_the_load_profile():
    """The input reference has a load-profile section with every input, the guide its section and methods."""
    from torqueforge.loadprofile import LOAD_PROFILE_PARAMS
    from torqueforge.naming import public_name

    ref = (ROOT / "docs" / "scripting" / "reference.md").read_text(encoding="utf-8")
    section = ref.split("## Load profile", 1)[1].split("\n## ", 1)[0]
    for p in LOAD_PROFILE_PARAMS:
        assert f"| `{public_name(p.key)}` |" in section, p.key
    guide = (ROOT / "docs" / "scripting" / "README.md").read_text(encoding="utf-8")
    assert "| `load_profile` | Operating Point › Load Profile | `set_load_profile(...)` |" in guide
    for name in ("import_drive_cycle(path)", "import_load_profile(path)", "load_profile()", "export_load_profile(path)"):
        assert name in guide, name
