"""The demagnetisation analyses: the check at single current points (the load cases only, no
re-solve) and the critical current (re-solved along the cases, over the temperature) – each its own part with its own
fingerprint; the critical current takes the check's solutions;
the results in a Demagnetisation tab of their own. Without FEMM: the "solutions" come from an analytic field."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge import core
from torqueforge.api import Model
from torqueforge.femm.demag import DemagCase, DemagData, evaluate_demag
from torqueforge.femm.runner import StudyResult, _run_demag_parts
from torqueforge.femm.settings import ANALYSIS_GROUPS, ANALYSIS_PARAMS, analysis_plan, default_values

H0 = np.array([-100e3, -200e3, -250e3, -300e3, -350e3, -400e3])
SCALE = np.array([1.0, 1.2, 0.9, 1.0, 1.1, 1.3])
COER = {"hcj20": 1000e3, "alpha_hcj": -0.5, "alpha_br": -0.1, "knee": 1.0, "label": "test grade"}
DATA = DemagData(hcj20=1000e3, alpha_hcj=-0.5, alpha_br=-0.1, knee=1.0, temp=100.0, label="test grade")


def _h(i_d, i_q):
    """A saturating rotor: H_∥ per element falls with the d-axis current (tanh: steep first, then flat); the q-axis
    current weakens it a little."""
    i = max(-float(i_d), 0.0) + 0.2 * abs(float(i_q))
    return H0 - SCALE * 120e3 * math.tanh(i / 80.0) - SCALE * 40e3 * (i / 100.0)


class FakeStudy:
    """The parts of a FemmStudy the demagnetisation analyses use; every case is "solved" analytically. ``solved``:
    the case names in the order they were solved (one entry per case = ``positions`` solutions)."""

    def __init__(self, positions=2):
        self.model = SimpleNamespace(slots=12, rotor_angle_deg=0.0, skew_offsets=(), pole_pairs=2)
        self.amplitude, self.current_unit, self.hybrid, self.field_value = 100.0, "A", False, None
        self.solved: list[str] = []
        self.n = len(H0)

    def say(self, *_):
        pass

    def should_stop(self):
        return False

    def magnet_field_data(self):
        return {"elements": np.arange(self.n), "areas": np.ones(self.n), "piece": np.zeros(self.n, dtype=int),
                "mu_r": 1.05, "hc": 900e3}

    def demag_jobs(self, name, i_d, i_q, rot, full_first=False, keeper=None, field=None):
        self.solved.append(name)
        case = DemagCase(name, float(i_d), float(i_q), np.tile(_h(i_d, i_q), (len(rot), 1)).astype(np.float32))
        return case, (SimpleNamespace(element_centroids=np.zeros((self.n, 2)), model=self.model) if full_first
                      else None)

    def execute(self, parts, *_):
        return list(parts)


def _plan(check=True, crit=False, own=False, positions=2):
    v = default_values(ANALYSIS_PARAMS) | {"type_id": "ipmsm_v", "run_rotation": False, "run_static": False,
                                           "run_demag": check or crit, "run_demag_crit": crit, "demag_sc": False,
                                           "demag_positions": positions, "demag_tol": 20.0, "demag_k_oc": 4.0,
                                           "demag_own": own, "demag_own_current": 150.0, "demag_own_gamma": 60.0}
    # (the critical current is an option of the check's card; without check: a check of an earlier run is current –
    # the pending plan holds the critical current alone)
    plan = analysis_plan(v) | {"demag": check}
    plan["demag_settings"] = plan["demag_settings"] | {"coercivity": COER, "temp": 100.0}
    return plan


def _run(plan, study=None):
    study = study or FakeStudy()
    res = StudyResult(model=study.model, fem_file="")
    _run_demag_parts(study, plan, res)
    return res, study


# ---------------------------------------------------------------------------------------------- the analyses
def test_the_check_solves_the_cases_only():
    """The check: no load, overcurrent, the q-axis solution (and the own current point) – no re-solve, no temperature
    curve; the critical current is not determined (NaN) and no Î_max warning comes from it."""
    res, study = _run(_plan(own=True))
    assert sorted(study.solved) == ["noload", "overcurrent", "own", "q_axis"]
    assert res.demag is not None and res.demag_crit is None and not res.demag.ladders
    assert res.demag.checks == ("overcurrent", "own")
    ev = evaluate_demag(res.demag, DATA, 0.2, critical=False)
    assert not ev.critical and ev.imax_above_critical is None and not ev.crit_notes
    for c in ev.cases:
        assert math.isnan(c.crit_current) and not c.crit_confirmed and len(c.temps) == 0 and c.curve_ratio is None
        assert 0 <= c.demag_share <= 1
    oc = next(c for c in ev.cases if c.name == "overcurrent")
    assert oc.label == "Overcurrent (−i_d)" and oc.i_d == -400.0
    own = next(c for c in ev.cases if c.name == "own")
    assert own.label == "Custom operating point"
    assert own.i_d == pytest.approx(-150 * math.sin(math.radians(60))) and own.i_q == pytest.approx(75.0)


def test_the_critical_current_alone_solves_the_cases_and_re_solves_along_them():
    res, study = _run(_plan(check=False, crit=True))
    assert res.demag is None and res.demag_crit is not None
    assert study.solved[:3] == ["noload", "overcurrent", "q_axis"]
    assert study.solved.count("noload") == 1 and len(study.solved) > 3  # the re-solved solutions follow
    assert res.demag_crit.ladders["overcurrent"]
    c = evaluate_demag(res.demag_crit, DATA, 0.2).cases[0]
    assert c.crit_confirmed and 0 < c.crit_current < math.inf


def test_the_critical_current_takes_the_solutions_of_the_check():
    """Both ticked: the cases are solved once – the check and the critical current share them; the critical current
    is the same as alone. With a stored check (plan["demag_cases"]) only the re-solved solutions are solved."""
    both, s_both = _run(_plan(crit=True))
    alone, s_alone = _run(_plan(check=False, crit=True))
    assert s_both.solved == s_alone.solved  # the cases once, then the same re-solve
    assert both.demag.cases is both.demag_crit.cases and not both.demag.ladders
    crit = lambda r: evaluate_demag(r, DATA, 0.2).cases[0].crit_current
    assert crit(both.demag_crit) == pytest.approx(crit(alone.demag_crit), rel=1e-12)
    stored, _ = _run(_plan())  # an earlier run of the check
    plan = _plan(check=False, crit=True) | {"demag_cases": stored.demag}
    res, study = _run(plan)
    assert "noload" not in study.solved and set(study.solved) == {"overcurrent"}  # only the re-solved solutions
    assert res.demag_crit.cases is stored.demag.cases and not stored.demag.ladders  # (the check stays the check)
    assert crit(res.demag_crit) == pytest.approx(crit(alone.demag_crit), rel=1e-12)
    # the other way: a pending check takes the cases of a stored critical current – no solution at all
    res, study = _run(_plan() | {"demag_cases": alone.demag_crit})
    assert study.solved == [] and res.demag.cases is alone.demag_crit.cases and not res.demag.ladders


def test_card_design_and_visibility():
    """The critical current is a tick of the Demagnetisation card, after its cases (the tolerance and the rotor
    positions first); the cases, the tolerance and the positions show for either tick, the maps belong to the check."""
    groups = {key: (run, children) for key, run, children in ANALYSIS_GROUPS}
    assert "demag_crit" not in groups
    rows = groups["demag"][1]
    assert rows[:2] == ("demag_tol", "demag_positions")
    assert rows.index("demag_own_gamma") < rows.index("run_demag_crit") < rows.index("demag_map")
    p = {q.key: q for q in ANALYSIS_PARAMS}
    # the card unticked: every row of it hides, whatever of it is ticked (the ticks are kept for the next time)
    off = {"type_id": "ipmsm_v", "run_demag": False, "run_demag_crit": True, "demag_oc": True, "demag_sc": True,
           "demag_own": True, "demag_map": True, "demag_scmap": True}
    for key in rows:
        assert not p[key].visible(off), key
    for key in ("demag_tol", "demag_oc", "demag_k_oc", "demag_sc", "demag_sc_method", "demag_own", "demag_positions",
                "run_demag_crit", "demag_map", "demag_scmap"):
        assert p[key].visible(off | {"run_demag": True}), key
    assert not p["run_demag_crit"].visible({"type_id": "synrm", "run_demag": True})  # no magnets
    assert not p["run_demag_crit"].visible({"type_id": "ipmsm_v"})  # (the card unticked: its rows hidden)
    assert p["run_demag_crit"].visible({"type_id": "ipmsm_v", "run_demag": True})
    # 3D machine classes: the check only (the critical current is not re-solved with a 3D field model)
    from torqueforge3d.analyses3d import plan3d

    assert not plan3d(default_values(ANALYSIS_PARAMS) | {"run_demag": True, "run_demag_crit": True})["demag_crit"]


# ---------------------------------------------------------------------------------------------- fingerprints
def _model() -> Model:
    return Model("ipmsm_v").set_analyses(run_demag=True, run_demag_crit=True, demag_sc=False)


def _stored(m: Model, **parts) -> Model:
    sigs = core.part_signatures(m._inp, tuple(parts))
    m._study = StudyResult(model=None, fem_file="", **{core.RESULT_FIELD[p]: v for p, v in parts.items()})
    m._done = core.stamp_currents(sigs, core.current_signatures(core.excitation_values(m._inp)))
    m._sig = core.signature_of(m._inp)
    return m


@pytest.mark.parametrize("key, value, stale", [
    ("demag_tol", 5.0, ["critical_current"]),  # the shares of the check: live
    ("magnet_hcj", 1500.0, ["critical_current"]),  # the coercivity: live for the check
    ("magnet_knee", 0.8, ["critical_current"]),
    ("demag_positions", 3, ["demagnetization", "critical_current"]),
    ("demag_k_oc", 3.0, ["demagnetization", "critical_current"]),
    ("demag_oc", False, ["demagnetization", "critical_current"]),
    ("demag_own", True, ["demagnetization", "critical_current"]),
])
def test_check_and_critical_current_are_stale_on_their_own(key, value, stale):
    m = _model()
    if key.startswith("magnet_"):  # (the coercivity of a catalogue grade is fixed: the custom magnet)
        m.set("magnet_grade", "custom")
    m = _stored(m, demag="D", demag_crit="C")
    assert m.stale == []
    m.set(key, value)
    assert m.stale == stale, key
    study = m._valid()[0]
    assert (study is not None and study.demag == "D") == ("demagnetization" not in stale)


def test_hesm_tolerance_makes_the_check_stale_too():
    """HESM: the tolerance chooses the field current end of the check – a new one makes the check stale as well."""
    m = _stored(Model("hesm_v").set_analyses(run_demag=True, run_demag_crit=True), demag="D", demag_crit="C")
    assert m.stale == []
    m.set("demag_tol", 5.0)
    assert m.stale == ["demagnetization", "critical_current"]


def test_prepare_demag_hands_a_current_check_to_the_critical_current():
    m = _stored(_model(), demag="D")
    plan = core.plan_of(m._inp)
    study, done = m._valid()
    core.prepare_demag(plan, m._inp, study, done)
    assert plan["demag_cases"] == "D"
    m.set("demag_positions", 3)  # the stored check is stale: nothing to take
    plan = core.plan_of(m._inp)
    core.prepare_demag(plan, m._inp, *m._valid())
    assert "demag_cases" not in plan


# ---------------------------------------------------------------------------------------------- results
def _results():
    both, _ = _run(_plan(crit=True, own=True))
    return both


def test_evaluation_with_and_without_the_critical_current():
    both = _results()
    check = core.demag_of(both.demag, _materials(), {"demag_tol": 20.0})
    crit = core.demag_of(both.demag, _materials(), {"demag_tol": 20.0}, crit=both.demag_crit)
    assert not check.critical and crit.critical
    assert [c.demag_share for c in check.cases] == [c.demag_share for c in crit.cases]
    assert all(math.isnan(c.crit_current) for c in check.cases)
    assert all(c.crit_current > 0 for c in crit.cases)


def _materials():
    return core.material_values(Model("ipmsm_v")._inp)


def test_api_results_of_both_parts():
    from torqueforge.api import ANALYSES, PART_NAMES

    assert ANALYSES["critical_current"] == "run_demag_crit" and ANALYSES["demagnetization"] == "run_demag"
    assert PART_NAMES["demag_crit"] == "critical_current" and core.PART_NAMES["demag_crit"]


@pytest.fixture
def panel(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    QApplication.instance() or QApplication([])
    from torqueforge.gui.results_panel import ResultsPanel

    rp = ResultsPanel()
    rp.resize(1200, 800)
    rp.show()
    yield rp
    rp.close()


def _gui_study(crit=True):
    from torqueforge.femm import build_model

    m = Model("ipmsm_v")
    inp = m._inp
    model = build_model(m.type_id, core.params(inp), m.winding, core.excitation_values(inp), core.femm_values(inp))
    res = _results()
    return StudyResult(model=model, fem_file="", demag=res.demag, demag_crit=res.demag_crit if crit else None), m


def test_demagnetisation_graphs_in_their_tab_cases_in_table_fields_in_field(panel, monkeypatch):
    """The Demagnetisation tab holds its graphs (the check and the critical current over the magnet temperature)
    directly; the cases are sections of Table, the field views of the cases are views of Field."""
    from torqueforge.gui.results_panel import GRAPH_TABS, graph_tab_of, is_demag_view

    drawn = []
    monkeypatch.setattr(panel, "_draw_field_view", lambda: drawn.append(panel.view_combo.currentText()))
    assert not panel.tabs.isTabVisible(panel._demag_index)  # no results: no tab
    for crit in (False, True):
        study, _m = _gui_study(crit)
        ev = core.demag_of(study.demag, _materials(), {"demag_tol": 20.0}, crit=study.demag_crit)
        panel.show_study(study, "ipmsm_v", {"demag": ev})
        assert panel.tabs.tabText(panel._demag_index) == "Demagnetisation"
        # the cases: sections of Table (the check, and the critical current)
        sections = [panel.section_combo.itemText(k) for k in range(panel.section_combo.count())]
        assert any("Demagnetisation Check" in t for t in sections)
        assert any("Critical Current" in t for t in sections) == crit
        assert any(r[0].startswith("Demagnetisation Check") and "Overcurrent" in r[1] and "Result" in r[1]
                   for r in panel._table_rows)
        # the graphs: in the Demagnetisation tab only (not in Single OP), shown when it is in front
        # (the share along the cases and over the temperature come with the critical current; the check alone, here
        # without a short-circuit transient, has no graph: no tab)
        names = [n for n, _ in panel._graphs_all]
        demag = [n for n in names if n.startswith(("Demagnetisation", "Critical Current"))]
        assert any("magnet temperature" in n.lower() for n in demag) == crit
        assert any("share vs. current" in n.lower() for n in demag) == crit
        assert panel.tabs.isTabVisible(panel._demag_index) == bool(demag)
        assert not panel.tabs.isTabVisible(panel._graph_tabs["single"])  # (nothing else ran)
        assert "single" in GRAPH_TABS
        if demag:
            assert {graph_tab_of(n) for n in demag} == {"demag"}
            panel.tabs.setCurrentIndex(panel._demag_index)
            assert panel._graph_page.parent() is panel._graph_holders["demag"]
            assert panel.graph_list.count() == len(demag)
            fig, name = panel._shown_figure()
            assert fig is panel.graph_fig and name
        # the field views of the cases: in Field
        assert panel.tabs.isTabVisible(panel._field_index)
        panel.tabs.setCurrentIndex(panel._field_index)
        field_views = [panel.view_combo.itemText(k) for k in range(panel.view_combo.count())]
        assert field_views and all(is_demag_view(v) for v in field_views)
        fig, name = panel._shown_figure()
        assert fig is panel.field_fig
    panel.clear()
    assert not panel.tabs.isTabVisible(panel._demag_index)
