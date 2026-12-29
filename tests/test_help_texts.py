"""Help texts and graphs that live in code: the maps name the drive limits Î_max / I_f,max, the loss-map presets
their real counts, the drive cycles their real origin, and a rotation shows the air-gap flux density."""

import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from torqueforge.femm.settings import ANALYSIS_PARAMS, EFFMAP_PER_SLOT_PITCH, EFFMAP_RESOLUTION, analysis_plan

PARAMS = {p.key: p for p in ANALYSIS_PARAMS}


def _text(key: str) -> str:
    """Label, choices and help of an Analyses input as plain text (``Î<sub>max</sub>`` -> ``Î_max``)."""
    p = PARAMS[key]
    parts = [p.label, p.help or ""] + [label for _, label in (p.choices or ())]
    text = " ".join(parts)
    text = re.sub(r"<sub>(.*?)</sub>", r"_\1", text)
    return re.sub(r"<[^>]+>", "", text)


DRIVE_LIMIT_KEYS = ("run_torque_speed", "torque_speed_method", "ts_gamma_steps", "map_grid", "map_resolution",
                    "map_nd", "map_ni", "map_nf", "map_range", "em_resolution", "em_ni", "em_nf", "demag_oc",
                    "demag_sc_method", "demag_prefault", "demag_sc_speed_mode", "demag_map", "demag_map_k")


@pytest.mark.parametrize("key", DRIVE_LIMIT_KEYS)
def test_map_inputs_name_the_drive_limits_not_the_operating_point(key):
    """The maps, the torque–speed estimate and the demagnetisation check run up to Î_max / I_f,max (Operating
    Point › Drive Limits) – the help must not name the current Î or I_f of the single operating point."""
    text = _text(key).replace("Î = 0 … ", "")  # (the variable of the polar grid, followed by its range)
    assert not re.search(r"Î(?!_max)", text), text
    assert not re.search(r"I_f(?!,max|,min)", text), text  # (I_f,min: the lower drive limit)


def test_drive_limit_references_point_to_the_drive_limits_group():
    """n_max, Î_max and I_f,max are set in Operating Point › Drive Limits."""
    for key in ("run_torque_speed", "mech_overspeed", "map_range", "map_nf", "demag_sc_speed_mode"):
        assert "Drive Limits" in _text(key), key


def test_loss_map_help_quotes_the_counts_of_the_plan():
    """Points × positions with the slot-harmonic rule and the solutions of the default 54-slot / 6-pole
    machine (half-wave symmetric), motor only and with the generator half."""
    from torqueforge.geometry.catalog import STATOR_PM

    q, p = STATOR_PM["N_slot"], STATOR_PM["Zp"]
    assert (q, p) == (54, 3)

    def plan(res, operation="motor", half=True, **extra):
        return analysis_plan({"run_static": False, "run_rotation": False, "run_effmap": True, "em_resolution": res,
                              "em_operation": operation, "slots": q, "pole_pairs": p, "half_wave": half} | extra)

    text = _text("em_resolution")
    for res, label in (("standard", "Medium"), ("accurate", "Accurate")):
        base = plan(res, slots=None, pole_pairs=None)  # without the slot rule: the preset's own positions
        n_pos, per_pitch = EFFMAP_RESOLUTION[res][3], EFFMAP_PER_SLOT_PITCH[res]
        assert base["em_positions"] == n_pos
        assert f"{label} – {base['em_points']} points × ≥ {n_pos} positions (≥ {per_pitch} per slot pitch)" in text
        m = re.search(rf"{label}: (?:the same )?(\d+) points .*? at least (\d+) positions(?: per period)? and at "
                      rf"least (\d+) per slot pitch", text)
        assert m and tuple(map(int, m.groups())) == (base["em_points"], n_pos, per_pitch), label
    fast = plan("fast")
    assert fast["em_positions"] == EFFMAP_RESOLUTION["fast"][3]  # Fast (estimate): its positions whatever the slots
    assert f"Fast (estimate) – {fast['em_points']} points × {fast['em_positions']} positions" in text
    assert "Rotor losses underestimated" in text  # (said in the help, not in the drop-down label)
    std, acc = plan("standard"), plan("accurate")
    m = re.search(r"(\d+) × (\d+) = (\d+) \(fast, (\d+) positions\) / (\d+) × (\d+) = (\d+) \(medium, (\d+) "
                  r"positions\) / (\d+) × (\d+) = (\d+) \(accurate, (\d+) positions\) solutions", text)
    assert m, text
    assert tuple(map(int, m.groups())) == tuple(
        x for r in (fast, std, acc)
        for x in (r["em_points"], r["em_positions"] // 2, r["counts"]["effmap"], r["em_positions"]))
    gens = [plan(r, "both") for r in ("fast", "standard", "accurate")]
    m = re.search(r"about twice the points \((\d+) / (\d+) / (\d+); (\d+) / (\d+) / (\d+) solutions", text)
    assert m and tuple(map(int, m.groups())) == (*(g["em_points"] for g in gens), *(g["counts"]["effmap"] for g in gens))
    assert 1.8 < gens[0]["em_points"] / fast["em_points"] < 2.0  # "about twice"


def test_magnet_conductivity_help_names_the_analyses_that_use_it():
    """There is no card 'Analyses › Losses' – the magnet losses come from the full-period rotation and the
    efficiency map."""
    from torqueforge.femm.settings import MATERIAL_PARAMS

    help_text = next(p.help for p in MATERIAL_PARAMS if p.key == "magnet_sigma")
    assert "Analyses › Losses" not in help_text
    assert "(full-period rotation and efficiency map;" in help_text


def test_drive_cycle_help_gives_the_origin_of_every_shipped_cycle():
    """The cycles in loadprofile/cycles/ with their real origin – not all of them are US EPA schedules."""
    import torqueforge.loadprofile as lp

    files = {os.path.splitext(f)[0] for f in os.listdir(lp.CYCLE_DIR) if f.endswith(".csv")}
    assert files == set(lp.CYCLES)
    help_text = re.sub(r"<[^>]+>", "", next(p.help for p in lp.LOAD_PROFILE_PARAMS if p.key == "lp_cycle"))
    doc = " ".join(lp.__doc__.split())
    for text in (help_text, doc):
        for origin in ("ECE-15 + EUDC", "UN GTR No. 15", "Common Artemis Driving Cycles", "CADC", "US EPA"):
            assert origin in text, origin
        epa = text[text.rindex("US EPA"):]
        for name in ("UDDS", "FTP-75", "HWFET", "US06", "SC03", "LA92", "NYCC"):
            assert name in epa, name
        assert "WLTC" in text and "Class 1, 2, 3a" in text
        assert re.search(r"Urban, Rural Road, Motorway 130", text)


def test_no_current_note_names_the_magnets_only_for_pm_rotors():
    """Î = 0 gives the cogging torque of the magnets only with magnets; SynRM and EESM at I_f = 0 have no
    excitation at all."""
    from torqueforge.femm.report import _has_magnets, no_current_note

    assert "of the magnets" in no_current_note(True)
    assert "of the magnets" not in no_current_note(False) and "(no excitation: torque ≈ 0)" in no_current_note(False)
    assert _has_magnets(None, "spmsm") and _has_magnets(None, "pmasynrm")
    assert not _has_magnets(None, "synrm") and not _has_magnets(None, "eesm")
    sketch = lambda *groups: SimpleNamespace(sketch=SimpleNamespace(labels=[SimpleNamespace(group=g) for g in groups]))
    from torqueforge.femm.model import MAGNET_GROUP

    assert _has_magnets(sketch(1, MAGNET_GROUP), None) and not _has_magnets(sketch(1, 2), None)


def test_rotation_first_position_is_a_full_solution():
    """The first position of a rotation is solved with extract="full" – its result carries gap_br/gap_bt."""
    from torqueforge.femm.runner import FemmStudy

    study = FemmStudy.__new__(FemmStudy)
    study.model = SimpleNamespace(pole_pairs=3, rotor_angle_deg=0.0, half_wave=False)
    study.phi0, study.op_scale, study.op_field = 0.0, 1.0, 1.0
    jobs, _ = study.rotation_jobs(60.0, 4)
    assert jobs[0].extract == "full" and all(j.extract != "full" for j in jobs[1:])


@pytest.fixture
def panel(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QSettings

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "qsettings"))
    qt.QApplication.instance() or qt.QApplication([])
    from torqueforge.gui import results_panel as rpm

    rp = rpm.ResultsPanel()
    rp.losses = rp.torque_speed = rp.mech = rp.machine = rp.profile_result = rp.profile = None
    rp.effmaps = {}
    monkeypatch.setattr(rp, "_draw_graph", lambda row: None)  # (the fake results are not drawn)
    return rp


def _study(static):
    gap = SimpleNamespace(gap_angle_deg=np.linspace(0, 120, 7), gap_br=np.sin(np.linspace(0, 6, 7)),
                          gap_bt=0.1 * np.cos(np.linspace(0, 6, 7)))
    rotation = SimpleNamespace(base=gap, field_flux_linkage=None)
    return SimpleNamespace(static=static, rotation=rotation, open_circuit=None, fluxmap=None, angle_sweep=None,
                           demag=None, mechanics=None)


def test_rotation_shows_the_air_gap_flux_density(panel):
    """Without a single-position result the rotation draws the air-gap flux density of its first position."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    rp = panel
    rp.study = _study(static=None)
    rp._fill_graphs()
    names = {name: draw for name, draw in rp._graphs_all}
    gap = [n for n in names if "Air-Gap Flux Density" in n]
    assert gap == ["Rotation: Air-Gap Flux Density (First Position)"], list(names)
    fig = Figure()
    names[gap[0]](fig)
    ax = fig.axes[0]
    assert np.allclose(ax.lines[0].get_ydata(), rp.study.rotation.base.gap_br)

    rp.study = _study(static=rp.study.rotation.base)  # a single position: its own graph, no second one
    rp._fill_graphs()
    gap = [n for n, _ in rp._graphs_all if "Air-Gap Flux Density" in n]
    assert gap == ["Single Position: Air-Gap Flux Density"], gap
