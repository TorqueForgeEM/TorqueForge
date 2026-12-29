"""Simulation model (Analyses › Simulation model): plan, own maps per rotor position, tables (mirror, differential
inductances, ∂ψ/∂θ), build script, MATLAB."""

import dataclasses
import itertools
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import loadmat

from torqueforge import core, inverse_flux, simmodel
from torqueforge.api import Model
from torqueforge.femm.fluxmap import FieldFluxMaps, FluxMapResult, theta_derivative
from torqueforge.femm.settings import ANALYSIS_PARAMS, analysis_plan, default_values, sim_models
from torqueforge.gui import window_common

from .test_fluxmap import _linear_machine

FUND = (("fundamental", "dl"),)
ALL = (("fundamental", "dl"), ("fundamental", "if"), ("harmonics", "dl"), ("harmonics", "if"))


def _with_positions(fm, n_pos=12, span=360.0, ripple=0.02, order=6):
    """``fm`` with values at every rotor position from θ_el = 0: the maps plus a ripple of ``order`` that averages to
    zero (the mean over the positions = the map, as the averaged runs give it); even in θ, so the machine is
    symmetric about the d-axis."""
    th = np.arange(n_pos) * span / n_pos
    c = np.cos(np.radians(order * th))
    return dataclasses.replace(fm, rotor_span_el=span, theta_el=th,
                               psi_d_pos=fm.psi_d[..., None] * (1 + ripple * c),
                               psi_q_pos=fm.psi_q[..., None] * (1 + ripple * c),
                               torque_pos=fm.torque[..., None] * (1 + 5 * ripple * c))


def _plan(**kw):
    v = default_values(ANALYSIS_PARAMS) | {"type_id": "spmsm", "half_wave": True, "sixth_period": True,
                                           "run_simmodel": True} | kw
    return analysis_plan(v)


# ---------------------------------------------------------------------------------------------- plan
def test_plan_period_follows_the_models_and_the_symmetry():
    p = _plan()
    assert p["simmodel"] and p["sim_span_el"] == 60.0 and p["sim_positions"] == 6  # averaged fundamental (default)
    assert p["counts"]["simmodel"] == len(p["sim_id_fractions"]) * 8 * 6
    assert _plan(sim_rotor="fixed")["sim_span_el"] == 0.0
    assert _plan(sim_rotor="fixed", sim_harm_dl=True)["sim_span_el"] == 60.0  # spatial harmonics: always a period
    no_sixth = _plan(sixth_period=False, sim_harm_dl=True)
    assert no_sixth["sim_span_el"] == 360.0 and no_sixth["sim_positions"] == 18  # 36 positions, half-wave: half
    assert _plan()["sim_models"] == (("fundamental", "dl"),)
    assert sim_models({"sim_fund_dl": False, "sim_harm_if": True}) == (("harmonics", "if"),)


def test_signature_ignores_models_and_mirror_but_not_the_period():
    sig = lambda **kw: core.part_signature("simmodel", _plan(**kw), {}, {})
    assert sig() == sig(sim_mirror=False) == sig(sim_fund_if=True)
    assert sig() != sig(sim_rotor="fixed") and sig() != sig(sim_nd=9)


# ---------------------------------------------------------------------------------------------- tables
def test_fundamental_tables_mirror_and_inductances():
    psi, ld, lq = 0.1, 2e-3, 5e-3
    t = simmodel.sim_tables(_linear_machine(psi, ld, lq, n=5), FUND, mirror=True)
    np.testing.assert_allclose(t["iq"], np.linspace(-50, 50, 9))
    dd, qq = np.meshgrid(t["id"], t["iq"], indexing="ij")
    np.testing.assert_allclose(t["psid"], psi + ld * dd, atol=1e-12)  # even in i_q
    np.testing.assert_allclose(t["psiq"], lq * qq, atol=1e-12)  # odd in i_q
    np.testing.assert_allclose(t["Ldd"], ld, atol=1e-12)
    np.testing.assert_allclose(t["Lqq"], lq, atol=1e-12)
    np.testing.assert_allclose(t["Ldq"], 0.0, atol=1e-12)
    np.testing.assert_allclose(t["Te"], 1.5 * 4 * (t["psid"] * qq - t["psiq"] * dd), atol=1e-12)
    assert "theta_el" not in t
    t2 = simmodel.sim_tables(_linear_machine(psi, ld, lq, n=5), FUND, mirror=False)
    assert t2["iq"][0] == 0.0 and t2["psid"].shape == (5, 5)


def test_harmonic_tables_mirror_over_theta_and_wrap():
    fm = _with_positions(_linear_machine(n=5), n_pos=6, span=60.0)
    t = simmodel.sim_tables(fm, ALL, mirror=True)
    assert t["theta_period_el"] == 60.0 and t["theta_el"].tolist() == [0, 10, 20, 30, 40, 50, 60]
    assert t["psid_th"].shape == (5, 9, 7)
    n = 6
    for j in range(n):  # ψ_d(i_d, −i_q, θ_j) = ψ_d(i_d, i_q, −θ_j), ψ_q and T odd
        np.testing.assert_allclose(t["psid_th"][:, 3, j], fm.psi_d_pos[:, 1, (-j) % n])
        np.testing.assert_allclose(t["psiq_th"][:, 3, j], -fm.psi_q_pos[:, 1, (-j) % n])
        np.testing.assert_allclose(t["Te_th"][:, 3, j], -fm.torque_pos[:, 1, (-j) % n])
    np.testing.assert_array_equal(t["psid_th"][..., -1], t["psid_th"][..., 0])  # periodic wrap
    np.testing.assert_allclose(t["psid_th"][..., :-1].mean(axis=-1), t["psid"], atol=1e-12)


def test_theta_derivative_of_a_harmonic():
    th = np.arange(72) * 5.0
    z = np.cos(np.radians(6 * th))
    np.testing.assert_allclose(theta_derivative(th, z, 360.0), -6 * np.sin(np.radians(6 * th)), atol=6 * 1e-3)  # 0.1 %
    t = simmodel.sim_tables(_with_positions(_linear_machine(n=5), n_pos=72, ripple=0.02), ALL, mirror=False)
    expect = -6 * 0.02 * t["psid"][..., None] * np.sin(np.radians(6 * t["theta_el"]))
    np.testing.assert_allclose(t["dpsid_dth"], expect, atol=1e-3 * np.abs(expect).max())


def test_field_levels_give_4d_tables():
    maps = [_with_positions(_linear_machine(psi_pm=f, n=5), n_pos=6, span=60.0) for f in (0.05, 0.1)]
    maps = [dataclasses.replace(m, psi_f=np.full(m.psi_d.shape, 10 * f), psi_f_pos=np.full(m.psi_d_pos.shape, 10 * f))
            for m, f in zip(maps, (0.05, 0.1))]
    t = simmodel.sim_tables(FieldFluxMaps(maps=maps, i_f=np.array([5.0, 10.0]), field_unit="A"), ALL)
    assert t["psid"].shape == (5, 9, 2) and t["psid_th"].shape == (5, 9, 7, 2) and t["Ldd_th"].shape == (5, 9, 7, 2)
    assert t["i_f"].tolist() == [5.0, 10.0]


def test_mirror_needs_theta_from_zero():
    fm = dataclasses.replace(_with_positions(_linear_machine(n=5), n_pos=6, span=60.0),
                             theta_el=np.arange(6) * 10.0 + 5.0)
    with pytest.raises(ValueError, match="θ_el = 0"):
        simmodel.sim_tables(fm, ALL, mirror=True)


def test_model_name_is_a_matlab_identifier():
    assert simmodel.model_name("48/8 IPM v2") == "TF_48_8_IPM_v2"
    assert simmodel.model_name("spmsm") == "spmsm"


# ---------------------------------------------------------------------------------------------- files
def test_files_written(tmp_path):
    fm = _with_positions(_linear_machine(n=5), n_pos=6, span=60.0)
    out = simmodel.write_simulation_model(str(tmp_path), "TF_spmsm", Model("spmsm").machine(full=True), fm, ALL,
                                          r_phase=0.12)
    script = Path(out["paths"]["script"]).read_text(encoding="utf-8")
    for title in simmodel.MODEL_TITLES.values():
        assert f"sub = [mdl '/{title}'];" in script
    assert script.count("ch.Script = code;") == 8 and "placeholder" not in script  # (model and warning)
    assert "interpn(tf_lut.id, tf_lut.iq, tf_lut.theta_el, tf_lut.psid_th" in script
    assert "interpn(tf_lut.psid_ax, tf_lut.psiq_ax, tf_lut.inv_theta_el, tf_lut.inv_id_th" in script
    assert "'InitialCondition', 'tf_lut.psi0_th'" in script
    data = loadmat(out["paths"]["tables"])
    assert data["psid_th"].shape == (5, 9, 7) and math.isclose(data["Rs"].item(), 0.12)
    assert data["inv_id"].shape == (40, 40) and data["inv_id_th"].shape == (40, 40, 7)
    assert data["psi0"].shape == (2, 1) and any("Inverse maps" in n for n in out["notes"])
    assert data["theta_offset_el"].item() == 90.0  # (the test model has no phase-A axis: 90° − 0)
    svg = Path(out["paths"]["image"]).read_text(encoding="utf-8")
    assert "<path" in svg and "<image" not in svg  # vector, no embedded raster
    assert os.path.getsize(out["paths"]["image_png"]) > 1000


def test_no_model_ticked_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        simmodel.write_simulation_model(str(tmp_path), "m", Model("spmsm").machine(full=True), _linear_machine(), ())


def test_find_matlab_and_run_args(tmp_path):
    exe = tmp_path / "matlab.exe"
    exe.write_text("")
    assert simmodel.find_matlab(str(exe)) == str(exe)  # the preferred path wins
    assert simmodel._release_key(r"C:\Program Files\MATLAB\R2024b\bin\matlab.exe") > \
        simmodel._release_key(r"C:\Program Files\MATLAB\R2023a\bin\matlab.exe")
    args = simmodel.matlab_run_args(str(tmp_path / "it's" / "build_x.m"))
    assert args[0] == "-batch" and args[1].startswith("run('") and "it''s/build_x.m')" in args[1]
    assert simmodel.matlab_env({"PATH": "x", "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": "y"}) == {"PATH": "x"}


def test_positions_survive_the_project_file():
    from torqueforge import project

    fm = dataclasses.replace(_with_positions(_linear_machine()), model=None)  # (the test model is no FemmModel)
    back = project.results_from_bytes(project.results_to_bytes(fm))
    np.testing.assert_array_equal(back.torque_pos, fm.torque_pos)
    np.testing.assert_array_equal(back.theta_el, fm.theta_el)


# ---------------------------------------------------------------------------------------------- GUI
def test_gui_card_and_export(tmp_path, monkeypatch):
    """The Simulation model card (with its folder) and the export after a run (offscreen, no MATLAB)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qtw = pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtCore

    qtw.QApplication.instance() or qtw.QApplication([])
    import torqueforge.gui.app as app_mod

    ini = str(tmp_path / "tf.ini")  # never the user's registry
    monkeypatch.setattr(window_common, "_settings", lambda: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    w = app_mod.MainWindow()
    try:
        assert any(run_key == "run_simmodel" for _c, run_key, _s, _b in w._analysis_cards)
        assert not hasattr(w, "sim_model_btn")  # the button of before: replaced by the analysis
        w.analysis_form.set_values({"run_simmodel": True, "sim_harm_dl": True, "sim_fund_if": True})
        w.sim_folder_edit.setText(str(tmp_path / "out"))
        fm = _with_positions(_linear_machine(n=5), n_pos=6, span=60.0)
        monkeypatch.setattr(w.results_panel, "study", SimpleNamespace(simmodel=fm))
        monkeypatch.setattr(w.results_panel, "_fill_graphs", lambda: None)  # (a bare study: no graphs)
        monkeypatch.setattr(simmodel, "find_matlab", lambda *a: "")
        stages = []
        w.results_panel.set_busy = lambda text, share=None: stages.append(text)  # (the busy row: spinner, progress)
        w.export_simulation_model()  # (in the background: the window stays usable)
        assert w.wait_sim_export()
        assert any("inverting the flux maps" in (t or "") for t in stages) and stages[-1] is None
        assert w.results_panel._sim_src is fm and "inv_id" in w.results_panel.sim_tables  # Results › Simulation Model
        name = f"TF_{w.type_id}"
        script = (tmp_path / "out" / f"build_{name}.m").read_text(encoding="utf-8")
        assert "Spatial harmonics diff L" in script and "Fundamental inverse flux" in script
        assert "MATLAB was not found" in w.results_panel.status.text()
        # default: the folder the project is saved in (the field empty); another project clears a chosen folder
        proj = tmp_path / "proj"
        proj.mkdir()
        w._reset_sim_folder()
        assert w.sim_folder_edit.text() == "" and "unsaved" in w.sim_folder_edit.placeholderText()
        w._set_project_path(str(proj / "machine.tqf"))
        assert str(proj) in w.sim_folder_edit.placeholderText()
        w.export_simulation_model()
        assert w.wait_sim_export() and (proj / "build_TF_machine.m").is_file()
        w.sim_folder_edit.setText(str(tmp_path / "elsewhere"))
        w._reset_sim_folder()
        assert w._sim_folder() == str(proj)
    finally:
        w.confirm_unsaved = False
        w.close()


# ---------------------------------------------------------------------------------------------- FEMM
@pytest.mark.femm
def test_femm_simulation_model_maps():
    """The analysis's own maps (FEMM): from θ_el = 0 over one period, the positions averaging to the maps; the tables
    with the mirror and positive differential inductances."""
    from .test_femm_model import _femm_available

    if not _femm_available():
        pytest.skip("FEMM is not installed")
    m = Model("spmsm")
    m.set("max_phase_current", m.get("phase_current"))  # (the maps up to 1.5·Î: moderate saturation)
    m.set_analyses(run_simulation_model=True, simulation_model_harmonics_differential=True,
                   simulation_model_id_points=3, simulation_model_iq_points=2, simulation_model_steps_per_60deg=2)
    m.run("simulation_model")
    fm = m.results.simulation_model_maps
    assert isinstance(fm, FluxMapResult) and fm.theta_el[0] == pytest.approx(0.0, abs=1e-9)
    period = fm.rotor_span_el
    assert period in (60.0, 360.0) and fm.psi_d_pos.shape[-1] == round(2 * period / 60)
    np.testing.assert_allclose(fm.psi_d_pos.mean(axis=-1), fm.psi_d, atol=1e-9)
    np.testing.assert_allclose(fm.torque_pos.mean(axis=-1), fm.torque, atol=1e-9)
    t = simmodel.sim_tables(fm, ALL, mirror=True)
    assert t["psid_th"].shape == (len(fm.i_d), 2 * len(fm.i_q) - 1, fm.psi_d_pos.shape[-1] + 1)
    for key in ("Ldd", "Lqq"):
        assert np.all(np.isfinite(t[key])) and np.all(t[key] > 0)


# ---------------------------------------------------------------------------------------------- MATLAB
@pytest.mark.skipif(os.environ.get("TF_MATLAB_TESTS") != "1" or not simmodel.find_matlab(),
                    reason="MATLAB run (minutes): set TF_MATLAB_TESTS=1 with MATLAB installed")
def test_matlab_short_circuit_matches_the_analytic_steady_state(tmp_path):
    """Build all four models in MATLAB (``-batch``, as the GUI) and run the differential-inductance ones in a
    three-phase short circuit at constant speed: the steady current of the ideal machine
    i_d = −ω²L_qψ/(R² + ω²L_dL_q), i_q = R·i_d/(ωL_q) (i_q < 0: the mirrored half of the tables)."""
    import subprocess

    psi, ld, lq, p, r, n_rpm = 0.1, 2e-3, 5e-3, 4, 0.1, 1500.0
    fm = _with_positions(_linear_machine(psi, ld, lq, i_max=100.0, p=p, n=9), n_pos=6, span=60.0, ripple=0.0)
    out = simmodel.write_simulation_model(str(tmp_path), "TF_test", Model("spmsm").machine(full=True), fm, ALL,
                                          r_phase=r)
    w = p * n_rpm / 60 * 2 * math.pi
    i_d = -w * w * lq * psi / (r * r + w * w * ld * lq)
    i_q = r * i_d / (w * lq)
    check = tmp_path / "check_sc.m"
    check.write_text(f"""
run(fullfile(pwd, 'build_TF_test.m'));
load_system('TF_test');
amp = [];
for t = {{'Fundamental diff L', 'Spatial harmonics diff L', 'Fundamental inverse flux', 'Spatial harmonics inverse flux'}}
    tag = strrep(t{{1}}, ' ', '_');
    add_block('simulink/Sources/Constant', ['TF_test/u_' tag], 'Value', '[0;0;0]');
    add_block('simulink/Sources/Constant', ['TF_test/wm_' tag], 'Value', '{w / p}');
    add_block('simulink/Sinks/To Workspace', ['TF_test/i_' tag], 'VariableName', ['i_' tag], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/Terminator', ['TF_test/T_' tag]);
    add_line('TF_test', ['u_' tag '/1'], [t{{1}} '/1']);
    add_line('TF_test', ['wm_' tag '/1'], [t{{1}} '/2']);
    add_line('TF_test', [t{{1}} '/1'], ['i_' tag '/1']);
    add_line('TF_test', [t{{1}} '/2'], ['T_' tag '/1']);
end
set_param('TF_test', 'StopTime', '0.3', 'MaxStep', '1e-5');
so = sim('TF_test');
for tag = {{'Fundamental_diff_L', 'Spatial_harmonics_diff_L', 'Fundamental_inverse_flux', 'Spatial_harmonics_inverse_flux'}}
    i = squeeze(so.get(['i_' tag{{1}}])); if size(i, 1) == 3 && size(i, 2) ~= 3, i = i.'; end
    last = i(end-200:end, :);
    amp(end+1) = max(sqrt(sum(last.^2, 2) * 2/3));  %#ok<AGROW>
end
fprintf('AMP'); fprintf(' %.6f', amp); fprintf('\\n');
""", encoding="utf-8")
    r_ = subprocess.run([simmodel.find_matlab(), "-batch", "check_sc"], cwd=tmp_path, capture_output=True, text=True,
                        timeout=900, env=simmodel.matlab_env(), check=False)
    assert r_.returncode == 0, r_.stdout[-3000:] + r_.stderr[-2000:]
    line = next(ln for ln in r_.stdout.splitlines() if ln.startswith("AMP"))
    amps = [float(x) for x in line.split()[1:]]
    expect = math.hypot(i_d, i_q)
    assert len(amps) == 4
    for a in amps:  # differential inductances and inverse flux alike
        assert a == pytest.approx(expect, rel=2e-3)
    assert Path(out["paths"]["script"]).is_file() and (tmp_path / "TF_test.slx").is_file()


@pytest.mark.skipif(os.environ.get("TF_MATLAB_TESTS") != "1" or not simmodel.find_matlab(),
                    reason="MATLAB run (minutes): set TF_MATLAB_TESTS=1 with MATLAB installed")
def test_matlab_info_bus_and_the_warning_outside_the_maps(tmp_path):
    """At standstill with a DC voltage the current rises to u/R = 500 A, beyond the maps (100 A): every model warns
    (TorqueForge:outsideMaps) and its info bus flags it; |i| from i_d, i_q of the bus lies beyond the maps at the end."""
    import subprocess

    fm = _with_positions(_linear_machine(0.1, 2e-3, 5e-3, i_max=100.0, p=4, n=9), n_pos=6, span=60.0, ripple=0.0)
    simmodel.write_simulation_model(str(tmp_path), "TF_w", Model("spmsm").machine(full=True), fm, ALL, r_phase=0.1)
    (tmp_path / "check_w.m").write_text(r"""
run(fullfile(pwd, 'build_TF_w.m'));
load_system('TF_w');
tags = {'Fundamental diff L', 'Spatial harmonics diff L', 'Fundamental inverse flux', 'Spatial harmonics inverse flux'};
for n = 1:numel(tags)
    t = tags{n}; g = sprintf('m%d', n);
    add_block('simulink/Sources/Constant', ['TF_w/u_' g], 'Value', '[50;-25;-25]');
    add_block('simulink/Sources/Constant', ['TF_w/w_' g], 'Value', '0');
    add_block('simulink/Signal Routing/Bus Selector', ['TF_w/s_' g], 'OutputSignals', 'i_d,i_q,outside_maps');
    add_block('simulink/Sinks/To Workspace', ['TF_w/id_' g], 'VariableName', ['id_' g], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/To Workspace', ['TF_w/iq_' g], 'VariableName', ['iq_' g], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/To Workspace', ['TF_w/out_' g], 'VariableName', ['out_' g], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/Terminator', ['TF_w/i_' g]);
    add_block('simulink/Sinks/Terminator', ['TF_w/T_' g]);
    add_line('TF_w', ['u_' g '/1'], [t '/1']);
    add_line('TF_w', ['w_' g '/1'], [t '/2']);
    add_line('TF_w', [t '/1'], ['i_' g '/1']);
    add_line('TF_w', [t '/2'], ['T_' g '/1']);
    add_line('TF_w', [t '/3'], ['s_' g '/1']);
    add_line('TF_w', ['s_' g '/1'], ['id_' g '/1']);
    add_line('TF_w', ['s_' g '/2'], ['iq_' g '/1']);
    add_line('TF_w', ['s_' g '/3'], ['out_' g '/1']);
end
set_param('TF_w', 'StopTime', '0.5', 'MaxStep', '1e-4');
lastwarn('');
so = sim('TF_w', 'CaptureErrors', 'on');
[msg, id] = lastwarn;
fprintf('WARN %s\n', id);
for n = 1:4
    g = sprintf('m%d', n);
    i = hypot(so.get(['id_' g]), so.get(['iq_' g])); o = so.get(['out_' g]);
    fprintf('RES %.4f %.4f %.4f\n', i(1), i(end), o(end));
end
""", encoding="utf-8")
    r_ = subprocess.run([simmodel.find_matlab(), "-batch", "check_w"], cwd=tmp_path, capture_output=True, text=True,
                        timeout=900, env=simmodel.matlab_env(), check=False)
    assert r_.returncode == 0, r_.stdout[-3000:] + r_.stderr[-2000:]
    assert "TorqueForge:outsideMaps" in r_.stdout, r_.stdout[-3000:]
    rows = [[float(x) for x in ln.split()[1:]] for ln in r_.stdout.splitlines() if ln.startswith("RES")]
    assert len(rows) == 4
    for first, last, outside in rows:
        assert first < 1.0 and outside == 1.0 and last > 99.0  # (inverse flux: held at the edge of the flux grid)


# ---------------------------------------------------------------------------------------------- EESM (3x3)
def _ideal_eesm(lmd=0.02, ld=2e-3, lq=5e-3, lf=0.5, p=4, i_max=100.0, n=7, levels=(0.0, 2.5, 5.0, 7.5, 10.0),
                n_pos=0, span=60.0):
    """Field flux maps of an ideal (linear) EESM: ψ_d = L_d i_d + L_md i_f, ψ_q = L_q i_q,
    ψ_f = 3/2·L_md i_d + L_f i_f (reciprocal with the amplitude-invariant Park transform), every level a map with ψ_f;
    ``n_pos``: values at every position (constant over θ)."""
    i_d, i_q = np.linspace(-i_max, 0.0, n), np.linspace(0.0, i_max, n)
    dd, qq = np.meshgrid(i_d, i_q, indexing="ij")
    maps = []
    for i_f in levels:
        psd, psq, psf = ld * dd + lmd * i_f, lq * qq, 1.5 * lmd * dd + lf * i_f
        fm = FluxMapResult(model=SimpleNamespace(pole_pairs=p), rotor_angle_mech=0.0, current_unit="A", i_d=i_d,
                           i_q=i_q, psi_d=psd, psi_q=psq, torque=1.5 * p * (psd * qq - psq * dd),
                           psi_abc=np.zeros((n, n, 3)), flux_linkage_per_turn=False, solve_seconds=0.0,
                           i_rated=i_max, field_current=i_f, field_unit="A", psi_f=psf)
        if n_pos:
            rep = lambda a: np.repeat(a[..., None], n_pos, axis=-1)
            fm = dataclasses.replace(fm, rotor_span_el=span, theta_el=np.arange(n_pos) * span / n_pos,
                                     psi_d_pos=rep(psd), psi_q_pos=rep(psq), torque_pos=rep(fm.torque),
                                     psi_f_pos=rep(psf))
        maps.append(fm)
    return FieldFluxMaps(maps=maps, i_f=np.asarray(levels, float), field_unit="A")


def test_eesm_tables_hold_the_3x3_inductances():
    lmd, ld, lq, lf = 0.02, 2e-3, 5e-3, 0.5
    t = simmodel.sim_tables(_ideal_eesm(lmd, ld, lq, lf, n_pos=6), ALL, mirror=True)
    assert t["field_model"] == "voltage" and t["psif"].shape == (7, 13, 5) and t["Lff_th"].shape == (7, 13, 7, 5)
    for key, value in (("Ldd", ld), ("Lqq", lq), ("Ldf", lmd), ("Lfd", 1.5 * lmd), ("Lff", lf), ("Lqf", 0.0),
                       ("Lfq", 0.0), ("Ldq", 0.0)):
        np.testing.assert_allclose(t[key], value, atol=1e-10, err_msg=key)
        np.testing.assert_allclose(t[key + "_th"], value, atol=1e-10, err_msg=key + "_th")
    np.testing.assert_allclose(t["dpsif_dth"], 0.0, atol=1e-12)


def test_eesm_without_field_flux_is_refused():
    """The field winding is always modelled with its voltage equation: maps without its flux linkage are refused
    (no model with the field current as input)."""
    maps = _ideal_eesm()
    maps = FieldFluxMaps(maps=[dataclasses.replace(m, psi_f=None) for m in maps.maps], i_f=maps.i_f, field_unit="A")
    with pytest.raises(ValueError, match="flux linkage"):
        simmodel.sim_tables(maps, FUND)
    with pytest.raises(ValueError, match="voltage equation"):
        simmodel.dl_function_code(False, "current")


def test_eesm_script_has_the_field_voltage_port(tmp_path):
    out = simmodel.write_simulation_model(str(tmp_path), "m", Model("spmsm").machine(full=True), _ideal_eesm(n_pos=6),
                                          ALL, r_phase=0.1, r_field=10.0, n_psi=9)
    script = Path(out["paths"]["script"]).read_text(encoding="utf-8")
    assert script.count("'/u_f'], 'Port', '3'") == 4 and script.count("'/i_f_out'], 'Port', '3'") == 4
    assert "u_f - tf_lut.Rf*x(3) - w*dpsif" in script and "zeros(3, 1)" in script
    assert "u_f - tf_lut.Rf*ifd" in script and "tf_lut.psif_ax, tf_lut.inv_theta_el, tf_lut.inv_if_th" in script
    assert loadmat(out["paths"]["tables"])["Rf"].item() == 10.0


@pytest.mark.femm
def test_femm_eesm_field_flux_and_reciprocity():
    """A real EESM (FEMM): the maps read ψ_f, the tables give the 3×3 inductances with L_fd ≈ 3/2·L_df."""
    from .test_femm_model import _femm_available

    if not _femm_available():
        pytest.skip("FEMM is not installed")
    m = Model("eesm_non_salient")
    m.set("max_phase_current", m.get("phase_current"))  # (the maps up to 1.5·Î: moderate saturation)
    m.set_analyses(run_simulation_model=True, simulation_model_rotor_position="fixed", simulation_model_id_points=5,
                   simulation_model_iq_points=3, simulation_model_field_levels=5)
    m.run("simulation_model")
    maps = m.results.simulation_model_maps
    assert isinstance(maps, FieldFluxMaps) and all(fm.psi_f is not None for fm in maps.maps)
    t = simmodel.sim_tables(maps, FUND, mirror=True)
    assert t["field_model"] == "voltage" and np.all(t["Lff"] > 0)
    # reciprocity of the derivatives: in the interior of the map (the edges and i_f = 0 have one-sided spline
    # derivatives, which amplify the noise of the FEM solutions)
    ratio = (t["Lfd"] / (1.5 * t["Ldf"]))[1:-1, 1:-1, 1:-1]
    assert float(np.median(ratio)) == pytest.approx(1.0, abs=0.1)


EESM_CHECK = """
run(fullfile(pwd, 'build_TF_eesm.m'));
load_system('TF_eesm');
for t = {'Fundamental diff L', 'Spatial harmonics diff L', 'Fundamental inverse flux', 'Spatial harmonics inverse flux'}
    tag = strrep(t{1}, ' ', '_');
    add_block('simulink/Sources/Constant', ['TF_eesm/u_' tag], 'Value', '[0;0;0]');
    add_block('simulink/Sources/Constant', ['TF_eesm/w_' tag], 'Value', 'W_MECH');
    add_block('simulink/Sources/Constant', ['TF_eesm/uf_' tag], 'Value', 'U_FIELD');
    add_block('simulink/Sinks/To Workspace', ['TF_eesm/i_' tag], 'VariableName', ['i_' tag], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/To Workspace', ['TF_eesm/if_' tag], 'VariableName', ['if_' tag], 'SaveFormat', 'Array');
    add_block('simulink/Sinks/Terminator', ['TF_eesm/T_' tag]);
    add_line('TF_eesm', ['u_' tag '/1'], [t{1} '/1']);
    add_line('TF_eesm', ['w_' tag '/1'], [t{1} '/2']);
    add_line('TF_eesm', ['uf_' tag '/1'], [t{1} '/3']);
    add_line('TF_eesm', [t{1} '/1'], ['i_' tag '/1']);
    add_line('TF_eesm', [t{1} '/2'], ['T_' tag '/1']);
    add_line('TF_eesm', [t{1} '/3'], ['if_' tag '/1']);
end
set_param('TF_eesm', 'StopTime', '1.0', 'MaxStep', '1e-5');
so = sim('TF_eesm');
res = [];
for tag = {'Fundamental_diff_L', 'Spatial_harmonics_diff_L', 'Fundamental_inverse_flux', 'Spatial_harmonics_inverse_flux'}
    i = squeeze(so.get(['i_' tag{1}])); if size(i, 1) == 3 && size(i, 2) ~= 3, i = i.'; end
    f = squeeze(so.get(['if_' tag{1}]));
    last = i(end-200:end, :);
    res(end+1:end+2) = [max(sqrt(sum(last.^2, 2) * 2/3)), f(end)];
end
fprintf('RES'); fprintf(' %.6f', res); fprintf('\\n');
"""


@pytest.mark.skipif(os.environ.get("TF_MATLAB_TESTS") != "1" or not simmodel.find_matlab(),
                    reason="MATLAB run (minutes): set TF_MATLAB_TESTS=1 with MATLAB installed")
@pytest.mark.parametrize("rotated", [False, True])
def test_matlab_eesm_builds_its_field_and_short_circuit(tmp_path, rotated):
    """The 3×3 models in MATLAB: from rest, a constant field voltage builds i_f = u_f/R_f, the shorted stator settles
    at the short-circuit current of the excitation L_md·i_f (ideal EESM); the inverse-flux models also with the flux
    grid in the principal axes."""
    import subprocess

    lmd, ld, lq, lf, p, r, r_f, u_f, n_rpm = 0.02, 2e-3, 5e-3, 0.5, 4, 0.1, 10.0, 50.0, 1500.0
    maps = _ideal_eesm(lmd, ld, lq, lf, p=p, i_max=150.0, n=9, n_pos=6)
    simmodel.write_simulation_model(str(tmp_path), "TF_eesm", Model("spmsm").machine(full=True), maps, ALL,
                                    r_phase=r, r_field=r_f, n_psi=21, rotated=rotated)
    w = p * n_rpm / 60 * 2 * math.pi
    psi = lmd * u_f / r_f
    i_d = -w * w * lq * psi / (r * r + w * w * ld * lq)
    i_q = r * i_d / (w * lq)
    script = EESM_CHECK.replace("W_MECH", f"{w / p:.12g}").replace("U_FIELD", f"{u_f:.12g}")
    (tmp_path / "check_eesm.m").write_text(script, encoding="utf-8")
    r_ = subprocess.run([simmodel.find_matlab(), "-batch", "check_eesm"], cwd=tmp_path, capture_output=True,
                        text=True, timeout=900, env=simmodel.matlab_env(), check=False)
    assert r_.returncode == 0, r_.stdout[-3000:] + r_.stderr[-2000:]
    vals = [float(x) for x in next(ln for ln in r_.stdout.splitlines() if ln.startswith("RES")).split()[1:]]
    assert len(vals) == 8
    for amp, i_f in zip(vals[0::2], vals[1::2]):  # differential inductances and inverse flux alike
        assert i_f == pytest.approx(u_f / r_f, rel=1e-3)
        assert amp == pytest.approx(math.hypot(i_d, i_q), rel=2e-3)


# ---------------------------------------------------------------------------------------------- inverse flux
def test_inverse_of_a_linear_machine_is_exact_everywhere():
    """ψ_d = ψ_pm + L_d i_d, ψ_q = L_q i_q: the inverse is linear – exact at the inverted points and, the second
    differences of a linear function being zero, also where the flux grid lies outside the current range."""
    psi, ld, lq = 0.1, 2e-3, 5e-3
    fm = _with_positions(_linear_machine(psi, ld, lq, n=7), n_pos=6, span=60.0, ripple=0.0)
    t = simmodel.sim_tables(fm, ALL)
    inv = inverse_flux.inverse_tables(t, True, n_psi=25)
    dd, qq = np.meshgrid(inv["psid_ax"], inv["psiq_ax"], indexing="ij")
    assert inv["inv_reached"] > 0.9  # (linear: the current rectangle maps onto the flux rectangle)
    np.testing.assert_allclose(inv["inv_id"], (dd - psi) / ld, atol=1e-6)
    np.testing.assert_allclose(inv["inv_iq"], qq / lq, atol=1e-6)
    assert inv["inv_id_th"].shape == (25, 25, 7)
    np.testing.assert_allclose(inv["inv_id_th"], np.repeat(((dd - psi) / ld)[..., None], 7, axis=-1), atol=1e-6)
    np.testing.assert_allclose(inv["inv_Te_th"][..., 0], 1.5 * 4 * (dd * qq / lq - qq * (dd - psi) / ld), atol=1e-6)
    np.testing.assert_allclose(inv["psi0"][:, 0], [psi, 0.0], atol=1e-12)


def test_inverse_of_a_saturated_map_meets_the_splines():
    """A saturating, cross-coupled map: every reached flux point gives back its flux through the splines of the
    maps; the continuation is linear-like."""
    i = np.linspace(-150, 150, 15)
    dd, qq = np.meshgrid(i, i, indexing="ij")
    psid = 0.08 * np.tanh(0.1 + 0.025 * dd) + 1e-4 * dd - 2e-8 * dd * qq ** 2
    psiq = 0.06 * np.tanh(qq / 12) + 2e-4 * qq - 1e-8 * qq * dd ** 2
    grids = inverse_flux.flux_grid({"d": psid, "q": psiq}, 30, [["d"], ["q"]])
    (cd, cq), ok = inverse_flux.invert([i, i], [psid, psiq], grids)
    assert 0.5 < ok.mean() < 1.0
    psi, _ = inverse_flux.Forward([i, i], [psid, psiq])(np.stack([cd[ok], cq[ok]], axis=1))
    g = np.stack([a[ok] for a in np.meshgrid(*grids, indexing="ij")], axis=1)
    assert np.abs(psi - g).max() < 1e-8
    assert np.all(np.isfinite(cd)) and np.abs(cd).max() < 3 * 150


def test_inverse_of_the_ideal_eesm_three_fluxes():
    lmd, ld, lq, lf = 0.02, 2e-3, 5e-3, 0.5
    t = simmodel.sim_tables(_ideal_eesm(lmd, ld, lq, lf), (("fundamental", "if"),))
    inv = inverse_flux.inverse_tables(t, False, n_psi=11)
    pd, pq, pf = np.meshgrid(inv["psid_ax"], inv["psiq_ax"], inv["psif_ax"], indexing="ij")
    i_d, i_q, i_f = np.linalg.solve(np.array([[ld, 0, lmd], [0, lq, 0], [1.5 * lmd, 0, lf]]),
                                    np.stack([pd.ravel(), pq.ravel(), pf.ravel()]))
    for key, ref in (("inv_id", i_d), ("inv_iq", i_q), ("inv_if", i_f)):
        np.testing.assert_allclose(inv[key].ravel(), ref, atol=1e-6, err_msg=key)
    np.testing.assert_allclose(inv["psi0"][:, 0], 0.0, atol=1e-12)  # i = 0, i_f = 0


def test_parallel_inversion_gives_the_tables_of_one_process(monkeypatch):
    """Worker processes: the fundamental table in chunks of flux points, the positions one per task – the tables of one
    process (to the Newton tolerance), the progress rising to 1."""
    monkeypatch.setattr(inverse_flux, "PARALLEL_MIN_POINTS", 100)  # (the small test maps: in worker processes too)
    started = []
    pool = inverse_flux.process_pool
    monkeypatch.setattr(inverse_flux, "process_pool", lambda n: (started.append(n), pool(n))[1])
    t = simmodel.sim_tables(_ideal_eesm(n_pos=6), ALL)
    one = inverse_flux.inverse_tables(t, True, n_psi=11, workers=1)
    shares = []
    par = inverse_flux.inverse_tables(t, True, n_psi=11, workers=2, progress=shares.append)
    assert started == [1, 2]
    for key, ref in one.items():
        if isinstance(ref, np.ndarray):
            np.testing.assert_allclose(par[key], ref, rtol=0, atol=1e-9 * max(1.0, float(np.max(np.abs(ref)))),
                                       err_msg=key)
    assert shares and shares[-1] == pytest.approx(1.0) and all(b >= a - 1e-12 for a, b in itertools.pairwise(shares))


def test_inverse_of_the_ideal_eesm_in_principal_axes(tmp_path):
    """The flux grid in the principal axes of (ψ_d, ψ_f) (PCA, ψ_q unchanged): V orthogonal, the tables the exact
    inverse at ψ = c + V·z, more of the grid inside the maps than the rectangular one; the model transforms its state."""
    lmd, ld, lq, lf = 0.02, 2e-3, 5e-3, 0.5
    maps = _ideal_eesm(lmd, ld, lq, lf, n_pos=6)
    t = simmodel.sim_tables(maps, ALL)
    inv = inverse_flux.inverse_tables(t, True, n_psi=11, rotated=True)
    v, c = inv["inv_V"], inv["inv_c"][:, 0]
    np.testing.assert_allclose(v.T @ v, np.eye(3), atol=1e-12)
    assert v[1, 1] == 1.0 and v[0, 1] == v[1, 0] == v[2, 1] == v[1, 2] == 0.0
    assert v[0, 0] > 0.5 and v[2, 2] > 0.5 and abs(v[0, 2]) > 1e-3  # a real rotation, z_1 ≈ ψ_d, z_3 ≈ ψ_f
    z = np.stack([a.ravel() for a in np.meshgrid(inv["z1_ax"], inv["z2_ax"], inv["z3_ax"], indexing="ij")])
    psi = c[:, None] + v @ z
    ref = np.linalg.solve(np.array([[ld, 0, lmd], [0, lq, 0], [1.5 * lmd, 0, lf]]), psi)
    for key, r in zip(("inv_id", "inv_iq", "inv_if"), ref):
        np.testing.assert_allclose(inv[key].ravel(), r, atol=1e-6, err_msg=key)
        np.testing.assert_allclose(inv[key + "_th"][..., 0].ravel(), r, atol=1e-6, err_msg=key + "_th")
    assert inv["inv_reached"] > inverse_flux.inverse_tables(t, False, n_psi=11)["inv_reached"]
    out = simmodel.write_simulation_model(str(tmp_path), "m", Model("spmsm").machine(full=True), maps, ALL,
                                          r_phase=0.1, r_field=10.0, n_psi=9, rotated=True)
    script = Path(out["paths"]["script"]).read_text(encoding="utf-8")
    assert script.count("z = tf_lut.inv_V.'' * (x(1:3) - tf_lut.inv_c);") == 2
    assert "tf_lut.z1_ax, tf_lut.z2_ax, tf_lut.z3_ax, tf_lut.inv_theta_el, tf_lut.inv_if_th" in script
    assert "principal axes" in " ".join(out["notes"])


def test_script_has_the_info_bus_and_the_map_warning(tmp_path):
    out = simmodel.write_simulation_model(str(tmp_path), "m", Model("spmsm").machine(full=True), _ideal_eesm(n_pos=6),
                                          ALL, r_phase=0.1, r_field=10.0, n_psi=9)
    script = Path(out["paths"]["script"]).read_text(encoding="utf-8")
    assert script.count("'/info'], 'Port', '4'") == 4 and script.count("add_block('simulink/Sources/Clock'") == 4
    for method in ("dl", "if"):
        names = simmodel.info_names(method, "voltage")
        assert "names = {" + ", ".join(f"'{n}'" for n in names) + "};" in script
        assert f"'simulink/Signal Routing/Demux', [sub '/info_demux'], 'Outputs', '{len(names)}'" in script
    assert script.count("function map_warning(info, t, tf_lut)") == 4
    assert script.count("'TriggerType', 'rising'") == 4
    assert script.count("warning(''TorqueForge:outsideMaps''") == 4
    for harmonics in (False, True):  # the info vector as long as the names
        for method, code in (("dl", simmodel.dl_function_code(harmonics, "voltage")),
                             ("if", simmodel.if_function_code(harmonics, "voltage"))):
            line = next(c for c in code if c.startswith("info = ["))
            n = sum(3 if part.strip().startswith(("x(1:3)", "cur", "u_abc", "i_abc")) else 1
                    for part in line[8:-2].split(";"))
            assert n == len(simmodel.info_names(method, "voltage")), (method, line)
    pm = simmodel.if_function_code(False, "")
    line = next(c for c in pm if c.startswith("info = ["))
    width = {"x(1:2)": 2, "cur": 2, "u_abc": 3, "i_abc": 3}
    assert sum(next((v for k, v in width.items() if p.strip().startswith(k)), 1) for p in line[8:-2].split(";")) \
        == len(simmodel.info_names("if", ""))


def test_pchip_rows_is_scipys_pchip():
    from scipy.interpolate import PchipInterpolator

    rng = np.random.default_rng(1)
    x = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    y = np.cumsum(rng.random((40, 5)), axis=1)
    y[:10] = np.sin(y[:10])  # also non-monotone rows
    xq = rng.uniform(0, 10, 40)
    v, d = inverse_flux.pchip_rows(x, y, xq)
    for k in range(40):
        p = PchipInterpolator(x, y[k])
        assert v[k] == pytest.approx(float(p(xq[k])), abs=1e-12)
        assert d[k] == pytest.approx(float(p.derivative()(xq[k])), abs=1e-12)


def test_field_inductance_stays_positive_where_the_field_saturates():
    """ψ_f saturating strongly over five levels (a cubic spline's derivative turns negative at the top level): the
    PCHIP derivative keeps L_ff > 0 – the 3×3 matrix positive definite."""
    maps = _ideal_eesm()
    sat = [0.0, 0.92, 1.84, 2.57, 2.85]  # ψ_f(i_f) at i = 0 of the FEMM EESM (Wb, levels 0 … 10 A)
    maps = FieldFluxMaps(maps=[dataclasses.replace(m, psi_f=m.psi_f - 0.5 * f + s)
                               for m, f, s in zip(maps.maps, maps.i_f, sat)], i_f=maps.i_f, field_unit="A")
    from scipy.interpolate import CubicSpline

    assert CubicSpline(maps.i_f, sat).derivative()(10.0) < 0  # (what a cubic spline gives)
    t = simmodel.sim_tables(maps, FUND)
    assert np.all(t["Lff"] > 0)


# ---------------------------------------------------------------------------------------------- results graphs
def _eesm_tables(rotated, n_psi=9):
    t = simmodel.sim_tables(_ideal_eesm(n_pos=6), ALL)
    return t | inverse_flux.inverse_tables(t, True, n_psi=n_psi, rotated=rotated)


@pytest.mark.parametrize("rotated", [False, True])
def test_graph_slices_of_the_tables(rotated):
    """The slices the graphs show: the forward tables at a field level and rotor position, the inverse maps at a flux
    level, the reached points (currents inside the range – the model's outside_maps), the round trip exact."""
    from torqueforge import simmodel_plots as sp

    t = _eesm_tables(rotated)
    sl = sp.Slice(level=2, flux=4, pos=3)
    np.testing.assert_array_equal(sp.forward(t, "psid", sl), t["psid_th"][:, :, 3, 2])
    np.testing.assert_array_equal(sp.forward(t, "Ldd", sp.Slice(level=1)), t["Ldd"][..., 1])
    np.testing.assert_array_equal(sp.inverse(t, "if", sl), t["inv_if_th"][:, :, 4, 3])
    np.testing.assert_array_equal(sp.inverse(t, "id", sp.Slice(flux=4)), t["inv_id"][:, :, 4])
    assert len(sp.position_labels(t)) == 6 and len(sp.position_labels(t, inverse=True)) == 6
    assert len(sp.flux_labels(t)) == 9 and sp.flux_labels(t)[0].startswith("z_3" if rotated else "ψ_f")
    ok = sp.reached(t, sp.Slice(flux=4))
    inside = np.ones_like(ok)
    for key, ax in (("id", t["id"]), ("iq", t["iq"]), ("if", t["i_f"])):
        c = t["inv_" + key][:, :, 4]
        inside &= (c >= ax[0] - 1e-9) & (c <= ax[-1] + 1e-9)
    np.testing.assert_array_equal(ok, inside)
    assert 0 < ok.mean() < 1
    psi = sp.grid_points(t, sp.Slice(flux=4))  # the grid points in ψ (rotated: c + V z)
    i = np.stack([t[k][:, :, 4].ravel() for k in ("inv_id", "inv_iq", "inv_if")])
    ref = np.array([[2e-3, 0, 0.02], [0, 5e-3, 0], [0.03, 0, 0.5]]) @ i  # the ideal EESM forward
    for a, r in zip(psi, ref):
        np.testing.assert_allclose(a.ravel(), r, atol=1e-9)
    assert sp.round_trip(t, sl).max() < 1e-8


def test_every_graph_draws(tmp_path):
    """Every graph of the Simulation Model tab draws, PMSM and EESM, mean and at a position."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    from torqueforge import simmodel_plots as sp

    pm = simmodel.sim_tables(_with_positions(_linear_machine(n=5), n_pos=6, span=60.0), ALL)
    pm |= inverse_flux.inverse_tables(pm, True, n_psi=9)
    fns = (sp.plot_flux_maps, sp.plot_inductances, sp.plot_field_inductances, sp.plot_torque, sp.plot_inverse_maps,
           sp.plot_inverse_3d, sp.plot_round_trip, sp.plot_flux_grid)
    for t in (pm, _eesm_tables(False), _eesm_tables(True)):
        for fn in fns:
            if fn is sp.plot_field_inductances and not sp.has_field(t):
                continue
            for pos in (None, 2):
                fig = Figure()
                fn(fig, t, sp.Slice(level=1, flux=3, pos=pos))
                fig.savefig(tmp_path / "g.png", dpi=30)
                assert fig.axes


def test_results_tab_of_the_simulation_model(tmp_path, monkeypatch):
    """Results › Simulation Model: the forward tables from the maps of the results (flux maps, inductances, torque)
    and – once the model is written – the inverse maps, with the field level, flux level and rotor position."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qtw = pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QSettings

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path))
    qtw.QApplication.instance() or qtw.QApplication([])
    from torqueforge.femm import build_model
    from torqueforge.femm.runner import StudyResult
    from torqueforge.gui.results_panel import ResultsPanel, graph_tab_of

    m = Model("eesm")
    inp = m._inp
    model = build_model(m.type_id, core.params(inp), m.winding, core.excitation_values(inp), core.femm_values(inp))
    maps = _ideal_eesm(n_pos=6)
    rp = ResultsPanel()
    rp.sim_refine = (1, 1)  # unrefined tables first (the refined ones below)
    try:
        rp.show_study(StudyResult(model=model, fem_file="", simmodel=maps), "eesm")
        sim = [n for n, _ in rp._graphs_all if graph_tab_of(n) == "simmodel"]
        assert len(sim) == 5 and rp.tabs.isTabVisible(rp._graph_tabs["simmodel"])
        assert rp.tabs.tabText(rp._graph_tabs["simmodel"]) == "Simulation Model"
        assert "Field-Winding Inductances" in sim[2] and "Inverse Flux Maps" in sim[-1]
        assert rp.sim_level_combo.count() == 5 and rp.sim_pos_combo.count() == 7  # (the mean and 6 positions)
        rp.set_sim_tables(_eesm_tables(True), maps)  # after the export: with the inverse maps
        rp.tabs.setCurrentIndex(rp._graph_tabs["simmodel"])
        assert rp.graph_list.count() == 8 and rp.sim_flux_combo.count() == 9
        for row in range(rp.graph_list.count()):
            rp.graph_list.setCurrentRow(row)
            shown = {k for k, w in rp._sim_items.items() if w.isVisibleTo(rp)}
            name = rp.graph_list.item(row).text()
            assert ("sim_flux" in shown) == ("Inverse" in name or "Round Trip" in name), name
            assert ("sim_level" in shown) == ("Inverse" not in name and "Round" not in name and "Grid" not in name)
            assert rp.graph_fig.axes, name
        rp.sim_pos_combo.setCurrentIndex(3)  # (redrawn at that position)
        rp.sim_flux_combo.setCurrentIndex(0)
        assert rp.graph_fig.axes
        rp.set_sim_tables(_eesm_tables(False), object())  # tables of other maps: not shown
        assert rp.sim_flux_combo.itemText(0).startswith("z_3")
        rp.sim_refine = (2, 2)  # refined tables (the main window's options): the positions between marked
        rp.show_study(StudyResult(model=model, fem_file="", simmodel=maps), "eesm")
        assert list(rp.sim_tables["refine"]) == [2, 2] and rp.sim_level_combo.count() == 9
        assert rp.sim_pos_combo.count() == 13 and "interpolated" in rp.sim_pos_combo.itemText(2)
        assert "interpolated" not in rp.sim_pos_combo.itemText(3)
    finally:
        rp.close()


# ---------------------------------------------------------------------------------------------- refined tables
def _strip(a, factors):
    """Every ``factors[k]``-th point along the axes of a table (the original points of refined tables)."""
    return a[tuple(slice(None, None, f) for f in factors[:a.ndim])]


@pytest.mark.parametrize("field", [False, True])
def test_refined_tables_keep_the_map_points(field):
    maps = _ideal_eesm(n_pos=6) if field else _with_positions(_linear_machine(n=5), n_pos=6, span=60.0)
    t = simmodel.sim_tables(maps, ALL, mirror=True)
    assert simmodel.refine_tables(t, 1, 1) is t
    r = simmodel.refine_tables(t, 3, 2)
    assert "src" in r and r["src"]["psid"] is t["psid"] and list(r["refine"]) == [3, 2]
    assert len(r["id"]) == 3 * (len(t["id"]) - 1) + 1 and len(r["theta_el"]) == 2 * (len(t["theta_el"]) - 1) + 1
    np.testing.assert_allclose(r["id"][::3], t["id"])
    for k, a in t.items():
        if not isinstance(a, np.ndarray) or a.ndim < 2:
            continue
        f = [3, 3] + ([2] if k.endswith("th") else []) + [3] * 2
        b = _strip(np.asarray(r[k]), f)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9 * np.max(np.abs(a)) + 1e-15, err_msg=k)


def test_refined_tables_lie_on_the_map_surface():
    """Between the map points the refined tables are the spline (PCHIP along i_f) and its exact derivatives; the
    inductances agree with the slope of the refined flux table."""
    maps = _ideal_eesm(n_pos=6)
    t = simmodel.sim_tables(maps, FUND, mirror=True)
    r = simmodel.refine_tables(t, 4)
    axes = [t["id"], t["iq"], t["i_f"]]
    fwd = inverse_flux.Forward(axes, [t["psid"], t["psiq"], t["psif"]])
    x = np.stack([g.ravel() for g in np.meshgrid(r["id"], r["iq"], r["i_f"], indexing="ij")], axis=1)
    psi, jac = fwd(x)
    shape = r["psid"].shape
    for a, n in enumerate(("psid", "psiq", "psif")):
        np.testing.assert_allclose(r[n], psi[:, a].reshape(shape), atol=1e-14)
    np.testing.assert_allclose(r["Lff"], jac[:, 2, 2].reshape(shape), atol=1e-12)
    np.testing.assert_allclose(r["Ldq"], jac[:, 0, 1].reshape(shape), atol=1e-12)
    slope = np.gradient(r["psid"], r["id"], axis=0)  # central differences of the dense table ≈ L_dd
    assert np.max(np.abs(slope[1:-1] - r["Ldd"][1:-1])) < 1e-2 * np.max(np.abs(r["Ldd"]))


def test_refined_lookup_error_falls_with_the_square_of_the_spacing():
    """A saturating map: the linear lookup of the refined tables between their points approaches the spline of the
    maps and its derivative (L) with the square of the spacing – what the refinement can reach: the interpolation of
    the maps, not more (the spline's own distance from the true map stays)."""
    from scipy.interpolate import RegularGridInterpolator

    i_d, i_q = np.linspace(-200, 200, 9), np.linspace(0, 200, 5)
    dd, qq = np.meshgrid(i_d, i_q, indexing="ij")
    fm = dataclasses.replace(_linear_machine(n=5), i_d=i_d, i_q=i_q, psi_d=0.08 * np.tanh((dd + 60) / 150),
                             psi_q=0.12 * np.tanh(qq / 120) * (1 - 0.1 * np.tanh(dd / 300)), torque=0 * dd)
    t = simmodel.sim_tables(fm, FUND, mirror=True)
    fwd = inverse_flux.Forward([t["id"], t["iq"]], [t["psid"], t["psiq"]])
    g = np.linspace(-199, 199, 141)
    pts = np.stack([a.ravel() for a in np.meshgrid(g, g, indexing="ij")], axis=1)
    psi, jac = fwd(pts)
    errs = []
    for n in (1, 2, 4, 8):
        r = simmodel.refine_tables(t, n)
        e_l = np.max(np.abs(RegularGridInterpolator((r["id"], r["iq"]), r["Ldd"])(pts) - jac[:, 0, 0]))
        e_psi = np.max(np.abs(RegularGridInterpolator((r["id"], r["iq"]), r["psid"])(pts) - psi[:, 0]))
        errs.append((e_psi, e_l))
    for (p0, l0), (p1, l1) in itertools.pairwise(errs):
        assert p1 < p0 / 3 and l1 < l0 / 2.5  # (≈ 1/4 per halving)


def test_export_with_refined_tables(tmp_path):
    out = simmodel.write_simulation_model(str(tmp_path), "m", Model("spmsm").machine(full=True), _ideal_eesm(n_pos=6),
                                          ALL, r_phase=0.1, r_field=10.0, n_psi=9, refine=2, refine_th=3)
    mat = loadmat(out["paths"]["tables"])
    base = simmodel.sim_tables(_ideal_eesm(n_pos=6), ALL)
    assert "src" not in mat and mat["id"].size == 2 * base["id"].size - 1
    assert mat["theta_el"].size == 3 * (base["theta_el"].size - 1) + 1
    np.testing.assert_allclose(mat["inv_theta_el"].ravel(), base["theta_el"])  # the inverse maps: solved positions
    inv = inverse_flux.inverse_tables(base, True, n_psi=9, theta0_el=float(mat["theta_offset_el"].item()))
    np.testing.assert_allclose(mat["inv_id_th"], inv["inv_id_th"], atol=1e-12)
    assert "refined" in " ".join(out["notes"]) and "tf_lut.inv_theta_el" in Path(out["paths"]["script"]).read_text(
        encoding="utf-8")
    t = out["tables"]  # (the graphs: the inverse ones at the solved position nearest the chosen one)
    from torqueforge import simmodel_plots as sp

    sl = sp.Slice(level=0, flux=4, pos=1)  # θ between two solved positions
    assert sp.inverse_pos(t, sl) == 0 and "nearest solved position" in sp._pos_note(t, sl, inverse=True)
    assert sp.inverse_pos(t, sp.Slice(pos=3)) == 1 and "nearest" not in sp._pos_note(t, sp.Slice(pos=3), inverse=True)
    assert np.nanmax(sp.round_trip(t, sp.Slice(level=0, flux=4, pos=3))) < 1e-9


def test_field_range_of_its_own_and_negative_field_currents():
    """The field levels of the simulation model span k_f·I_f,min … k_f·I_f,max (k_f apart from the stator range k);
    an EESM may go below 0 (I_f,min down to −I_f,max)."""
    from torqueforge.api import Model

    m = Model("eesm")
    i_max = m.get("max_field_current")
    m.set_field(min_field_current=-0.3 * i_max)
    m.set_analyses(run_simulation_model=True, simulation_model_field_levels=14, simulation_model_range=1.5)
    assert m.check() == []
    np.testing.assert_allclose(m.plan()["sim_field_fractions"], np.arange(-3, 11) / 10, atol=1e-12)
    m.set_analyses(simulation_model_field_range=0.5)
    np.testing.assert_allclose(m.plan()["sim_field_fractions"], np.arange(-3, 11) / 20, atol=1e-12)
    np.testing.assert_allclose(m.plan()["sim_iq_fractions"][-1], 1.5)  # (the stator range stays k)
