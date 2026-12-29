"""Figures for the TorqueForge manual.

Run from the project root:  uv run python docs/handbook/make_figures.py
The FEMM studies run through the scripting API (torqueforge.api), i.e. exactly as in the GUI.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure

from torqueforge.api import Model
from torqueforge.dimensions import dimensions, draw_dimensions
from torqueforge.femm import plots
from torqueforge.geometry import default_params, generate_machine
from torqueforge.geometry.catalog import MACHINE_TYPES, TOPOLOGY_TREE
from torqueforge.plotting import plot_machine
from torqueforge.winding import generate_winding, harmonic_analysis
from torqueforge.winding_plots import plot_connection, plot_harmonics, plot_phasors, plot_slot_layout

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
DPI = 170


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight")
    print("wrote", name)


def leaves(nodes):
    for key, rest in nodes:
        if isinstance(rest, tuple):
            yield from leaves(rest)
        else:
            yield key, rest


def machine(type_id, **kw):
    p = default_params(type_id)
    w = generate_winding(p["N_slot"], 2 * p["Zp"])
    return generate_machine(type_id, p, winding=w, **kw)


# ---------------------------------------------------------------- topology gallery
types = [(t, lab) for t, lab in leaves(TOPOLOGY_TREE) if MACHINE_TYPES[t].arrangement == "inner"]  # 19 rotors
cols = 5
rows = -(-len(types) // cols)
fig = Figure(figsize=(3.2 * cols, 3.3 * rows))
for k, (tid, label) in enumerate(types):
    ax = fig.add_subplot(rows, cols, k + 1)
    m = machine(tid, num_poles=2)
    plot_machine(m, ax, show_legend=False, show_phase_labels=False)
    ax.set_title(f"{MACHINE_TYPES[tid].name}", fontsize=9)
    ax.set_axis_off()
fig.tight_layout()
save(fig, "topologies.png")

# ---------------------------------------------------------------- cross-section with dimensions
for tid, key, name in (("ipmsm_v", "alpha_v", "dim_ipmsm_alpha.png"), ("ipmsm_v", "H_s2", "dim_stator_hs2.png"),
                       ("eesm", "pole_width", "dim_eesm_pole.png")):
    fig = Figure(figsize=(5.5, 5))
    ax = fig.add_subplot()
    m = machine(tid, num_poles=1)
    plot_machine(m, ax, show_legend=False, show_phase_labels=False)
    draw_dimensions(ax, dimensions(m, key))
    ax.set_axis_off()
    save(fig, name)

fig = Figure(figsize=(7, 7))
ax = fig.add_subplot()
plot_machine(machine("ipmsm_v", full_machine=True), ax, show_legend=True)
ax.set_axis_off()
save(fig, "ipmsm_full.png")

# ---------------------------------------------------------------- winding
for slots, poles, y, tag in ((48, 8, None, "48_8"), (12, 10, 1, "12_10")):
    w = generate_winding(slots, poles, y)
    fig = Figure(figsize=(12, 1.6 if w.single_layer else 2.2))
    plot_slot_layout(fig.add_subplot(), w)
    save(fig, f"layout_{tag}.png")
    fig = Figure(figsize=(11, 4))
    spec, sigma = harmonic_analysis(slots, poles, w.coil_span)
    plot_harmonics(fig.add_subplot(1, 2, 1), spec)
    plot_phasors(fig.add_subplot(1, 2, 2), w)
    fig.suptitle(f"Q = {slots}, 2p = {poles}, y = {w.coil_span}: {w.kind}, σ_d = {sigma * 100:.2f} %")
    fig.subplots_adjust(top=0.78)
    save(fig, f"harmonics_{tag}.png")
w = generate_winding(48, 8)
fig = Figure(figsize=(11, 4.5))
plot_connection(fig.add_subplot(), w, 10, 2)  # N_c = 10, a = 2
save(fig, "connection_48_8_a2.png")

# ---------------------------------------------------------------- FEMM studies through the scripting API
# (the same session logic as the GUI: half-wave symmetry, calibration, connection, derived results)
WORKDIR = os.path.join(OUT, "_femm")  # own folder: a running TorqueForge GUI uses %TEMP%/torqueforge
os.makedirs(WORKDIR, exist_ok=True)


def solve(model, *analyses):
    r = model.run(*analyses, workdir=WORKDIR)
    print(f"{model.type_id}: {', '.join(r.analyses)} in {r.elapsed:.1f} s")
    return r


def operating(model):
    """Example operating point of the figures: Î = 100 A, γ = 30°, R_s = 30 mΩ, U_dc = 400 V, n_max = 10000 rpm."""
    model.update({"phase_current": 100.0, "current_angle": 30.0}, "excitation")
    model.update({"phase_resistance_mode": "manual", "phase_resistance": 0.03}, "resistance")
    model.update({"dc_link_voltage": 400.0}, "operating")
    model.update({"max_speed": 10000.0}, "analyses")
    return model


# ---- IPMSM single V
ipm = operating(Model("ipmsm_v"))
ipm.update({"rotation_steps_per_60deg": 8, "flux_map_resolution": "accurate", "torque_speed_method": "accurate",
            "efficiency_strategy_mtpa": True, "efficiency_strategy_max_efficiency": True}, "analyses")
r = solve(ipm, "static", "rotation", "iron_losses", "open_circuit", "flux_map", "torque_speed", "effmap")
model = ipm.femm_model()

fig = Figure(figsize=(7, 6))
plots.plot_field(fig, fig.add_subplot(), r.static, outlines=plots.model_outlines(model))
save(fig, "field_static.png")
fig = Figure(figsize=(8, 3.5))
plots.plot_gap(fig.add_subplot(), r.static)
save(fig, "airgap.png")

fig = Figure(figsize=(12, 3.6))
plots.plot_torque(fig.add_subplot(1, 3, 1), r.rotation)
plots.plot_flux_linkage(fig.add_subplot(1, 3, 2), r.rotation)
plots.plot_back_emf(fig.add_subplot(1, 3, 3), r.rotation)
fig.tight_layout()
save(fig, "rotation.png")

fig = Figure(figsize=(14, 3.8))
plots.plot_torque(fig.add_subplot(1, 3, 1), r.open_circuit)
plots.plot_back_emf(fig.add_subplot(1, 3, 2), r.open_circuit)
plots.plot_emf_harmonics(fig.add_subplot(1, 3, 3), r.open_circuit)
fig.axes[0].set_title("Cogging torque")
for ax in fig.axes:
    ax.title.set_fontsize(9)  # the long voltage titles would overlap
fig.tight_layout()
save(fig, "open_circuit.png")

fig = Figure(figsize=(9, 3.6))
plots.plot_loss_breakdown(fig, r.iron_losses)
save(fig, "loss_breakdown.png")
print("iron losses", r.iron_losses.regions, r.iron_losses.components)

fm = r.flux_map
for q in ("psi_d", "psi_q"):
    fig = Figure(figsize=(6, 5))
    plots.plot_map_3d(fig, fm, q)
    save(fig, f"fluxmap_{q}.png")
fig = Figure(figsize=(7, 5.5))
plots.plot_operating_plane(fig, fm)
save(fig, "operating_plane.png")
fig = Figure(figsize=(9, 3.6))
plots.plot_mtpa(fig, fm)
save(fig, "mtpa.png")

ts = r.torque_speed
fig = Figure(figsize=(8, 4))
plots.plot_torque_speed(fig, ts)
save(fig, "torque_speed.png")
fig = Figure(figsize=(8, 6))
plots.plot_torque_speed_operating_point(fig, ts)
save(fig, "torque_speed_op.png")
print(f"torque-speed: base {ts.base_speed:.0f} rpm, T {ts.base_torque:.1f} Nm, Pmax {ts.max_power / 1e3:.1f} kW")

maps = r.efficiency_maps
fig = Figure(figsize=(8, 5))
plots.plot_efficiency_map(fig, maps["me"], "eta")
save(fig, "eff_pmsm_eta.png")
print("eta_max (ME): {:.2f} % at {:.0f} rpm, {:.1f} Nm".format(*maps["me"].peak()))
fig = Figure(figsize=(10, 7))
plots.plot_loss_map(fig, r.loss_map, maps["me"].material, 6000.0)
save(fig, "lossmap_pmsm.png")

# ---- EESM (salient pole): efficiency maps of three strategies
eesm = operating(Model("eesm"))
eesm.update({"efficiency_strategy_mtpa": True, "efficiency_strategy_weighted": True,
             "efficiency_rotor_loss_weight": 3.0, "efficiency_strategy_max_efficiency": True}, "analyses")
em = solve(eesm, "effmap").efficiency_maps
for strat, key in (("mtpa", "eta"), ("me", "eta"), ("mtpa", "i_f"), ("mtpa", "power_factor"), ("me", "p_loss")):
    fig = Figure(figsize=(8, 5))
    plots.plot_efficiency_map(fig, em[strat], key)
    save(fig, f"eff_eesm_{strat}_{key}.png")
fig = Figure(figsize=(8, 5))
plots.plot_efficiency_difference(fig, em["me"], em["mtpa"], "eta")
save(fig, "eff_eesm_diff.png")
fig = Figure(figsize=(8, 5))
plots.plot_efficiency_difference(fig, em["weighted"], em["me"], "p_rotor")
save(fig, "eff_eesm_diff_rotor.png")

# ---- mechanics (centrifugal stresses at 1.2 · n_max = 12000 rpm, yield strength 350 MPa)
for tid, name in (("ipmsm_v", "ipmsm"), ("synrm", "synrm"), ("eesm", "eesm")):
    mech = Model(tid)
    mech.update({"max_speed": 10000.0, "mechanics_overspeed_factor": 1.2}, "analyses")
    res = solve(mech, "mechanics")
    mr, ev = res.mechanics_result, res.mechanics
    print(f"mechanics {tid}: σ_max {ev['iron_max'] / 1e6:.0f} MPa, yields at {ev['yield_speed']:.0f} rpm")
    fig = Figure(figsize=(7, 5.5))
    plots.plot_mech_stress(fig, fig.add_subplot(), mr, ev, full=tid == "synrm")
    save(fig, f"mech_{name}_stress.png")
    if tid == "ipmsm_v":
        fig = Figure(figsize=(7, 5.5))
        plots.plot_mech_deformation(fig, fig.add_subplot(), mr, ev)
        save(fig, "mech_ipmsm_deform.png")
        fig = Figure(figsize=(8, 4))
        plots.plot_mech_speed(fig, mr, ev, 10000.0)
        save(fig, "mech_ipmsm_speed.png")
