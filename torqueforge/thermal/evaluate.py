"""The thermal results of a session, evaluated live from the electromagnetic results (``engine.derived``)."""

from __future__ import annotations

import numpy as np

from .analysis import (
    T_CEILING,
    MagnetCoupling,
    MapLosses,
    Solver,
    ThermalResult,
    calibrate_hotspots,
    losses_of_point,
    peak_durations,
    profile_transient,
    s1_curve,
    teeth_share,
)
from .params import FE_MODELS
from .setup import thermal_analysis_values, thermal_setup

_SETUP_MEMO: dict = {}


def setup_of(inp: dict):
    """:func:`.setup.thermal_setup` with a small memo (the setup follows the inputs only; of the analyses the settings of
    the Thermal card alone count: which analyses are ticked does not change it)."""
    key = repr({k: inp.get(k) for k in ("type_id", "stator", "rotor", "coil_span", "winding", "resistance",
                                         "excitation", "field", "temperature", "materials", "cooling",
                                         "femm")}
               | {"thermal": {k: v for k, v in thermal_analysis_values(inp).items() if k != "run_thermal"}})
    if key not in _SETUP_MEMO:
        if len(_SETUP_MEMO) > 8:
            _SETUP_MEMO.clear()
        _SETUP_MEMO[key] = thermal_setup(inp)
    return _SETUP_MEMO[key]


def thermal_spec(inp: dict) -> dict:
    """What the FE cross-section is solved with (its part fingerprint): conductivities and contacts."""
    return setup_of(inp).specs()


def thermal_of(inp: dict, study, derived: dict, analyses: dict) -> tuple[ThermalResult | None, str]:
    """Temperatures of the ticked thermal analyses: ``(result | None, note)``."""
    from .section_analytic import analytic_section

    try:
        ts = setup_of(inp)
    except Exception as e:  # noqa: BLE001
        return None, f"Thermal model: {e}"
    from .builder import frame_dims

    notes = list(ts.notes) + [f"Thermal model: {n}" for n in frame_dims(ts)["notes"]]
    sec = getattr(study, "thermal", None) if study is not None else None
    blocks = None
    fe_model = ts.ana.get("th_model", "hybrid") in FE_MODELS
    if not fe_model or sec is None:
        if fe_model:
            notes.append("Thermal model: the FE cross-section has not been computed yet – the analytic network is "
                         "used until Run Analysis solves it.")
        sec, blocks = analytic_section(ts)
        model = "network (analytic cross-section)"
    else:
        model = "hybrid (FE cross-section)"
        cond = getattr(sec, "conductors", None) or {}
        if cond:
            model = (f"hybrid (FE cross-section, {cond['conductors']} conductors meshed in {cond['slots']} slot(s) "
                     "of the section)")
    notes += list(getattr(sec, "notes", []) or [])
    solver = Solver(ts, sec, blocks)
    ac = getattr(study, "ac_rotation", None) if study is not None else None
    if getattr(sec, "patterns", None) and ac is not None:  # the AC excess among the meshed conductors
        from .ac_share import excess_shares

        solver.cu_excess = excess_shares(sec.patterns, ac)
        if solver.cu_excess is not None:
            notes.append("Thermal cross-section: the AC excess of the copper losses is distributed among the meshed "
                         "conductors as the AC winding losses give it per coil side and radial position.")
    coupling = solver.coupling
    res = ThermalResult(model=model, coupling=coupling, limits=dict(solver.limits), section=sec, setup=ts,
                        solver=solver)
    share, note = teeth_share(derived.get("losses"), ts)
    speed = float(analyses.get("speed_rpm", 0.0))
    # operating point: the single operating point's losses (full-period rotation), else from the efficiency map
    effmaps = derived.get("effmaps") or {}
    key = "me" if "me" in effmaps else next(iter(effmaps), None)
    em = effmaps.get(key) if key is not None else None
    maps = MapLosses(em, share) if em is not None else None
    if coupling == "full":
        solver.mag, note_c = magnet_coupling(inp, study, derived, analyses, ts, maps, key, share)
        if note_c:
            notes.append(note_c)
    if ts.ana.get("th_op", True):
        loss = None
        if derived.get("losses") is not None:
            loss = losses_of_point(derived["losses"], derived.get("copper") or {}, share)
        if loss is None or sum(loss.values()) <= 0:
            notes.append("Thermal operating point: no losses of the single operating point – tick the rotation "
                         "(full period) in the Analyses tab.")
        else:
            tq_op = None
            rot = getattr(study, "rotation", None)
            if solver.mag is not None and rot is not None and len(getattr(rot, "torque", ())):
                tq_op = float(np.mean(rot.torque))  # the losses' change with the magnet temperature at its torque
            op = solver.point(speed, loss, tq_op)
            if solver.runaway(op.temps):
                res.runaway = runaway_text(solver, op)
                notes.append(f"Thermal operating point: {res.runaway}")
            else:
                res.point = op
                calibrate_hotspots(solver, op)
            if note:
                notes.append(note)
    if (ts.ana.get("th_s1", True) or ts.ana.get("th_peak", True)) and maps is None:
        notes.append("S1 continuous torque / peak duration: they need the efficiency map (Analyses › Efficiency map).")
    if maps is not None:
        if res.point is None:  # hot-spot factors from a mid-range point of the map
            n_mid = float(em.speed_rpm[len(em.speed_rpm) // 4])
            t_mid = 0.5 * float(np.nan_to_num(maps.envelope(n_mid))[0])
            op = solver.point(n_mid, maps(n_mid, t_mid)[0], t_mid)
            calibrate_hotspots(solver, op)
        if ts.ana.get("th_s1", True) or ts.ana.get("th_peak", True):
            res.s1 = s1_curve(solver, maps)
        if ts.ana.get("th_peak", True):
            n_pk = float(ts.ana.get("th_peak_speed", 0.0) or 0.0)
            if n_pk <= 0:  # base speed: the end of the constant-torque range
                env = np.asarray(em.envelope, float)
                drop = np.flatnonzero(env < 0.99 * env[0])
                n_pk = float(em.speed_rpm[drop[0] - 1] if len(drop) and drop[0] > 0 else em.speed_rpm[0])
            res.peak = peak_durations(solver, maps, res.s1, n_pk)
    if ts.ana.get("th_cycle", False):
        pl = derived.get("profile_losses")
        if pl is None and derived.get("load_profile") is not None:
            notes.append("Thermal load profile: it needs the drive-cycle losses (Analyses › Drive-cycle losses) and "
                         "a load profile (Operating Point tab).")
        elif pl is not None:
            res.cycle = profile_transient(solver, pl.profile, pl, derived.get("demag"))
            gone = np.flatnonzero(~np.isfinite(np.asarray(res.cycle["winding"], float)))
            if len(gone):
                notes.append(f"Thermal load profile: from {res.cycle['time'][gone[0]]:.0f} s on the machine is beyond "
                             f"{T_CEILING:.0f} °C – the cooling does not take the losses away; no temperatures after it.")
    if solver.mag is not None:
        notes += solver.mag.notes()
    if res.point is not None:  # (the field view and the 3D view of the temperatures need the FE field)
        from .plots import section_field_missing

        why = section_field_missing(res)
        if why:
            notes.append(f"Temperature field of the cross-section (Fields, 3D Model): {why}")
    res.notes = notes
    return res, ""


def runaway_text(solver: Solver, op) -> str:
    """What the user reads instead of temperatures where the operating point has no steady state."""
    p = sum(v for k, v in op.losses.items() if k not in ("ok", "p_cu_ac"))
    t, part = solver.time_to_limit(op.speed_rpm, op.losses)
    text = (f"no steady temperatures – the cooling does not take the losses of {p:.0f} W away, the machine keeps heating "
            f"up beyond {T_CEILING:.0f} °C (the copper losses rise with the temperature).")
    if np.isfinite(t):
        name = {"winding": "winding", "field": "field winding", "magnets": "magnets"}[part]
        dur = f"{t:.0f} s" if t < 120 else f"{t / 60:.1f} min"
        text += (f" From {float(solver.ts.ana.get('th_t0', 40.0)):g} °C the {name} would reach the limit of "
                 f"{solver.limits[part]:.0f} °C after {dur}.")
    return text + " Lower the current, or choose a stronger cooling (Cooling tab)."


def magnet_coupling(inp: dict, study, derived: dict, analyses: dict, ts, maps, key, share: float):
    """The coupling both ways from the loss maps at T_mag ± ΔT (``study.lossmap_temps``): ``(MagnetCoupling | None,
    note)`` – None (evaluated as Standard) without magnets, efficiency map or the extra maps."""
    from .. import core

    if float(ts.areas.get("magnets", 0.0)) <= 0:
        return None, "Coupling both ways: the machine has no magnets – evaluated as Standard (copper two-way)."
    if maps is None:
        return None, ("Coupling both ways: it needs the efficiency map (Analyses › Efficiency map) – evaluated as "
                      "Standard until then.")
    temps = getattr(study, "lossmap_temps", None) if study is not None else None
    if not temps:
        return None, ("Coupling both ways: the loss maps at T_mag ± ΔT are not computed yet (Run Analysis) – "
                      "evaluated as Standard (copper two-way, magnets one-way) until then.")
    cu = derived.get("copper") or core.copper_of(inp)
    mat = core.material_values(inp)
    conn = inp["winding"]["connection"]
    by_t = {float(inp["temperature"]["magnet_temp"]): maps}
    for t, lm in temps.items():
        ems, err = core.efficiency_maps_of(lm, analyses, cu, mat, conn)
        if not ems:
            return None, f"Coupling both ways: the efficiency map at {t:g} °C failed ({err}) – evaluated as Standard."
        by_t[float(t)] = MapLosses(ems.get(key) or next(iter(ems.values())), share)
    mc = MagnetCoupling(by_t, float(inp["temperature"]["magnet_temp"]))
    return mc, (f"Coupling both ways: losses and current interpolated at the magnet temperature between the loss "
                f"maps at {', '.join(f'{t:g}' for t in mc.temps)} °C.")
