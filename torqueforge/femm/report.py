"""Tabular summary of a study (used by the results table and the CSV export)."""

from __future__ import annotations

import contextvars
import csv
import datetime as _dt
import math
import os
import re
from dataclasses import dataclass

import numpy as np

from ..geometry.catalog import MACHINE_TYPES
from ..winding import CONNECTIONS, line_current_factor, phase_voltage_limit, voltage_limit_label
from . import skew
from .analysis import emf_harmonics, harmonic_amplitude, park
from .fluxmap import TorqueSpeedResult
from .losses import IronLossResult
from .model import MAGNET_GROUP
from .runner import StudyResult, dq_angle

Row = tuple[str, str, str, str]  # section, quantity, value, unit
# the FEMM time of an analysis run together with others: its share of the batch (runner.FemmStudy.execute)
FEMM_TIME = "FEMM time (share of the run's wall-clock time)"
HEADING = "## "  # quantity of a sub-heading row inside a section (no value)
NOTE_NAMES = ("Note", "Warning", "Error")  # rows that carry a text, not a value


def drop_empty_headings(rows: list[Row]) -> list[Row]:
    """Sub-headings with no quantity (other than notes) under them in their section."""
    out = []
    for k, r in enumerate(rows):
        if r[1].startswith(HEADING):
            nxt = next((q for q in rows[k + 1:] if q[0] == r[0] and q[1] not in NOTE_NAMES), None)
            if nxt is None or nxt[1].startswith(HEADING):
                continue
        out.append(r)
    return out


class _Num(str):
    """The display text of a number that keeps the exact value (``value``): the exports write the value, the table
    shows the text."""

    value: float


# True while the exports build the table a second time with every number at full precision (``repr``): values written
# into a text, such as "a / b", then come out exactly as well (:func:`summary_table`)
_FULL_PRECISION: contextvars.ContextVar[bool] = contextvars.ContextVar("report_full_precision", default=False)


def format_value(v: float, digits: int = 3) -> str:
    """A number as the results table shows it (``digits`` significant digits; "–" without a value)."""
    if v is None or math.isnan(v):
        return "–"
    if math.isinf(v):  # e.g. a sleeve that never lifts off, a speed limit not reached
        return "∞" if v > 0 else "−∞"
    if _FULL_PRECISION.get():
        text = repr(float(v))
    elif abs(v) < 1e-9:  # numerical zero (e.g. i_d of a pure q-current)
        text = "0"
    else:
        mag = math.floor(math.log10(abs(v)))
        decimals = max(0, digits - 1 - mag)
        text = f"{v:.{decimals}f}"
    out = _Num(text)
    out.value = float(v)
    return out


_f = format_value  # (the short name of the many rows below)


# current density in the conductors (rms) above which a hint is shown – guide values for continuous operation
J_RMS_LIQUID, J_RMS_SHORT = 10.0, 20.0  # A/mm²: liquid cooling needed / beyond continuous operation


def current_density_notes(what: str, j_rms: float) -> list[str]:
    """Hint on a high current density ``j_rms`` [A/mm², rms] in the ``what`` (an operating point, not a limit of the
    model: the FEMM results hold at any current density)."""
    if j_rms > J_RMS_SHORT:
        return [(f"Very high current density in the {what}: J_Cu = {j_rms:.3g} A/mm² rms – above ≈ "
                 f"{J_RMS_SHORT:g} A/mm² even liquid cooling does not hold it continuously (short-time / peak only).")]
    if j_rms > J_RMS_LIQUID:
        return [(f"High current density in the {what}: J_Cu = {j_rms:.3g} A/mm² rms – continuously only with liquid "
                 f"cooling (guide values: air-cooled ≈ 3–8, liquid-cooled up to ≈ {J_RMS_SHORT:g} A/mm² rms).")]
    return []


def no_current_note(magnets: bool) -> str:
    """Note for a rotation without excitation current (Î = 0 and no field current): the torque is the cogging
    torque of the magnets for a PM rotor; without magnets (SynRM, EESM with I_f = 0) there is no excitation at all."""
    if magnets:
        return ("Î = 0: the rotation gives only the cogging torque of the magnets – the analysis Open circuit "
                "evaluates it and the back-EMF directly.")
    return "Î = 0: the rotation gives only the cogging torque (no excitation: torque ≈ 0)."


def _has_magnets(m, type_id: str | None) -> bool:
    """Whether the rotor carries permanent magnets: by the machine type, else by the magnet regions of the model."""
    if type_id in MACHINE_TYPES:
        return bool(MACHINE_TYPES[type_id].magnets)
    sketch = getattr(m, "sketch", None)
    return sketch is None or any(lb.group == MAGNET_GROUP for lb in sketch.labels)


MACHINE_SECTION = "Machine Constants"


def machine_rows(study: StudyResult, machine: dict | None) -> list[Row]:
    """Characteristic constants of the machine, each only where it is defined and known: resistances, PM flux
    linkage, inductances, torque / back-EMF / motor constant, active masses and rotor inertia. ``machine``:
    ``{"copper": core.copper(...), "masses", "inertia", "notes"}`` (core.masses_of)."""
    m = study.model
    rows: list[Row] = []
    s = MACHINE_SECTION
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    machine = machine or {}
    exc = m.excitation
    amps = exc.get("mode", "turns_current") == "turns_current"  # flux linkage in Wb, currents in A
    i_peak = float(exc.get("current_peak", 0.0)) if amps else 0.0
    i_rms = i_peak / math.sqrt(2)
    p = m.pole_pairs
    field = bool(m.field_excitation)
    magnets = "Magnets" in machine.get("masses", {})

    add(HEADING + "Electrical", "")
    # resistances (Windings tab: estimated or entered)
    cu = machine.get("copper") or {}
    r_s = None
    if cu and not cu.get("error") and amps:
        r_s = float(cu["R_s"])
        add("Phase resistance R_s (stator winding temperature)", _f(r_s * 1e3), "mΩ")
    if field and cu and not cu.get("error") and not math.isnan(cu.get("R_f", math.nan)) and cu.get("R_f"):
        add("Field winding resistance R_f (all poles in series)", _f(float(cu["R_f"])), "Ω")

    # flux linkage of the excitation (magnets / field current): open circuit, else flux maps, else angle sweep
    psi, source, held = None, "", None
    oc = getattr(study, "open_circuit", None)
    if oc is not None:  # (the field current of the operating point)
        _, ps = oc.flux_linkage_full_period()
        psi, source, held = harmonic_amplitude(ps[:, 0]), "open circuit", oc
    elif study.fluxmap is not None:  # (the highest field level, I_f,max)
        fm = study.fluxmap.top if getattr(study.fluxmap, "maps", None) is not None else study.fluxmap
        psi, source, held = abs(float(fm.psi_d0)), "flux maps", fm
    elif study.angle_sweep is not None:  # (I_f,max)
        psi, source, held = abs(float(study.angle_sweep.psi_d0)), "current angle sweep", study.angle_sweep
    if psi is not None and amps and (magnets or field):
        i_f, f_unit = getattr(held, "field_current", None), getattr(held, "field_unit", "")
        fe = getattr(getattr(held, "model", None), "field_excitation", None) if source == "open circuit" else None
        if i_f is None and fe:  # (untagged result: the open circuit runs at the field current of the operating point)
            i_f, f_unit = fe.get("value"), fe.get("unit", "")
        at = (f"I_f = {float(i_f):g} {f_unit or 'A'}" if i_f is not None else "the field current of the source")
        name = ("PM flux linkage ψ_PM" if magnets and not field else
                f"Field flux linkage ψ_f (at {at})" if not magnets else
                f"Excitation flux linkage ψ_0 (magnets + field at {at})")
        add(f"{name} – fundamental, peak ({source})", _f(psi), "Wb")
        # back-EMF constant from the fundamental: E_ph,peak = p·ω_m·ψ
        conn = getattr(study.rotation or oc, "connection", "star")
        k_ph = p * psi * (2 * math.pi * 1000 / 60) / math.sqrt(2)  # phase rms per 1000 rpm
        k_ll = k_ph * (math.sqrt(3) if conn == "star" else 1.0)
        add(f"Back-EMF constant k_E (line-to-line rms per 1000 rpm, {conn})", _f(k_ll), "V/krpm")
        add("Back-EMF constant k_E = p·ψ (phase peak per mechanical rad/s)", _f(p * psi), "V·s/rad")

    # inductances at MTPA and rated current: flux maps, else current angle sweep
    mt = None
    if study.fluxmap is not None:
        fm = study.fluxmap.top if getattr(study.fluxmap, "maps", None) is not None else study.fluxmap
        mt, src = fm.mtpa_at(fm.i_rated), "flux maps"
    elif study.angle_sweep is not None:
        mt, src = study.angle_sweep.mtpa_at(), "current angle sweep"
    if mt is not None and amps and not (math.isnan(mt["L_d"]) or math.isnan(mt["L_q"])):
        add(f"L_d / L_q at MTPA, Î_max = {_f(mt['current'])} A ({src})", f"{_f(mt['L_d'] * 1e3)} / {_f(mt['L_q'] * 1e3)}",
            "mH")
        if mt["L_d"] > 0:
            add("Saliency ratio L_q / L_d", _f(mt["L_q"] / mt["L_d"]))
    elif study.rotation is not None and amps and i_peak > 0:
        # apparent inductances at the operating point: L_q = ψ_q/i_q, L_d = (ψ_d − ψ_0)/i_d (needs ψ_0 and an i_d)
        dq = study.rotation.dq()
        i_d, i_q = float(dq["i_d"].mean()), float(dq["i_q"].mean())
        l_q = float(dq["psi_q"].mean()) / i_q if abs(i_q) > 0.05 * i_peak else None
        psi0 = psi if magnets or field else 0.0  # reluctance machine: no excitation flux
        l_d = (float(dq["psi_d"].mean()) - psi0) / i_d if abs(i_d) > 0.05 * i_peak and psi0 is not None else None
        if l_q is not None:
            add("L_q at the operating point (ψ_q / i_q, rotation)", _f(l_q * 1e3), "mH")
        if l_d is not None:
            add("L_d at the operating point ((ψ_d − ψ_0) / i_d, rotation)", _f(l_d * 1e3), "mH")
        if l_d and l_q and l_d > 0:
            add("Saliency ratio L_q / L_d", _f(l_q / l_d))

    # torque constant: torque per rms phase current at the operating point (rotation), else MTPA at Î_max
    torque, where = None, ""
    if study.rotation is not None and i_rms > 0:
        torque, where = float(study.rotation.torque.mean()), "operating point, rotation"
    elif study.static is not None and i_rms > 0:
        torque, where = float(study.static.torque_nm), "operating point, single position"
    elif mt is not None and amps and mt["current"] > 0:
        torque, where, i_rms = float(mt["torque"]), "MTPA at Î_max", float(mt["current"]) / math.sqrt(2)
    if torque is not None and i_rms > 0 and abs(torque) > 1e-9:
        k_t = abs(torque) / i_rms
        add(f"Torque constant k_T = T / I_rms ({where})", _f(k_t), "Nm/A")
        if r_s:
            # P_Cu = 3·R_s·I_rms² (phase quantities): k_M = T / √P_Cu
            add("Motor constant k_M = T / √P_Cu (DC copper losses)", _f(k_t / math.sqrt(3 * r_s)), "Nm/√W")

    masses = machine.get("masses") or {}
    add(HEADING + "Masses and Inertia", "")
    if masses:
        for name, kg in masses.items():
            add(name, _f(kg), "kg")
        total = sum(masses.values())
        add("Total active mass", _f(total), "kg")
        if torque is not None and total > 0:
            add(f"Torque per active mass ({where})", _f(abs(torque) / total), "Nm/kg")
    if machine.get("inertia"):
        add("Rotor inertia J (active length, without shaft)", _f(machine["inertia"] * 1e4), "kg·cm²")
    for n in machine.get("notes", []):
        add("Note", n)
    return rows


def gap_torque_split(res) -> tuple[float, float] | None:
    """Double rotor: the torque through the inner and the outer air gap [Nm] – of a single position
    (``FemmResult``), or the means over a rotation (``SweepResult``, skew slices averaged); None with one air gap."""
    def of(x):
        g = getattr(x, "gap_torques", None)
        if g is None:
            return None
        g = np.asarray(g, dtype=float)
        return g.mean(axis=0) if g.ndim == 2 else None

    if hasattr(res, "torque_nm"):  # single position
        g = (getattr(res, "info", None) or {}).get("gap_torques")
        g = None if g is None else np.asarray(g, dtype=float)
    else:
        g = of(res)
        slices = getattr(res, "skew_slices", None) or []
        if g is None and len(slices) > 1 and all(of(x) is not None for x in slices):
            g = np.mean([of(x) for x in slices], axis=0)
    if g is None or len(g) != 2:
        return None
    return float(g[0]), float(g[1])


def loss_torque(losses) -> float | None:
    """Drag torque of the losses the magnetostatic torque does not contain [Nm]: iron losses of stator and rotor
    plus the eddy-current losses of magnets, sleeve and wedges and the mechanical losses (friction, windage, where
    included) over the mechanical angular speed, P / Ω. The shaft torque is the air-gap torque minus it (motoring;
    generating: more torque is needed). Copper losses are supplied from the electrical side. None without losses or
    at standstill."""
    if losses is None or losses.speed_rpm <= 0:
        return None
    p = (losses.total + losses.magnet_total + losses.sleeve_total + losses.wedge_total
         + (getattr(losses, "mechanical", None) or 0.0))
    return p / (2 * math.pi * losses.speed_rpm / 60.0)


# the loss parts of the drive-cycle losses as the efficiency map names them
_PROFILE_LOSS_NAMES = {"p_cu": "Stator copper losses", "p_field": "Field copper losses", "p_fe": "Iron losses",
                       "p_pm": "Magnet eddy-current losses", "p_sleeve": "Sleeve eddy-current losses",
                       "p_wedge": "Wedge eddy-current losses", "p_fw": "Mechanical losses (friction, windage)"}


def profile_rows(res) -> list[Row]:
    """Table section of the losses along a load profile (``loadprofile.ProfileResult``)."""
    from ..loadprofile import LOSS_LABELS
    from .efficiency import STRATEGIES

    rows: list[Row] = []
    e = res.energies
    s = f"Load profile – {res.profile.name}"
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    t_out = float(e.get("t_infeasible", 0.0) or 0.0)
    if t_out > 0:  # samples without an operating point: not evaluated (never counted as 0 W) – first
        add("Not evaluated – no operating point: time / share of the profile",
            f"{_f(t_out)} / {_f(100.0 - float(e.get('share_evaluated', 100.0)))}", "s / %")
    machines = int(e.get("machines", 1) or 1)
    per = " (per machine)" if machines > 1 else ""  # the energies of one of the machines sharing the wheel torque
    add("Duration / samples", f"{_f(e['duration'])} / {len(res.profile.time)}", "s / –")
    if "distance_km" in e:
        add("Distance", _f(e["distance_km"]), "km")
    add("RMS torque of the profile", _f(e["rms_torque"]), "Nm")
    add("Cycle efficiency (energy-weighted" + (", evaluated samples)" if t_out > 0 else ")"), _f(e["eta_cycle"]), "%")
    if e["E_mech_motor"] > 0 or e["E_el_motor"] > 0:
        add(f"Motoring{per}: efficiency / mechanical energy / electrical energy",
            f"{_f(e['eta_motor'])} / {_f(e['E_mech_motor'])} / {_f(e['E_el_motor'])}", "% / Wh / Wh")
    if e["E_mech_generator"] > 0:
        add(f"Generating{per}: efficiency / mechanical energy / electrical energy fed back",
            f"{_f(e['eta_generator'])} / {_f(e['E_mech_generator'])} / {_f(e['E_el_generator'])}", "% / Wh / Wh")
    add(f"Total loss energy{per} / mean losses", f"{_f(e['E_loss'])} / {_f(e['mean_loss'])}", "Wh / W")
    if e["E_idle"] > 0:
        add("  of which at no load (T = 0, n > 0)", _f(e["E_idle"]), "Wh")
    if e.get("E_standstill", 0.0) > 0:
        add("  of which at standstill with torque (n = 0)", _f(e["E_standstill"]), "Wh")
    for key, label in LOSS_LABELS.items():
        val = e.get(f"E_{key[2:]}", 0.0)
        if val > 0:
            add(f"  {_PROFILE_LOSS_NAMES.get(key, label + ' losses')} "
                f"({100 * val / max(e['E_loss'], 1e-12):.1f} % of the loss energy)", _f(val), "Wh")
    add(f"Net electrical energy{per} (from the inverter)", _f(e["E_el_net"]), "Wh")
    if "wh_per_km" in e:
        add(f"Net electrical energy per distance{per}", _f(e["wh_per_km"]), "Wh/km")
    if machines > 1:  # the vehicle: n machines
        if "E_el_net_vehicle" in e:
            add(f"Net electrical energy, vehicle ({machines} machines)", _f(e["E_el_net_vehicle"]), "Wh")
        if "wh_per_km_vehicle" in e:
            add(f"Net electrical energy per distance, vehicle ({machines} machines)", _f(e["wh_per_km_vehicle"]),
                "Wh/km")
    if e["E_brake"] > 0:
        add(f"Mechanical brake{per} (beyond the generator limit)", _f(e["E_brake"]), "Wh")
    if e["t_short"] > 0:
        add("Time above the torque limit (not delivered)", _f(e["t_short"]), "s")
    if e["t_over_speed"] > 0:
        add("Time above n_max (not evaluated)", _f(e["t_over_speed"]), "s")
    add("Efficiency map / braking points", f"{STRATEGIES.get(res.strategy, res.strategy)} / {res.generator_model}")
    for note in res.notes:
        add("Note", note)
    return rows


def critical_current_rows(demag, res) -> list[Row]:
    """The section of the critical current (the analysis "Critical current": the load cases re-solved along their
    current directions, and over the magnet temperature)."""
    s = "Critical current (demagnetisation)"
    u = res.current_unit
    rows: list[Row] = []
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    if demag.imax_above_critical is not None:
        add("Caution", f"The drive current limit Î_max = {_f(demag.i_max)} {u} lies above the critical current "
                        f"{_f(demag.imax_above_critical.crit_current)} {u} of the overcurrent case (−i_d): field "
                        "weakening at the current limit demagnetises the magnets.")
    add("Magnet temperature (solutions) / tolerated demagnetised volume",
        f"{_f(res.temp)} °C / {_f(100 * demag.tolerance)} %")
    for c in demag.cases:
        how = ("confirmed by a FEMM solution" if c.crit_confirmed and 0 < c.crit_current < math.inf
               else "estimate – see the note" if not c.crit_confirmed else "")
        add(f"{c.label}: critical current (> {_f(100 * c.tolerance)} % demagnetised; {_f(c.crit_factor)} × |i|"
            + (f", {how}" if how else "") + ")", _f(c.crit_current), u)
        if len(c.solved) > 2:
            add(f"{c.label}: FEMM solutions along the case", ", ".join(_f(i) for i in c.solved), u)
        temps, curve = np.asarray(c.temps, dtype=float), np.asarray(c.crit_curve, dtype=float)
        ok = np.isfinite(curve) & (curve > 0)
        if ok.any():
            k = int(np.argmin(np.where(ok, curve, np.inf)))
            add(f"{c.label}: lowest critical current over the magnet temperature (at {_f(float(temps[k]))} °C)",
                _f(float(curve[k])), u)
    if demag.cases and any(c.name == "overcurrent" for c in demag.cases):
        add("Î_max against the critical current (−i_d)",
            "Î_max ABOVE – field weakening at the current limit demagnetises the magnets"
            if demag.imax_above_critical is not None else "below")
    for n in getattr(demag, "crit_notes", None) or []:
        add("Note", n)
    add("Note", "The critical current comes from FEMM solutions along the case (re-solved at it until a solution lies "
                "within 1 %; H_∥ linear in the current between neighbouring solutions). Over the magnet temperature "
                "the no-load field scales with B_r(T) at the saturation of the solved temperature.")
    return rows


def _ac_short(method: str) -> str:
    try:
        from torqueforge_transient.ac_multistatic import SHORT
    except Exception:  # noqa: BLE001
        return method
    return SHORT.get(method, method)


def _ac_source(obj, basis: str) -> str:
    """Where the field of an AC result comes from (its rotor positions)."""
    if getattr(obj, "source", "own") == "femm":
        return f"FEMM solutions of the {basis} (slot outlines, {obj.samples} positions per period)"
    if getattr(obj, "method", "") in ("iterated", "transient"):
        return f"own transient runs with the conductors drawn ({obj.samples} positions per period)"
    return f"own field run with the conductors drawn ({obj.samples} positions per period)"


def _ac_rows(add, study, losses) -> None:
    """The section of the AC losses of the stator winding (resolved conductors): at the Operating Point, at no load,
    the efficiency map."""
    ops = [(name, getattr(study, key, None)) for name, key in (("operating point", "ac_rotation"),
                                                                ("open circuit", "ac_open_circuit"))]
    amap = getattr(study, "ac_map", None)
    if all(op is None for _, op in ops) and amap is None:
        return
    from torqueforge_transient.ac_losses import METHOD_NAMES
    from torqueforge_transient.ac_multistatic import calibration_text

    s = "AC winding losses"
    for name, op in ops:
        if op is None:
            continue
        r = op.result
        add(s, HEADING + name.capitalize(), "")
        add(s, "Method", METHOD_NAMES.get(op.method, op.method))
        add(s, "Field of the method", _ac_source(op, "rotation" if name == "operating point" else "open circuit"))
        add(s, "Speed / frequency f₁", f"{op.speed_rpm:g} / {_f(op.speed_rpm / 60 * study.model.pole_pairs)}",
            "rpm / Hz")
        add(s, "Conductor loss of the active part P (2D, whole machine)", _f(r.p_active), "W")
        add(s, "  DC part P_DC (the same currents, uniform)", _f(r.p_dc_active), "W")
        add(s, "  AC excess P − P_DC", _f(r.p_active - r.p_dc_active), "W")
        if r.p_dc_active > 0:
            add(s, "k_AC = P / P_DC (active part)", _f(r.k_ac))
        pos = r.by_position()
        if pos:
            add(s, "Loss per radial position (from the slot opening)",
                ", ".join(_f(v) for _, v in sorted(pos.items())), "W")
        if r.circulating_rms:
            add(s, "Circulating current between the paths (largest, rms)", _f(r.circulating_rms), "A")
        if r.iterations:
            add(s, "B+ iterations", str(len(r.iterations)))
        if r.harmonics:
            top = sorted(r.harmonics.items(), key=lambda kv: -kv[1])[:3]
            add(s, "Largest harmonics (order: W)", ", ".join(f"{k}: {_f(v)}" for k, v in sorted(top)))
        sp = losses.speed_rpm if losses is not None else None
        if sp is not None and abs(sp - op.speed_rpm) > 1e-6 * max(1.0, sp) and name == "operating point":
            ex = op.excess_at(sp)
            add(s, f"AC excess at {sp:g} rpm (Operating Point now)", _f(ex) if np.isfinite(ex) else "– (run again)",
                "W")
        if np.isfinite(op.torque_mean) and getattr(op, "source", "own") != "femm":
            add(s, "Torque of the winding's field solution (check against FEMM)", _f(op.torque_mean), "Nm")
        if op.mesh.get("elements"):
            add(s, "Mesh with resolved conductors: elements", str(op.mesh["elements"]))
        add(s, "Computing time", _f(op.seconds), "s")
        for n in op.notes:
            add(s, "Note", n)
    if amap is not None:
        add(s, HEADING + "Efficiency map", "")
        add(s, "Method", METHOD_NAMES.get(amap.method, amap.method))
        add(s, "Field of the method", _ac_source(amap, "loss map"))
        pts = int(np.prod(amap.p_dc.shape))
        add(s, "Points (field levels × currents × angles)", " × ".join(str(x) for x in amap.p_dc.shape) + f" = {pts}")
        if amap.method == "submodel":
            add(s, "Frequencies of the slot submodel", f"{amap.columns} up to {_f(amap.f_max)}", "– / Hz")
        cal = calibration_text(amap.calibration)
        if cal:
            add(s, "Calibration", cal)
        add(s, "Computing time", _f(amap.seconds), "s")
        for n in amap.notes:
            add(s, "Note", n)


def summary_rows(study: StudyResult, type_id: str | None = None, losses: IronLossResult | None = None,
                 torque_speed: TorqueSpeedResult | None = None, effmaps=None, mech: dict | None = None,
                 demag=None, machine: dict | None = None, profile_result=None) -> list[Row]:
    m = study.model
    rows: list[Row] = []
    add = lambda section, name, value, unit="": rows.append((section, name, value, unit))
    exc = m.excitation
    amps_mode = exc.get("mode", "turns_current") == "turns_current"
    unit_i = "A" if amps_mode else "A/mm²"
    psi_unit = "Wb/turn" if exc.get("mode", "turns_current") != "turns_current" else "Wb"

    s = "Model"
    if type_id:
        add(s, "Machine type", MACHINE_TYPES[type_id].name)
    add(s, "Slots / poles", f"{m.slots} / {2 * m.pole_pairs}")
    add(s, "Modelled section", m.symmetry.description)
    add(s, "Stack length", _f(m.depth_mm), "mm")
    offs = skew.offsets(m)
    if len(offs) >= 2:  # θ_sk from the slice angles θ_k = θ_sk·((k + ½)/N − ½) (catalog.skew_offsets)
        n_sk = len(offs)
        add(s, "Rotor step skew N_sk / θ_sk", f"{n_sk} / {_f((max(offs) - min(offs)) * n_sk / (n_sk - 1))}",
            "– / ° mech.")
        mid = skew.middle(list(offs))
        add(s, "Note", f"Rotor step skew: every result is the mean over the {n_sk} slices (each a 2D solution with the "
                       f"rotor turned by its slice angle); the field pictures show the middle slice "
                       f"({mid:+.3g}° mech.).")
        if warn := skew.skew_warning(m.slots, 2 * m.pole_pairs, offs):  # (also in the table, not only the GUI)
            add(s, "Caution", warn)
    add(s, "Rotor position", _f(m.rotor_angle_deg), "° mech.")
    if exc.get("mode", "turns_current") == "turns_current":
        add(s, "Phase current Î (single operating point)", _f(exc["current_peak"]), "A")
        if exc.get("current_limit"):
            add(s, "Maximum phase current Î_max (drive limit: maps)", _f(exc["current_limit"]), "A")
            if float(exc["current_peak"]) > float(exc["current_limit"]) * (1 + 1e-9):
                add(s, "Caution", f"The phase current Î = {exc['current_peak']:g} A is above the drive limit "
                                    f"Î_max = {exc['current_limit']:g} A (Operating Point › Drive Limits).")
        add(s, "Turns per coil / per slot", f"{_f(exc['turns_per_coil'])} / {_f(exc['turns_per_slot'])}")
        add(s, "Parallel paths a", f"{exc['parallel_paths']}")
        add(s, "Series turns per phase N_s", _f(exc["turns_per_phase"]))
    # the two current densities, named apart: the conductors (thermal criterion) and the coil side of the model
    cu = (machine or {}).get("copper") or {}
    k_cu, k_cu_f = float(cu.get("k_cu", 0.0) or 0.0), float(cu.get("k_cu_field", 0.0) or 0.0)
    if k_cu > 0:
        j_cu = float(exc["J_peak"]) / k_cu
        add(s, "Conductor current density Ĵ_Cu = Ĵ_coil / k_Cu (peak / rms)", f"{_f(j_cu)} / {_f(j_cu / math.sqrt(2))}",
            "A/mm²")
    add(s, "Coil-side current density Ĵ_coil (homogenised over the coil side, peak)", _f(exc["J_peak"]), "A/mm²")
    # γ (rotor frame, from the q-axis: the Operating Point input); φ (vs. phase A) follows from the rotor position
    gamma = (float(exc["phase_angle"]) - float(dq_angle(m, m.rotor_angle_deg)) - 90.0 + 180.0) % 360.0 - 180.0
    add(s, "Current angle γ (from the q-axis)", _f(gamma), "° el.")
    add(s, "Current phase angle φ (vs. phase A, at this rotor position)", _f(exc["phase_angle"]), "° el.")
    if exc.get("waveform"):  # the current waveform of the single operating point (torqueforge.waveform)
        from ..waveform import waveform_of

        wave = waveform_of(exc["waveform"])
        st = wave.stats()
        unit = "A" if exc.get("mode", "turns_current") == "turns_current" else "A/mm²"
        amp = float(exc["current_peak"] if unit == "A" else exc["J_peak"])
        add(s, "Current waveform (single operating point)", wave.describe())
        add(s, "Waveform: peak / rms / fundamental amplitude",
            f"{_f(st['peak'] * amp)} / {_f(st['rms'] * amp)} / {_f(st['fundamental'] * amp)}", unit)
        add(s, "Waveform: fundamental phase / THD",
            f"{_f(st['fundamental_angle'])}° el. / {_f(100 * st['thd'])} %")
        if st["zero_sequence"] > 1e-6:
            add(s, "Notice", f"The phase currents do not sum to zero (up to {_f(st['zero_sequence'] * amp)} {unit}): "
                             "a zero-sequence current that a star connection without neutral cannot carry.")
        add(s, "Note", "The waveform applies to the single position and the rotation (and their losses); the maps, "
                       "the current angle sweep and the demagnetisation check use sinusoidal currents.")
    if m.field_excitation:
        if m.field_excitation.get("mode") != "current_density":
            add(s, "Field current I_f / I_f,max (drive limit: maps)",
                f"{_f(m.field_excitation['value'])} / {_f(m.field_excitation.get('limit', m.field_excitation['value']))}",
                "A")
            lo = float(m.field_excitation.get("min_fraction", 0.0))
            if lo:  # the field current range of the maps
                f_max = float(m.field_excitation.get("limit", m.field_excitation["value"]))
                add(s, "Field current range of the maps I_f,min … I_f,max (drive limits)",
                    f"{_f(lo * f_max)} … {_f(f_max)}", "A")
            i_f, i_f_max = abs(float(m.field_excitation["value"])), m.field_excitation.get("limit")
            if i_f_max is not None and float(i_f_max) > 0 and i_f > float(i_f_max) * (1 + 1e-9):
                add(s, "Caution", f"The field current I_f = {i_f:g} A is above the field current limit I_f,max = "
                                    f"{float(i_f_max):g} A (Operating Point › Drive Limits): the maps end there, the "
                                    "operating point lies outside them.")
            elif i_f_max is not None and float(i_f_max) > 0:  # below I_f,min: outside the maps as well
                f_min = float(m.field_excitation.get("min_fraction", 0.0)) * float(i_f_max)
                if float(m.field_excitation["value"]) < f_min - 1e-9 * float(i_f_max):
                    add(s, "Caution", f"The field current I_f = {float(m.field_excitation['value']):g} A is below "
                                        f"the minimum field current I_f,min = {f_min:g} A (Operating Point › Drive "
                                        "Limits): the maps start there, the operating point lies outside them.")
        j_f = float(m.field_excitation["J"])
        if k_cu_f > 0:
            add(s, "Field conductor current density J_f,Cu = J_f,coil / k_Cu,f (DC)", _f(j_f / k_cu_f), "A/mm²")
        add(s, "Field coil-side current density J_f,coil (homogenised over the coil side, DC)", _f(j_f), "A/mm²")
        add(s, "Field ampere-turns per pole", _f(m.field_excitation["ampere_turns_per_pole"]), "A")
    add(s, "Total run time", _f(study.elapsed), "s")
    rows += machine_rows(study, machine)

    if study.static is not None:
        r = study.static
        s = "Single position"
        add(s, "Torque", _f(r.torque_nm), "Nm")
        split = gap_torque_split(r)
        if split is not None:
            add(s, "  of which through the inner / outer air gap (double rotor)", f"{_f(split[0])} / {_f(split[1])}",
                "Nm")
        for n, v in zip("ABC", r.flux_linkage, strict=True):
            add(s, f"Flux linkage ψ_{n}", _f(v), psi_unit)
        d, q = park(np.array([r.flux_linkage]), dq_angle(m, np.array([m.rotor_angle_deg])))
        add(s, "ψ_d / ψ_q", f"{_f(d[0])} / {_f(q[0])}", psi_unit)
        add(s, "Air-gap B_r (max)" + (" – inner air gap" if len(getattr(m, "ages", ()) or ()) > 1 else ""),
            _f(float(np.max(np.abs(r.gap_br)))), "T")
        add(s, "Mesh elements", str(r.n_elements))

    if study.rotation is not None:
        sw = study.rotation
        s = "Rotation"
        t = sw.torque
        dq = sw.dq()
        add(s, "Range / positions", f"{'1/6' if sw.span_el < 359 else 'full'} period / {len(t)}")
        add(s, "Mean torque", _f(t.mean()), "Nm")
        split = gap_torque_split(sw)
        if split is not None:
            add(s, "  of which through the inner / outer air gap (double rotor, mean)",
                f"{_f(split[0])} / {_f(split[1])}", "Nm")
        add(s, "Torque ripple (pk-pk)", _f(float(np.ptp(t))), "Nm")
        fe = m.field_excitation
        field_on = bool(fe) and float(fe.get("value", 0.0) or 0.0) != 0.0
        no_current = amps_mode and not float(exc.get("current_peak", 0.0)) and not field_on
        if no_current:  # magnets only (or no excitation): the mean torque is ≈ 0 and a ripple in % meaningless
            add(s, "Note", no_current_note(_has_magnets(m, type_id)))
        elif abs(t.mean()) > 0.01 * float(np.max(np.abs(t))):  # (a mean ≈ 0 gives no meaningful percentage)
            add(s, "Torque ripple (pk-pk / mean)", _f(100 * float(np.ptp(t)) / abs(t.mean())), "%")
        add(s, "Torque min / max", f"{_f(t.min())} / {_f(t.max())}", "Nm")
        t_vw = sw.virtual_work_torque()
        if t_vw is not None:
            add(s, "Mean torque, virtual work (Σ∮ i·dψ per period)", _f(t_vw), "Nm")
        t_loss = loss_torque(losses)
        if t_loss is not None:
            add(s, "Loss torque P_Fe+eddy / Ω (iron, magnets, sleeve, wedges)", _f(t_loss), "Nm")
            add(s, "Mean shaft torque (mean torque − loss torque)", _f(t.mean() - t_loss), "Nm")
        add(s, "ψ_d / ψ_q (mean)", f"{_f(dq['psi_d'].mean())} / {_f(dq['psi_q'].mean())}", psi_unit)
        add(s, "i_d / i_q", f"{_f(dq['i_d'].mean())} / {_f(dq['i_q'].mean())}", unit_i)
        _, e = sw.back_emf()
        _, line, e0 = sw.line_emf()
        e1, ell = harmonic_amplitude(e[:, 0]), harmonic_amplitude(line[:, 0])
        v_unit = "V/turn" if sw.base.flux_linkage_per_turn else "V"
        add(s, "Connection of the phase windings", dict(CONNECTIONS)[sw.connection])
        add(s, f"Induced voltage at {sw.speed_rpm:g} rpm, phase winding (fundamental, peak / rms)",
            f"{_f(e1)} / {_f(e1 / math.sqrt(2))}", v_unit)
        add(s, "Induced voltage, phase winding (peak of the waveform, with harmonics)",
            _f(float(np.max(np.abs(e[:, 0])))), v_unit)
        add(s, "Induced voltage, line-to-line (fundamental, peak / rms)", f"{_f(ell)} / {_f(ell / math.sqrt(2))}",
            v_unit)
        drive = (machine or {}).get("drive") or {}
        if drive.get("u_dc") and not sw.base.flux_linkage_per_turn:
            v_lim = phase_voltage_limit(drive["u_dc"], sw.connection)
            add(s, f"Voltage limit Û ({voltage_limit_label(sw.connection)}, phase winding peak, "
                   f"U_dc = {drive['u_dc']:g} V)", _f(v_lim), "V")
            if e1 > v_lim:
                add(s, "Caution", f"The induced voltage alone ({e1:.0f} V fundamental) exceeds the voltage limit "
                                    f"Û = {v_lim:.0f} V: the inverter cannot drive this operating point at "
                                    f"{sw.speed_rpm:g} rpm (the terminal voltage is higher still by R·I). Lower the "
                                    "speed, weaken the field (larger current angle γ) or reduce the turns.")
        if drive.get("n_max") and sw.speed_rpm > drive["n_max"] * (1 + 1e-9):
            add(s, "Caution", f"The speed {sw.speed_rpm:g} rpm is above the maximum speed n_max = "
                                f"{drive['n_max']:g} rpm (Operating Point › Drive Limits).")
        if sw.connection == "delta":
            e03 = harmonic_amplitude(3 * e0, 3)
            add(s, "Δ: loop voltage 3·v_0, 3rd harmonic (peak) – drives a circulating current", _f(e03), v_unit)

    oc = getattr(study, "open_circuit", None)
    if oc is not None:
        s = "Open circuit (no load)"
        t = oc.torque
        v_unit = "V/turn" if oc.base.flux_linkage_per_turn else "V"
        add(s, "Range / positions", f"{'1/6' if oc.span_el < 359 else 'full'} period / {len(t)}")
        magnets = _has_magnets(m, type_id)  # (a hybrid rotor: magnets and field winding)
        if oc.field_flux_linkage is not None and oc.model.field_excitation:
            fe = oc.model.field_excitation
            i_f = f"I_f = {_f(float(fe.get('value', 0.0)))} {fe.get('unit', '')}".rstrip()
            add(s, "Excitation", f"magnets and field current {i_f} (stator currents zero)" if magnets
                else f"field current only, {i_f} (stator currents zero)")
        else:
            add(s, "Excitation", "magnets only (stator currents zero)" if magnets
                else "none: no magnets, no field current (stator currents zero)")
        add(s, "Cogging torque (pk-pk)", _f(float(np.ptp(t))), "Nm")
        add(s, "Cogging torque min / max", f"{_f(t.min())} / {_f(t.max())}", "Nm")
        add(s, "Mean torque (should be ≈ 0)", _f(t.mean()), "Nm")
        _, psi = oc.flux_linkage_full_period()
        add(s, "No-load flux linkage ψ_0 (fundamental, peak)", _f(harmonic_amplitude(psi[:, 0])), psi_unit)
        _, e = oc.back_emf()
        _, line, e0 = oc.line_emf()
        e1, ell = harmonic_amplitude(e[:, 0]), harmonic_amplitude(line[:, 0])
        add(s, "Connection of the phase windings", dict(CONNECTIONS)[oc.connection])
        # the fundamental and the waveform itself: peak of the samples, true rms (Parseval: exact over one
        # period sampled without its end point)
        wave = lambda y: f"{_f(float(np.max(np.abs(y))))} / {_f(float(np.sqrt(np.mean(np.square(y)))))}"
        add(s, f"Back-EMF at {oc.speed_rpm:g} rpm, phase winding (fundamental, peak / rms)",
            f"{_f(e1)} / {_f(e1 / math.sqrt(2))}", v_unit)
        add(s, "Back-EMF, phase winding (waveform with harmonics, peak / true rms)", wave(e[:, 0]), v_unit)
        add(s, "Back-EMF, line-to-line (fundamental, peak / rms)", f"{_f(ell)} / {_f(ell / math.sqrt(2))}", v_unit)
        add(s, "Back-EMF, line-to-line (waveform with harmonics, peak / true rms)", wave(line[:, 0]), v_unit)
        if oc.speed_rpm > 0:
            add(s, "Back-EMF constant k_e (line-to-line rms per 1000 rpm)",
                _f(ell / math.sqrt(2) * 1000.0 / oc.speed_rpm), f"{v_unit}/krpm")
        h = emf_harmonics(e[:, 0])
        if len(h) > 1 and h[1] > 0:
            thd = math.sqrt(float(np.sum(h[2:] ** 2))) / h[1]
            add(s, "THD of the phase back-EMF", _f(100 * thd), "%")
            top = sorted(range(2, len(h)), key=lambda k: -h[k])[:3]
            add(s, "Largest harmonics (order: % of fundamental)",
                ", ".join(f"{k}: {100 * h[k] / h[1]:.1f}" for k in sorted(top)))
        if oc.connection == "delta":
            add(s, "Δ: loop voltage 3·v_0, 3rd harmonic (peak) – drives a circulating current",
                _f(harmonic_amplitude(3 * e0, 3)), v_unit)
        if oc.span_el < 359:
            add(s, "Note", "1/6 period: the waveforms are reconstructed by symmetry – a full period gives the "
                           "exact back-EMF harmonics.")

    if losses is not None:
        s = "Losses (full rotation)"
        pm = getattr(losses, "magnets", None)
        add(s, "Speed / frequency", f"{losses.speed_rpm:g} / {_f(losses.frequency_hz)}", "rpm / Hz")
        sl = getattr(losses, "sleeve", None)
        wd = getattr(losses, "wedges", None)
        cu_s, cu_r = getattr(losses, "copper_stator", None), getattr(losses, "copper_rotor", None)
        cu = cu_s is not None or cu_r is not None
        fw = getattr(losses, "mechanical", None)
        if cu or pm is not None or sl is not None or wd is not None or fw is not None:
            parts = " + ".join((["copper"] if cu else []) + ["iron"] + (["magnets"] if pm is not None else [])
                               + (["sleeve"] if sl is not None else []) + (["wedges"] if wd is not None else [])
                               + (["friction, windage"] if fw is not None else []))
            add(s, f"Total losses {parts}", _f(losses.copper_total + losses.total + losses.magnet_total
                                               + losses.sleeve_total + losses.wedge_total + (fw or 0.0)), "W")
        if cu:
            add(s, HEADING + "Copper", "")
            if cu_s is not None and cu_r is not None:
                add(s, "Total copper loss", _f(losses.copper_total), "W")
            cu_ac = getattr(losses, "copper_ac", None)
            if cu_s is not None and cu_ac is not None:  # the AC winding losses ran (resolved conductors)
                add(s, "Stator copper loss (DC + AC)", _f(cu_s), "W")
                add(s, "  DC (resistance estimate, end windings included)", _f(cu_s - cu_ac), "W")
                add(s, f"  AC excess of the active part ({_ac_short(losses.copper_ac_method)})", _f(cu_ac), "W")
                circ = getattr(losses, "copper_ac_circulating", None)
                if circ is not None:
                    add(s, "    eddy currents in the conductors (skin, proximity)", _f(cu_ac - circ), "W")
                    add(s, "    circulating currents (strands in a bundle, parallel paths)", _f(circ), "W")
            elif cu_s is not None:
                add(s, "Stator copper loss (DC)", _f(cu_s), "W")
            if cu_r is not None:
                add(s, "Rotor copper loss (field winding, DC)", _f(cu_r), "W")
        add(s, HEADING + "Iron", "")
        add(s, "Total iron loss", _f(losses.total), "W")
        add(s, "Iron-loss evaluation", {"rainflow": "time domain, minor loops by rainflow",
                                        "lavers": "time domain, Lavers minor-loop correction"}.get(
            getattr(losses, "method", "harmonic"), "harmonic superposition"))
        for k, v in losses.regions.items():
            add(s, f"  {k}", _f(v), "W")
        for k, v in losses.components.items():
            add(s, f"  {k}", _f(v), "W")
        add(s, "Iron mass stator / rotor", f"{_f(losses.masses['Stator'])} / {_f(losses.masses['Rotor'])}", "kg")
        if pm is not None:
            d = pm.data
            add(s, HEADING + "Magnets", "")
            add(s, "Magnet eddy-current losses", _f(pm.total), "W")
            add(s, "  without end correction (2D, infinitely long segments)", _f(pm.total_2d), "W")
            add(s, "  per magnet (highest)", _f(float(np.max(pm.per_magnet))), "W")
            add(s, "  mean loss density", _f(pm.mean_density / 1e3), "kW/m³")
            add(s, "Magnets (whole machine) / volume", f"{pm.magnets} / {_f(pm.volume_m3 * 1e6)}", "– / cm³")
            add(s, "Conductivity σ (× k_PM)", f"{_f(d.conductivity_ms_m)}"
                + (f" × {d.factor:g}" if d.factor != 1 else ""), "MS/m")
            add(s, "Segments across the width × along the stack", f"{d.nc} × {d.segments_axial}")
            add(s, "Segment width b / length l", f"{_f(float(np.max(pm.segment_width_mm)))} / "
                                                  f"{_f(pm.segment_length_mm)}", "mm")
            k = np.asarray(pm.k_axial)
            add(s, "End correction k_ax", _f(float(k.min())) if np.ptp(k) < 1e-3
                else f"{_f(float(k.min()))} … {_f(float(k.max()))}")
            if pm.dominant_order:
                add(s, "Dominant harmonic: order / frequency / skin depth δ",
                    f"{pm.dominant_order} / {_f(pm.dominant_order * pm.frequency_hz)} / {_f(pm.skin_depth_mm)}",
                    "– / Hz / mm")
                add(s, "  width of its eddy-current loops (valid while ≲ δ)", _f(pm.current_scale_mm), "mm")
        if sl is not None:
            add(s, HEADING + "Sleeve", "")
            add(s, f"Sleeve eddy-current losses ({sl.data.label})", _f(sl.total), "W")
            add(s, "  without end correction (2D)", _f(sl.total_2d), "W")
            add(s, "  conductivity σ (× k_SL) / thickness / mean radius",
                f"{_f(sl.data.conductivity_ms_m)}" + (f" × {sl.data.factor:g}" if sl.data.factor != 1 else "")
                + f" / {_f(sl.thickness_mm)} / {_f(sl.radius_mm)}", "MS/m / mm / mm")
            if sl.volume_m3 > 0:
                add(s, "  mean loss density", _f(sl.total / sl.volume_m3 / 1e3), "kW/m³")
            if sl.dominant_order:  # (fractional Q/p: the strongest window bin of one period, not a line)
                what = ("strongest bin of one period (rotor field not periodic)"
                        if int(getattr(sl, "rotor_period", 1) or 1) > 1 else "dominant harmonic")
                add(s, f"  {what}: order / skin depth δ / field reaction μ₀σωt/α",
                    f"{sl.dominant_order} / {_f(sl.skin_depth_mm)} / {_f(sl.shielding)}", "– / mm / –")
        if wd is not None:
            d = wd.data
            add(s, HEADING + "Wedges", "")
            add(s, f"Wedge eddy-current losses ({d.label})", _f(wd.total), "W")
            add(s, "  without end correction (2D)", _f(wd.total_2d), "W")
            add(s, "  per wedge (highest) / wedges (whole machine)",
                f"{_f(float(np.max(wd.per_magnet)))} / {wd.magnets}", "W / –")
            add(s, "  conductivity σ (× k_WD)", f"{_f(d.conductivity_ms_m)}"
                + (f" × {d.factor:g}" if d.factor != 1 else ""), "MS/m")
            if wd.volume_m3 > 0:
                add(s, "  mean loss density", _f(wd.mean_density / 1e3), "kW/m³")
            if wd.dominant_order:
                add(s, "  dominant harmonic: order / skin depth δ", f"{wd.dominant_order} / {_f(wd.skin_depth_mm)}",
                    "– / mm")
        if fw is not None:
            add(s, HEADING + "Mechanical", "")
            add(s, "Mechanical losses (friction, windage)", _f(fw), "W")
            for k, v in (getattr(losses, "mechanical_parts", None) or {}).items():
                if len(losses.mechanical_parts) > 1:
                    add(s, f"  {k}", _f(v), "W")
            add(s, "  model", getattr(losses, "mechanical_model", "") or "–")
        for w in (losses.warnings + (pm.warnings if pm is not None else []) + (sl.warnings if sl is not None else [])
                  + (wd.warnings if wd is not None else [])):
            add(s, "Note", w)

    _ac_rows(add, study, losses)

    fm = study.fluxmap
    if fm is not None:
        s = "Flux maps"
        u = fm.current_unit
        add(s, "Rotor position", _f(fm.rotor_angle_mech), "° mech.")
        add(s, "Grid", fm.grid_description())
        add(s, FEMM_TIME, _f(fm.solve_seconds), "s")
        if getattr(fm, "maps", None) is not None:  # EESM: field current levels, details at the highest
            c = fm.field_curves()
            fu = fm.field_unit
            for k, f in enumerate(c["i_f"]):
                add(s, f"i_f = {_f(f)} {fu}: no-load flux ψ_d0", _f(c["psi_d0"][k]), psi_unit)
                add(s, f"i_f = {_f(f)} {fu}: MTPA torque at Î_max (γ = {_f(c['gamma'][k])}°)", _f(c["torque"][k]), "Nm")
            top = fm.top
            highest = top is fm.maps[-1]
            fm = top
            s = (f"Flux maps at i_f = {_f(fm.field_current)} {fu} "
                 + ("(maximum)" if highest else "(strongest excitation)"))
        add(s, "No-load flux ψ_d0 (magnets / field)", _f(fm.psi_d0), psi_unit)
        add(s, "Cogging torque at this position", _f(fm.torque0), "Nm")
        for frac in (0.25, 0.5, 0.75, 1.0):
            r = fm.mtpa_at(frac * fm.i_rated)
            lv = f"Î = {_f(r['current'])} {u}"
            add(s, f"{lv}: MTPA angle γ", _f(r["gamma"]), "° el.")
            add(s, f"{lv}: MTPA torque", _f(r["torque"]), "Nm")
            add(s, f"{lv}: torque per peak current T / Î at MTPA", _f(r["kt"]), f"Nm/{u}")
            add(s, f"{lv}: L_d / L_q at MTPA", f"{_f(r['L_d'] * 1e3)} / {_f(r['L_q'] * 1e3)}", "mH")
            if not (math.isnan(r["L_d"]) or math.isnan(r["L_q"])) and r["L_d"] > 0:
                add(s, f"{lv}: saliency L_q/L_d", _f(r["L_q"] / r["L_d"]))
            add(s, f"{lv}: power factor at MTPA (R = 0)", _f(r["power_factor"]))
        add(s, "Characteristic current ψ_d0/L_d", _f(fm.characteristic_current()), u)

    sw = study.angle_sweep
    if sw is not None:
        s = "Current angle sweep at Î_max (torque–speed, fast)"
        u = sw.current_unit
        r = sw.mtpa_at()
        add(s, "Rotor position", _f(sw.rotor_angle_mech), "° mech.")
        add(s, "Angles γ", f"{len(sw.gammas)} ({_f(sw.gammas.min())} … {_f(sw.gammas.max())}) + no load", "° el.")
        add(s, FEMM_TIME, _f(sw.solve_seconds), "s")
        add(s, "No-load flux ψ_d0 (magnets / field)", _f(sw.psi_d0), psi_unit)
        add(s, "Cogging torque at this position", _f(sw.torque0), "Nm")
        add(s, f"Î_max = {_f(sw.i_rated)} {u}: MTPA angle γ", _f(r["gamma"]), "° el.")
        add(s, "MTPA torque", _f(r["torque"]), "Nm")
        add(s, "Torque per peak current T / Î at MTPA", _f(r["kt"]), f"Nm/{u}")
        add(s, "L_d / L_q at MTPA", f"{_f(r['L_d'] * 1e3)} / {_f(r['L_q'] * 1e3)}", "mH")
        add(s, "Power factor at MTPA (R = 0)", _f(r["power_factor"]))
        levels = getattr(sw, "field_levels", None)
        if levels is not None:  # one sweep per field level; the rows above at the strongest excitation
            add(s, "Field current of the rows above (strongest excitation)", _f(sw.field_current), sw.field_unit)
            add(s, "Field levels swept (I_f,min … I_f,max)",
                ", ".join(_f(f) for f in levels.i_f), levels.field_unit)
            for f, m2 in zip(levels.i_f, levels.maps, strict=True):
                add(s, f"i_f = {_f(f)} {levels.field_unit}: no-load flux ψ_d0", _f(m2.psi_d0), psi_unit)
        elif sw.field_current is not None:
            add(s, "Field current (maximum)", _f(sw.field_current), sw.field_unit)

    if torque_speed is not None:
        ts = torque_speed
        s = "Torque–speed estimate"
        add(s, "Method", ts.method)
        add(s, f"Voltage limit ({voltage_limit_label(ts.connection)}, phase winding peak, "
               f"{ts.connection})", _f(ts.v_max), "V")
        add(s, "Current limit Î_max (phase winding) / line current", f"{_f(ts.i_max)} / "
               f"{_f(ts.i_max * line_current_factor(ts.connection))}", "A")
        add(s, "Phase resistance", _f(ts.r_phase), "Ω")
        n_end = float(np.nanmax(ts.speed_rpm)) if len(ts.speed_rpm) else math.nan  # the end of the range: n_max
        beyond = math.isfinite(ts.base_speed) and ts.base_speed > n_end * (1 + 1e-9)
        out = " (above n_max: not reached)" if beyond else ""
        add(s, f"Base speed{out}", _f(ts.base_speed), "rpm")
        add(s, "Torque below base speed", _f(ts.base_torque), "Nm")
        add(s, f"Power at base speed{out}", _f(ts.base_torque * ts.base_speed * math.pi / 30 / 1e3), "kW")
        if beyond:
            add(s, "Note", f"The base speed {ts.base_speed:.0f} rpm lies above n_max = {n_end:.0f} rpm: the machine "
                           f"holds the torque at Î_max up to n_max – the power at base speed is not reached; the maximum "
                           "power below is that within the speed range.")
        add(s, "Maximum power (within the speed range)" if beyond else "Maximum power", _f(ts.max_power / 1e3), "kW")
        add(s, "Speed at maximum power", _f(ts.speed_at_max_power), "rpm")
        top = ts.max_speed >= n_end * (1 - 1e-9) if math.isfinite(n_end) else False
        add(s, "Highest speed with torque > 0" + (" (= n_max, the end of the range)" if top else ""),
            _f(ts.max_speed), "rpm")
        if ts.field_current is not None and ts.max_speed > 0:
            at = lambda n: float(np.interp(n, ts.speed_rpm, ts.field_current))
            add(s, "Field current at base speed", _f(at(ts.base_speed)), ts.field_unit)
            add(s, "Field current at the highest speed", _f(at(ts.max_speed)), ts.field_unit)
        for n in ts.notes:
            add(s, "Note", n)

    lm = study.lossmap
    if lm is not None:
        s = "Loss maps (efficiency map basis)"
        add(s, "Grid", lm.label)
        n_lev = len(lm.i_f) if lm.has_field else 1
        # the positions actually solved (a half-wave symmetric machine: the first half of the period, the rest by
        # symmetry) and every skew slice
        steps = getattr(lm, "torque_steps", None)
        solved = int(steps.shape[-1]) if steps is not None and np.ndim(steps) == 4 else lm.positions
        n_sk = max(1, len(skew.offsets(lm.model)))
        add(s, "FEMM solutions" + (f" ({solved} of {lm.positions} positions per period solved, the rest by symmetry)"
                                   if solved < lm.positions else ""), f"{lm.points * n_lev * solved * n_sk}")
        add(s, FEMM_TIME, _f(lm.solve_seconds), "s")
        if lm.has_field and n_lev > 1:
            add(s, "Field levels i_f", f"{lm.i_f.min():.4g} … {lm.i_f.max():.4g}", lm.field_unit)
        alphas = lm.alpha if isinstance(lm.alpha, tuple) else (lm.alpha, lm.alpha)
        # the highest current of the map: Î_max (the drive limit) unless the map was made with another range
        top_i = float(lm.currents[-1])
        top = ("Î_max" if abs(top_i - float(lm.i_rated)) <= 1e-9 * max(abs(float(lm.i_rated)), 1e-12)
               else f"Î = {_f(top_i)} {lm.current_unit}")
        add(s, "Hysteresis exponent α stator / rotor (fixed by the run)", f"{_f(alphas[0])} / {_f(alphas[1])}")
        add(s, "Iron-loss evaluation (fixed by the run)", {
            "rainflow": "time domain, minor loops by rainflow",
            "lavers": f"time domain, Lavers correction k_L = {getattr(alphas[0], 'lavers_k', 0.65):g}"}.get(
            getattr(alphas[0], "method", "harmonic"), "harmonic superposition"))
        any_map = next(iter((effmaps or {}).values()), None)
        fw_model = getattr(any_map, "friction", None) if any_map is not None else None
        if fw_model is not None:
            add(s, "Mechanical losses (friction, windage)", fw_model.describe())
            top_n = float(any_map.speed_rpm[-1])
            add(s, f"  at {_f(top_n)} rpm", _f(float(fw_model.power(top_n))), "W")
        if any_map is not None and any_map.material is not None:
            g0 = int(np.argmin(np.abs(lm.gammas)))  # γ = 0 (or the closest angle)
            p_nl = lm.iron_losses(1000.0, any_map.material)[-1, 0, g0].sum(axis=0)
            p_fl = lm.iron_losses(1000.0, any_map.material)[-1, -1, g0].sum(axis=0)
            for name, p in (("No load", p_nl), (f"{top}, γ = 0", p_fl)):
                add(s, f"{name}: iron loss at 1000 rpm (hyst. / eddy / excess)",
                    f"{_f(p[0])} / {_f(p[1])} / {_f(p[2])}", "W")
            if getattr(any_map, "magnet", None) is not None and lm.has_magnets:
                p_pm = lm.magnet_losses(1000.0, any_map.magnet)
                add(s, f"Magnet loss at 1000 rpm: no load / {top}, γ = 0",
                    f"{_f(float(p_pm[-1, 0, g0]))} / {_f(float(p_pm[-1, -1, g0]))}", "W")
            if getattr(any_map, "sleeve", None) is not None and lm.has_sleeve:
                p_sl = lm.sleeve_losses(1000.0, any_map.sleeve)
                add(s, f"Sleeve loss at 1000 rpm: no load / {top}, γ = 0",
                    f"{_f(float(p_sl[-1, 0, g0]))} / {_f(float(p_sl[-1, -1, g0]))}", "W")
            if getattr(any_map, "wedge", None) is not None and lm.has_wedges:
                p_wd = lm.wedge_losses(1000.0, any_map.wedge)
                add(s, f"Wedge loss at 1000 rpm: no load / {top}, γ = 0",
                    f"{_f(float(p_wd[-1, 0, g0]))} / {_f(float(p_wd[-1, -1, g0]))}", "W")
        g0 = int(np.argmin(np.abs(lm.gammas)))
        add(s, "Current angles γ", f"{_f(lm.gammas.min())} … {_f(lm.gammas.max())}", "° el.")
        add(s, f"Mean torque at {top}, γ = 0 (over the period)", _f(float(lm.torque[-1, -1, g0])), "Nm")
        add(s, f"Torque ripple at {top}, γ = 0 (peak-to-peak)", _f(float(lm.torque_ripple[-1, -1, g0])), "Nm")

    for em in (effmaps or {}).values():
        s = f"Efficiency map – {em.label}"
        v, n, tq = em.peak("eta")
        add(s, "Peak efficiency", _f(v), "%")
        add(s, "  at speed / torque", f"{_f(n)} / {_f(tq)}", "rpm / Nm")
        add(s, "Maximum torque (lowest speed)", _f(float(em.envelope[0])), "Nm")
        p_max, n_p, _ = em.peak("p_mech")
        add(s, "Maximum power", _f(p_max), "kW")
        add(s, "  at speed", _f(n_p), "rpm")
        add(s, "Phase resistance R_s", _f(em.r_phase * 1e3), "mΩ")
        if em.has_field:
            add(s, "Field copper loss coefficient (P_f = c·i_f²)", f"{em.field_coefficient:.4g}",
                f"W/{em.field_unit}²")
        add(s, f"Voltage limit ({voltage_limit_label(em.connection)}, phase winding peak, "
               f"{em.connection})", _f(em.v_max), "V")
        add(s, "Current limit Î_max (phase winding) / line current", f"{_f(em.i_max)} / "
               f"{_f(em.i_max * line_current_factor(em.connection))}", "A")
        gm = getattr(em, "generator_map", None)
        if gm is not None:  # the generator part (solved generator points)
            v, n, tq = gm.peak("eta")
            add(s, "Generator: peak efficiency", _f(v), "%")
            add(s, "  at speed / braking torque", f"{_f(n)} / {_f(tq)}", "rpm / Nm")
            add(s, "Generator: maximum braking torque (lowest speed)", _f(float(gm.envelope[0])), "Nm")
        for note in em.notes:
            add(s, "Note", note)
    if profile_result is not None:
        rows += profile_rows(profile_result)
    from .demag import demag_results

    res, _critical = demag_results(study)  # (the critical current: the cases and the solutions along them)
    if res is not None and demag is not None:
        s = "Demagnetisation check"
        d = demag.data
        u = res.current_unit
        add(s, "Magnet grade", d.label)
        add(s, "Magnet temperature (solutions) / max. working temperature",
            f"{_f(res.temp)} / {_f(d.tw_max)}", "°C")
        add(s, "H_cJ at 20 °C / at the magnet temperature", f"{_f(d.hcj20 / 1e3)} / {_f(d.hcj(res.temp) / 1e3)}",
            "kA/m")
        add(s, f"Knee field H_k = {d.knee:g}·H_cJ", _f(demag.hk / 1e3), "kA/m")
        # with a step skew the angles of every slice follow each other: positions per slice × slices
        n_sk = int(getattr(res, "skew_slices", 0) or max(1, len(skew.offsets(m))))
        n_pos = len(res.rotor_angles) // n_sk if n_sk > 1 and len(res.rotor_angles) % n_sk == 0 else None
        if n_pos is not None:
            add(s, "Rotor positions (over one slot pitch) × skew slices", f"{n_pos} × {n_sk}")
        else:
            add(s, "Rotor positions (over one slot pitch)", f"{len(res.rotor_angles)}")
        add(s, "Drive current limit Î_max (reference of the cases)", _f(res.i_rated), u)
        if getattr(res, "field_current", None) is not None:  # HESM: the more demagnetising end of −I_f,max … I_f,max
            add(s, "Field current of every case (the more demagnetising end of ±I_f,max)", _f(res.field_current),
                res.field_unit)
            for f, h in sorted((getattr(res, "field_screen", None) or {}).items()):
                add(s, f"i_f = {_f(f)} {res.field_unit}: H_∥ at the tolerated volume share (screening)",
                    _f(h / 1e3), "kA/m")
            psi_unit = "Wb/turn" if res.current_unit != "A" else "Wb"
            for f, psi in sorted((getattr(res, "field_noload_psi", None) or {}).items()):
                add(s, f"i_f = {_f(f)} {res.field_unit}: no-load flux ψ_d (mean over the positions)", _f(psi), psi_unit)
        sc = res.short_circuit
        if sc is not None:
            add(s, "Short circuit: method", sc.label)
            if sc.method != "manual":  # the manual peak takes no speed, resistance or operating point
                basis = {"fluxmap": "flux maps", "angle_sweep": "current angle sweep of the results",
                         "own_sweep": "current angle sweep of the check"}.get(getattr(res, "sc_basis", ""), "")
                if basis:
                    add(s, "Short circuit: flux data of the operating point and the base speed", basis)
                add(s, "Short circuit: speed / R_s", f"{_f(sc.speed_rpm)} / {_f(sc.r_phase * 1e3)}", "rpm / mΩ")
                add(s, "Short circuit: before the fault i_d / i_q", f"{_f(sc.i_d0)} / {_f(sc.i_q0)}", u)
            add(s, "Short circuit: peak i_d / i_q (most demagnetising)", f"{_f(sc.peak_id)} / {_f(sc.peak_iq)}", u)
            if sc.method != "manual":
                # (the mean of the last quarter of the simulated time – steady only once the transient decayed)
                add(s, "Short circuit: largest |i| / mean i_d of the last quarter of the simulated time",
                    f"{_f(sc.peak_abs)} / {_f(sc.steady_id)}", u)
                t_sc = np.asarray(getattr(sc, "t", None) if getattr(sc, "t", None) is not None else (), dtype=float)
                i_d_sc = np.asarray(getattr(sc, "i_d", None) if getattr(sc, "i_d", None) is not None else (),
                                    dtype=float)
                if len(t_sc) > 4 and len(i_d_sc) == len(t_sc):
                    tail = i_d_sc[int(0.75 * len(t_sc)):]
                    if np.ptp(tail) > 0.05 * max(abs(float(np.mean(tail))), 1e-12):
                        add(s, "Note", f"Short circuit: after {1e3 * float(t_sc[-1]):.3g} ms simulated the current "
                                       f"still oscillates (i_d {_f(float(tail.min()))} … {_f(float(tail.max()))} {u} in "
                                       "the last quarter): the mean i_d there is not the steady short-circuit "
                                       "current yet.")
            if getattr(sc, "solutions", 0):
                add(s, "Short circuit: FEMM solutions at the peak (re-solved)", f"{sc.solutions}")
            for n in sc.notes:
                add(s, "Note", n)
        for c in demag.cases:
            add(s, f"{c.label}: i_d / i_q", f"{_f(c.i_d)} / {_f(c.i_q)}", u)
            add(s, f"{c.label}: minimum margin H_∥ + H_k", _f(c.min_margin / 1e3), "kA/m")
            add(s, f"{c.label}: demagnetised magnet volume (tolerated {_f(100 * c.tolerance)} %)",
                _f(100 * c.demag_share), "%")
            add(s, f"{c.label}: result", "safe" if c.safe else "DEMAGNETISED")
        dmap = getattr(study, "demag_map", None)
        if dmap is not None and demag.map_share is not None:
            share = demag.map_share
            inside = dmap.currents <= dmap.i_rated * (1 + 1e-9)
            add(s, "d-q map: current range / grid", f"0 … {_f(float(dmap.currents.max()))} {u}, "
                f"{len(dmap.currents)} × {len(dmap.gammas)} (γ = {_f(float(dmap.gammas.min()))} … "
                f"{_f(float(dmap.gammas.max()))}°)")
            add(s, "d-q map: largest demagnetised share within |i| ≤ Î_max / in the map",
                f"{_f(100 * float(share[inside].max()))} / {_f(100 * float(share.max()))}", "%")
            j = int(np.argmin(np.abs(dmap.gammas - 90.0)))
            add(s, f"d-q map: critical current at γ = {_f(float(dmap.gammas[j]))}° (> {_f(100 * demag.tolerance)} %)",
                _f(float(demag.map_critical[j])), u)
        scm = getattr(study, "demag_scmap", None)
        if scm is not None and demag.sc_share is not None:
            share = demag.sc_share
            k = int(np.argmax(share))
            add(s, "Short-circuit map: points / strategy / model", f"{len(share)} / {scm.strategy} / {scm.method}")
            add(s, "Short-circuit map: worst point (speed / torque → share)",
                f"{_f(float(scm.speed[k]))} rpm / {_f(float(scm.torque[k]))} Nm → {_f(100 * float(share[k]))} %")
            add(s, "Short-circuit map: its peak current i_d / i_q",
                f"{_f(float(scm.peak_id[k]))} / {_f(float(scm.peak_iq[k]))}", u)
            add(s, f"Short-circuit map: points above {_f(100 * demag.tolerance)} %",
                f"{int((share > demag.tolerance).sum())} of {len(share)}")
            for n in scm.notes:
                add(s, "Note", n)
        crit_notes = list(getattr(demag, "crit_notes", None) or [])
        for n in res.notes + [n for n in demag.notes if n not in crit_notes]:
            add(s, "Note", n)
        add(s, "Note", "Linear magnets: the check finds the onset of irreversible demagnetisation (H_∥ < −H_k) at the "
                       "solved load cases (single current points)"
                       + (" – the critical current is the analysis 'Critical current' (Analyses tab)."
                          if not getattr(demag, "critical", _critical) else "."))
        if getattr(demag, "critical", _critical):
            rows += critical_current_rows(demag, res)

    mr = study.mechanics
    if mr is not None and mech is not None:
        from .mechanics import REGION_LABELS, SHAFT_JOINTS, STRESS_NOTE, mech_alerts

        s = "Mechanics – centrifugal load" + (f" ({mr.label})" if getattr(mr, "label", "") else "")
        n_ev = mech["speed_rpm"]
        alerts = mech["alerts"] if "alerts" in mech else mech_alerts(mech)
        for a in alerts:  # failed checks first: safety factor < 1, joints that open below the speed
            add(s, "Caution", a)
        add(s, "Evaluation speed (overspeed × n_max)", _f(n_ev), "rpm")
        add(s, "Model", f"{mr.sector_deg:g}° sector, cyclic symmetry, {len(mr.tri)} elements (h = {mr.h:g} mm)")
        joint = getattr(mr, "shaft_joint", "bonded")
        if not mr.outer:
            add(s, "Shaft–hub joint", "No shaft – non-magnetic ('Air'), free bore" if joint == "none"
                else SHAFT_JOINTS.get(joint, joint))
        for reg, d in mech["regions"].items():
            add(s, f"Max. von Mises – {REGION_LABELS[reg]}", _f(d["max"] / 1e6), "MPa")
            if reg == "iron":
                add(s, "  at radius", _f(d["radius"]), "mm")
        sh = mech.get("shaft")
        open_at = sh.get("liftoff_local", math.inf) if sh is not None and sh["joint"] == "press" else math.inf
        beyond = lambda n: " (above the lift-off of the press fit: not valid)" if math.isfinite(n) and n > open_at \
            else ""
        add(s, "Lamination: yield strength", _f(mech["yield"] / 1e6), "MPa")
        add(s, "Lamination: safety factor (yield / max. stress)", _f(mech["safety"]))
        add(s, "Lamination: speed at which it yields", _f(mech["yield_speed"]) + beyond(mech["yield_speed"]), "rpm")
        sl = mech.get("sleeve")
        if sl is not None:
            kind = "hoop" if sl["composite"] else "von Mises"
            add(s, "Sleeve, bonded model: hoop stress / von Mises (max)",
                f"{_f(sl['hoop_max'] / 1e6)} / {_f(sl['vm_max'] / 1e6)}", "MPa")
            if "retention_hoop" in sl:
                add(s, "Sleeve holding the magnets alone (adhesive without tension; ring): hoop / von Mises at its bore",
                    f"{_f(sl['retention_hoop'] / 1e6)} / {_f(sl['retention_vm'] / 1e6)}", "MPa")
                add(s, "  magnet pressure on the sleeve (mean)", _f(sl["retention_pressure"] / 1e6), "MPa")
                add(s, "Sleeve: safety factor / failure speed – bonded model / magnets held by the sleeve alone",
                    f"{_f(sl['fe_safety'])} / {_f(sl['fe_failure_speed'])} rpm – {_f(sl['retention_safety'])} / "
                    f"{_f(sl['retention_failure_speed'])} rpm")
            gov = {"retention": "magnets held by the sleeve alone", "bonded model": "bonded model"}.get(
                sl.get("governing", ""), "bonded model")
            add(s, f"Sleeve: safety factor ({kind} vs. strength {_f(sl['strength'] / 1e6)} MPa; governing: {gov})",
                _f(sl["safety"]))
            add(s, "Sleeve: speed at which it reaches its strength (governing)", _f(sl["failure_speed"]), "rpm")
            if "p_mean" in sl:
                add(s, "Sleeve: interference δ (radial)", _f(mr.interference * 1e3) if mr.interference else "0", "µm")
                add(s, "Sleeve contact pressure at standstill (mean / min; + pressed, − pulled: the joint opens)",
                    f"{_f(sl['p0_mean'] / 1e6)} / {_f(sl['p0_min'] / 1e6)}", "MPa")
                add(s, "Sleeve contact pressure at this speed (mean / min)",
                    f"{_f(sl['p_mean'] / 1e6)} / {_f(sl['p_min'] / 1e6)}", "MPa")
                add(s, "Sleeve lift-off speed (mean contact pressure = 0 / first local)",
                    f"{_f(sl['liftoff_speed'])} / {_f(sl['liftoff_local'])}", "rpm")
                if sl["liftoff_local"] < n_ev <= sl["liftoff_speed"]:
                    add(s, "Note", "The sleeve's contact pressure is negative locally at the evaluation speed: the "
                                   "joint opens there and the bonded model is not exact at those spots."
                        + (" The strength check includes the magnets held by the sleeve alone." if "retention_hoop" in sl
                           else ""))
        wd = mech.get("wedge")
        if wd is not None:
            from .wedge import STRENGTH_LABELS

            add(s, f"Wedges ({wd['name']}): max. von Mises / {STRENGTH_LABELS.get(wd['kind'], 'strength')}",
                f"{_f(wd['max'] / 1e6)} / {_f(wd['strength'] / 1e6)}", "MPa")
            add(s, "Wedges: safety factor / speed at which they reach their strength",
                f"{_f(wd['safety'])} / {_f(wd['failure_speed'])}", "– / rpm")
        if sh is not None:
            add(s, "Shaft: max. von Mises / yield strength", f"{_f(sh['max'] / 1e6)} / {_f(sh['strength'] / 1e6)}",
                "MPa")
            add(s, "Shaft: safety factor / speed at which it yields",
                f"{_f(sh['safety'])} / {_f(sh['failure_speed'])}{beyond(sh['failure_speed'])}", "– / rpm")
            if "p_mean" in sh:
                if sh["joint"] == "press":
                    add(s, "Shaft press fit: interference δ (radial)", _f(sh["interference"] * 1e3), "µm")
                add(s, "Shaft joint pressure at standstill (mean / min; + pressed, − tension in the joint)",
                    f"{_f(sh['p0_mean'] / 1e6)} / {_f(sh['p0_min'] / 1e6)}", "MPa")
                add(s, "Shaft joint pressure at this speed (mean / min)",
                    f"{_f(sh['p_mean'] / 1e6)} / {_f(sh['p_min'] / 1e6)}", "MPa")
                if sh["joint"] == "press":
                    add(s, "Shaft press fit: lift-off speed (mean / first local)",
                        f"{_f(sh['liftoff_speed'])} / {_f(sh['liftoff_local'])}", "rpm")
        add(s, "Radial growth of the rotor surface (max / mean)",
            f"{_f(mech['growth_max'] * 1e3)} / {_f(mech['growth_mean'] * 1e3)}", "µm")
        add(s, "  in % of the mechanical air gap (rotor surface to stator"
            + ("; outer rotor: growth widens the gap)" if getattr(mr, "outer", False) else ")"),
            _f(mech["growth_gap_pct"]), "%")
        masses = getattr(mr, "mass_by_region", None) or {}
        add(s, "Rotor mass of the mechanical model (stack length)", _f(mr.mass_kg_per_m * m.depth_mm * 1e-3), "kg")
        if masses:
            add(s, "  of which", ", ".join(f"{REGION_LABELS.get(k, k).lower()} {_f(v * m.depth_mm * 1e-3)} kg"
                                          for k, v in masses.items()))
        add(s, "Note", "The mechanical rotor mass counts the lamination without its stacking factor and includes the "
                       "shaft (if modelled) and the sleeve – it differs from the mass table of the machine.")
        for w in mr.warnings:
            add(s, "Note" if w == STRESS_NOTE else "Warning", w)
        for w in getattr(mr, "notes", None) or ():
            add(s, "Note", w)
        add(s, "Note", "2D plane stress, linear elastic; parts bonded where they touch (shaft: see the joint); "
                       "stresses ∝ n² plus the pre-stress of interference fits; no temperature (thermal expansion) in "
                       "the mechanics. Sharp corners give mesh-dependent peaks – refine the mechanical mesh to check "
                       "them.")
    return drop_empty_headings(rows)


def _b_period_rows(sw) -> list:
    """Rows of the per-element mean and largest |B| over one electrical period (empty without a full-period
    rotation): element, FEMM group, region (stator teeth / stator yoke / rotor iron / other), centroid of the
    unrotated mesh, area – what the iron utilisation is evaluated from."""
    from .losses import iron_regions

    stats = None if sw is None else sw.b_period_stats()
    base = None if sw is None else sw.base
    if stats is None or base.element_centroids is None:
        return []
    mean, peak = stats
    groups, c = base.element_groups, base.element_centroids
    area = base.element_areas if base.element_areas is not None else np.full(len(groups), math.nan)
    names = np.full(len(groups), "other", dtype=object)
    iron, region = iron_regions(base.model, groups, c)
    names[iron] = np.array(["stator teeth", "stator yoke", "rotor iron"], dtype=object)[region]
    return [[k, int(groups[k]), names[k], float(c[k, 0]), float(c[k, 1]), float(area[k]), float(mean[k]),
             float(peak[k])] for k in range(len(groups))]


# ---------------------------------------------------------------------------------------------- exports
# CSV: "," and "." (machine-readable: pandas, numpy, MATLAB readtable – in every regional setting), UTF-8, a byte
# order mark where a file holds other than ASCII characters (summary.csv: Excel then reads °, Ω, … correctly).
# Excel opens a CSV with the list separator and decimal symbol of the system (de-DE: ";" and ","): the Excel export
# (.xlsx, :func:`export_xlsx`) holds numbers as numbers and opens correctly in every language setting.
INFO_FILE = "export_info.txt"
SUMMARY_HEADER = ["section", "quantity", "value", "unit"]
_SPECIAL_NUMBERS = {"–": math.nan, "-": math.nan, "∞": math.inf, "−∞": -math.inf}
_NO_UNIT = ("", "–", "-")
EXPORT_CONVENTIONS = (
    ("Numbers: decimal point '.', columns separated by ',', UTF-8 (with a byte order mark where a file holds other "
     "than ASCII characters). nan = no value (outside the operating range, or not defined there); inf = unbounded. "
     "In the Excel workbook an empty cell stands for nan."),
    ("Column names carry the unit (_W, _Nm, _rpm, _A, _V, _Wb, _H, _mm, _T, _pct for %, _deg_el for electrical "
     "degrees, A_per_mm2 for a current density). Currents and voltages say whether they are the amplitude (_peak) "
     "or the rms value (_rms) and whether they belong to the phase winding (_phase) or to the line terminals "
     "(_line). d-q quantities (i_d, i_q, psi_d, psi_q) are amplitude-invariant: |i_dq| is the phase peak current. "
     "Phase quantities over time (i_A, psi_A, e_A, …) are instantaneous values."),
    ("Torque and power: motoring positive; the generator part of an efficiency map has negative torque and "
     "mechanical power (braking), its efficiency is electrical output / mechanical input."),
    ("Grids: files with 'grid' below hold every grid point in the order given (the first axis outer), so a column "
     "reshapes to the grid (numpy: values.reshape(shape); MATLAB, a grid of shape (n1, n2): reshape(v, n2, n1).')."),
)


@dataclass
class Table:
    """One table of the exports: a CSV file (``name`` + ".csv") or a sheet of the Excel workbook. ``about``: what it
    holds (export_info.txt)."""

    name: str
    header: list
    rows: list
    about: str = ""


def _number(text: str) -> float | None:
    t = text.strip()
    if t in _SPECIAL_NUMBERS:
        return _SPECIAL_NUMBERS[t]
    try:
        return float(t.replace("−", "-"))
    except ValueError:
        return None


def _values_of(value, unit: str):
    """The numbers of a table value with their units, ``([values], [units])``, or None for a text: a value "a / b"
    (unit "u" or "u / v") gives two numbers. A number of :func:`_f` keeps its exact value."""
    exact = getattr(value, "value", None)
    if exact is not None:
        return [exact], [unit]
    parts = str(value).split(" / ")
    nums = [_number(p) for p in parts]
    if any(n is None for n in nums):
        return None
    units = unit.split(" / ") if len(unit.split(" / ")) == len(parts) else [unit] * len(parts)
    return nums, units


def summary_table(rows: list, exact_rows: list | None = None, name: str = "summary") -> Table:
    """The results table for the exports: ``value`` as a number in ``unit`` (a quantity "a / b" also ``value_2`` in
    ``unit_2``, …), a text (notes, names, choices) in ``text``. Sub-headings are left out, a sub-row ("  at speed")
    is named with the row above it. ``exact_rows``: the same rows built at full precision (:data:`_FULL_PRECISION`) –
    their values replace the rounded ones of the display."""
    if exact_rows is not None and len(exact_rows) != len(rows):
        exact_rows = None
    out, top = [], {}
    for k, (sec, name_, value, unit) in enumerate(rows):
        if name_.startswith(HEADING):
            continue
        label = " ".join(name_.split())
        if name_.startswith("  ") and top.get(sec):
            label = f"{top[sec]} – {label}"
        elif name_ not in NOTE_NAMES:
            top[sec] = label
        unit = "" if unit in _NO_UNIT else unit
        got = _values_of(exact_rows[k][2] if exact_rows is not None else value, unit)
        if got is None:
            out.append((sec, label, [], [], " ".join(str(value).split())))
        else:
            nums, units = got
            out.append((sec, label, nums, ["" if u.strip() in _NO_UNIT else u.strip() for u in units], ""))
    n = max([len(r[2]) for r in out] + [1])
    header = SUMMARY_HEADER + [x for j in range(2, n + 1) for x in (f"value_{j}", f"unit_{j}")] + ["text"]
    table = []
    for sec, label, nums, units, text in out:
        cells = []
        for j in range(n):
            cells += [nums[j], units[j]] if j < len(nums) else ["", ""]
        table.append([sec, label, *cells, text])
    return Table(name, header, table, "the results table: 'value' (and 'value_2', … for a quantity 'a / b') as a "
                                      "number in 'unit' (and 'unit_2', …); notes, names and choices in 'text'")


def _unit_tag(unit: str) -> str:
    """A unit as part of a column name: "A/mm²" -> "A_per_mm2", "Wb/turn" -> "Wb_per_turn"."""
    return (unit or "").replace("²", "2").replace("³", "3").replace("/", "_per_").replace(" ", "") or "1"


def _axis(v) -> float:
    """An axis value without the rounding noise of linspace (7100.000000000001 -> 7100.0; 12 significant digits)."""
    return float(f"{float(v):.12g}") + 0.0  # (+ 0.0: no "-0.0")


# efficiency-map quantity -> (column name, factor to the unit of the name)
_EFFICIENCY_COLUMNS = {
    "eta": ("eta_pct", 1.0), "p_mech": ("p_mech_W", 1e3), "p_in": ("p_in_W", 1e3),
    "current": ("current_phase_peak_A", 1.0), "current_rms": ("current_phase_rms_A", 1.0),
    "current_line": ("current_line_rms_A", 1.0), "i_d": ("i_d_A", 1.0), "i_q": ("i_q_A", 1.0),
    "gamma": ("gamma_deg_el", 1.0), "load_angle": ("load_angle_deg_el", 1.0),
    "voltage": ("voltage_phase_peak_V", 1.0), "voltage_ll": ("voltage_line_rms_V", 1.0),
    "power_factor": ("power_factor", 1.0), "psi": ("psi_peak_Wb", 1.0),
}


def _efficiency_column(em, key: str) -> tuple[str, float]:
    if key in _EFFICIENCY_COLUMNS:
        return _EFFICIENCY_COLUMNS[key]
    if key == "i_f":
        return f"i_f_{_unit_tag(em.field_unit or 'A')}", 1.0
    unit = em.quantities().get(key, ("", ""))[1]
    return (f"{key}_W" if unit == "W" else f"{key}_{_unit_tag(unit)}"), 1.0


def _efficiency_tables(strat: str, em) -> list[Table]:
    """The efficiency map of one strategy as the full grid (NaN outside the operating range) and its limit curve,
    and the same for its generator part."""
    out = []
    for part, m, sign in (("", em, 1.0), ("_generator", getattr(em, "generator_map", None), -1.0)):
        if m is None:
            continue
        keys = list(m.quantities())
        cols = [_efficiency_column(m, k) for k in keys]
        nt, ns = len(m.torque), len(m.speed_rpm)
        order = range(nt) if sign > 0 else range(nt - 1, -1, -1)  # the signed torque ascending
        rows = [[_axis(n), float(sign * m.torque[ti]) + 0.0, *(float(m.data[k][ti, si]) * f for k, (_, f) in
                                                        zip(keys, cols, strict=True))]
                for si, n in enumerate(m.speed_rpm) for ti in order]
        name = f"efficiency_map_{strat}{part}"
        what = ("generator part (braking: torque and mechanical power negative)" if sign < 0 else "motor operation")
        out.append(Table(name, ["speed_rpm", "torque_Nm", *(c for c, _ in cols)], rows,
                         f"{m.label}, {what}: full grid of {ns} speeds × {nt} torques, speed outer – shape "
                         f"({ns}, {nt}); nan outside the operating range, whose limit is {name}_limit.csv"))
        edge = getattr(m, "edge", None) or {}
        ekeys = [k for k in keys if k in edge]
        rows = [[_axis(n), float(sign * m.envelope[si]) + 0.0,
                 *(float(edge[k][si]) * _efficiency_column(m, k)[1] for k in ekeys)]
                for si, n in enumerate(m.speed_rpm)]
        out.append(Table(f"{name}_limit", ["speed_rpm", "torque_limit_Nm",
                                           *(_efficiency_column(m, k)[0] for k in ekeys)], rows,
                         f"limit curve of {name}.csv: the largest {'braking ' if sign < 0 else ''}torque at every "
                         "speed and the operating point there (0 where the machine cannot run)"))
    return out


def load_profile_table(profile_result, keys=None, extra=None) -> Table:
    """The table load_profile: the load profile sample by sample with the quantities ``keys``
    (``loadprofile.export_quantities``; None: every quantity its graphs plot – the profile, and along it every
    quantity of the efficiency map, the losses, the loss energy; ``extra``: more quantities along it, e.g. the
    temperatures of a thermal model)."""
    from ..loadprofile import profile_table

    r = profile_result
    header, cols, about = profile_table(r.profile, r, keys, extra)
    return Table("load_profile", header, [list(row) for row in zip(*cols, strict=True)],
                 f"the load profile '{r.profile.name}' sample by sample (empty / nan: no value at that sample, e.g. "
                 f"no operating point) – {'; '.join(about)}")


# the tables of the export by the analysis they come from (key, title, beginnings of the table names), in the order
# of the Analyses tab; the choice of the export dialog and of Results.export_csv / export_xlsx (analyses=…)
EXPORT_GROUPS = (
    ("summary", "Summary table", ("summary",)),
    ("rotation", "Rotor Rotation", ("rotation", "flux_density_period_rotation")),
    ("open_circuit", "Open Circuit (No Load)", ("flux_density_period_open_circuit",)),
    ("losses", "Rotor Eddy-Current Losses (per harmonic)", ("sleeve_losses", "wedge_losses", "magnet_losses")),
    ("fluxmap", "Flux Maps", ("flux_map", "field_levels", "mtpa")),
    ("torque_speed", "Torque–Speed", ("current_angle_sweep", "torque_speed")),
    ("effmap", "Loss and Efficiency Maps", ("loss_map", "efficiency_map")),
    ("load_profile", "Drive-Cycle Losses (load profile over time)", ("load_profile",)),
    ("demag", "Demagnetisation", ("short_circuit", "demagnetisation")),
)


def table_group(name: str) -> str:
    """The analysis (key of :data:`EXPORT_GROUPS`) a table of the export comes from ("other": none of them)."""
    for key, _title, prefixes in EXPORT_GROUPS:
        if any(name == p or name.startswith(p + "_") for p in prefixes):
            return key
    return "other"


def export_groups(tables: list[Table]) -> list[tuple[str, str, list[str]]]:
    """The analyses with tables in ``tables``: (key, title, table names), in the order of :data:`EXPORT_GROUPS`."""
    titles = {k: t for k, t, _ in EXPORT_GROUPS} | {"other": "Other"}
    out: dict[str, list[str]] = {}
    for t in tables:
        out.setdefault(table_group(t.name), []).append(t.name)
    return [(k, titles[k], out[k]) for k in titles if k in out]


def select_tables(tables: list[Table], analyses=None, profile_result=None, profile_keys=None,
                  profile_extra=None) -> list[Table]:
    """The tables of the analyses ``analyses`` (keys of :data:`EXPORT_GROUPS`; None: all) – the table load_profile
    with the quantities ``profile_keys`` only (None: all; ``profile_extra``: as :func:`load_profile_table`)."""
    keep = None if analyses is None else set(analyses)
    unknown = (keep or set()) - {k for k, _, _ in EXPORT_GROUPS} - {"other"}
    if unknown:
        raise ValueError(f"Not an analysis of the export: {', '.join(sorted(unknown))} (choose from "
                         f"{', '.join(k for k, _, _ in EXPORT_GROUPS)})")
    out = []
    for t in tables:
        if keep is not None and table_group(t.name) not in keep:
            continue
        if t.name == "load_profile" and profile_keys is not None and profile_result is not None:
            t = load_profile_table(profile_result, profile_keys, profile_extra)
        out.append(t)
    return out


def export_tables(study: StudyResult, type_id: str | None, losses=None, torque_speed=None, effmaps=None, mech=None,
                  demag=None, machine=None, profile_result=None, profile_extra=None) -> list[Table]:
    """The summary table and the raw data of every analysis as tables (CSV files, sheets of the Excel workbook);
    ``profile_extra``: more quantities along the load profile (:func:`load_profile_table`)."""
    tables: list[Table] = []
    m = study.model
    amps = m.excitation.get("mode", "turns_current") == "turns_current"
    iu = "A" if amps else "A_per_mm2"  # stator currents
    pu = "Wb" if amps else "Wb_per_turn"  # flux linkages
    vu = "V" if amps else "V_per_turn"

    def add(name, header, rows, about=""):
        tables.append(Table(name, list(header), [list(r) for r in rows], about))

    args = (study, type_id, losses, torque_speed, effmaps, mech, demag, machine)
    shown = summary_rows(*args, profile_result=profile_result)
    token = _FULL_PRECISION.set(True)
    try:  # the same table with every number exact (also those inside a text such as "a / b")
        exact = summary_rows(*args, profile_result=profile_result)
    except Exception:  # noqa: BLE001 – the shown values then (exact where they are single numbers)
        exact = None
    finally:
        _FULL_PRECISION.reset(token)
    tables.append(summary_table(shown, exact))
    if profile_result is not None:  # the load profile sample by sample: every quantity its graphs plot
        tables.append(load_profile_table(profile_result, extra=profile_extra))
        from ..loadprofile import vehicle_rows

        rows = vehicle_rows(profile_result.profile)
        if rows:  # a drive cycle: the vehicle the load profile was built with
            add("load_profile_vehicle", ["parameter", "value", "unit"], rows,
                "the vehicle and drive-cycle data the load profile was built with (vehicle model: driving resistances "
                "at the wheels → wheel torque → machine torque per machine)")
    from .demag import demag_results

    res, _critical = demag_results(study)
    du = _unit_tag(getattr(res, "current_unit", "A") or "A") if res is not None else iu
    if res is not None and res.short_circuit is not None and res.short_circuit.t is not None:
        sc = res.short_circuit
        add("short_circuit", ["t_s", f"i_d_{du}", f"i_q_{du}"], zip(sc.t, sc.i_d, sc.i_q, strict=True),
            f"sudden three-phase short circuit ({sc.label})")
    dmap, scm = getattr(study, "demag_map", None), getattr(study, "demag_scmap", None)
    if dmap is not None and demag is not None and demag.map_share is not None:
        add("demagnetisation_dq_map", [f"current_peak_{du}", "gamma_deg_el", f"i_d_{du}", f"i_q_{du}",
                                       "demagnetised_fraction"],
            [[dmap.currents[a], dmap.gammas[b], dmap.i_d[a, b], dmap.i_q[a, b], demag.map_share[a, b]]
             for a in range(len(dmap.currents)) for b in range(len(dmap.gammas))],
            f"grid of {len(dmap.currents)} currents × {len(dmap.gammas)} current angles, current outer – shape "
            f"({len(dmap.currents)}, {len(dmap.gammas)}); demagnetised share of the magnet volume (0 … 1)")
    if scm is not None and demag is not None and demag.sc_share is not None:
        add("short_circuit_map", ["speed_rpm", "torque_Nm", f"i_d0_{du}", f"i_q0_{du}", f"peak_i_d_{du}",
                                  f"peak_i_q_{du}", "demagnetised_fraction"],
            [[scm.speed[k], scm.torque[k], scm.i_d0[k], scm.i_q0[k], scm.peak_id[k], scm.peak_iq[k],
              demag.sc_share[k]] for k in range(len(scm.speed))],
            "short circuit from operating points of the efficiency map: the current before the fault, its most "
            "demagnetising peak and the demagnetised share of the magnet volume (0 … 1)")
    if res is not None and demag is not None and getattr(demag, "critical", _critical):
        add("demagnetisation_temperature",
            ["temperature_C", *(f"I_crit_peak_{c.name}_{du}" for c in demag.cases)],
            [[t, *(c.crit_curve[k] for c in demag.cases)] for k, t in enumerate(demag.cases[0].temps)]
            if demag.cases else [], "critical current (amplitude) of every case over the magnet temperature")
    for attr, name in (("sleeve", "sleeve_losses"), ("wedges", "wedge_losses"), ("magnets", "magnet_losses")):
        x = getattr(losses, attr, None)
        if x is not None:
            h = np.asarray(x.harmonic_losses, dtype=float)
            orders = getattr(x, "harmonic_orders", None)
            orders = np.arange(len(h), dtype=float) if orders is None else np.asarray(orders, dtype=float)
            # every bin from 0 (sub-f₁ content and leakage of the window), so the file sums to the total
            add(name, ["harmonic_order", "frequency_Hz", "loss_W"],
                [[float(orders[k]), float(orders[k]) * x.frequency_hz, h[k]] for k in range(len(h))],
                f"eddy-current losses per harmonic bin (rotor frame) at {losses.speed_rpm:g} rpm, from bin 0 "
                "(content below f_1 and window leakage): the column loss_W sums to the total")
    if study.rotation is not None:
        sw = study.rotation
        dq = sw.dq()
        add("rotation", ["rotor_angle_mech_deg", "rotation_el_deg", "torque_Nm", f"psi_A_{pu}", f"psi_B_{pu}",
                         f"psi_C_{pu}", f"i_A_{iu}", f"i_B_{iu}", f"i_C_{iu}", f"psi_d_{pu}", f"psi_q_{pu}",
                         f"i_d_{iu}", f"i_q_{iu}"],
            [[sw.rotor_angle_mech[k], sw.angle_el[k], sw.torque[k], *sw.flux_linkage[k], *sw.currents[k],
              dq["psi_d"][k], dq["psi_q"][k], dq["i_d"][k], dq["i_q"][k]] for k in range(len(sw.torque))],
            "the solved rotor positions (phase quantities: instantaneous values)")
        ang, psi = sw.flux_linkage_full_period()
        _, e = sw.back_emf()
        add("rotation_period", ["angle_el_deg", f"psi_A_{pu}", f"psi_B_{pu}", f"psi_C_{pu}", f"e_A_{vu}",
                                f"e_B_{vu}", f"e_C_{vu}"], [[ang[k], *psi[k], *e[k]] for k in range(len(ang))],
            f"one electrical period (phase winding, instantaneous) at {sw.speed_rpm:g} rpm")
    for sw, name in ((study.rotation, "rotation"), (getattr(study, "open_circuit", None), "open_circuit")):
        rows = _b_period_rows(sw)
        if rows:
            add(f"flux_density_period_{name}", ["element", "group", "region", "x_mm", "y_mm", "area_mm2",
                                                 "B_mean_T", "B_max_T"], rows,
                "mean and largest |B| of every mesh element over one electrical period")
    fm = study.fluxmap
    if fm is not None:
        field = getattr(fm, "maps", None) is not None  # EESM: one block of rows per field level
        fu = _unit_tag(getattr(fm, "field_unit", "") or "A")
        cu = _unit_tag(fm.current_unit or "A")
        rows, shape = [], None
        for f, m2 in zip(fm.i_f, fm.maps, strict=True) if field else [(None, fm)]:
            cols = [*m2.grid, m2.psi_d, m2.psi_q, m2.torque_dq, m2.torque, m2.L_d, m2.L_q]
            if m2.kind == "polar":
                cols = [*np.meshgrid(m2.currents, m2.gammas, indexing="ij"), *cols]
            shape = cols[0].shape
            flat = [c.ravel() for c in cols] + [m2.psi_abc[..., k].ravel() for k in range(3)]
            rows += [([f] if field else []) + list(r) for r in zip(*flat, strict=True)]
        polar = fm.kind == "polar"
        dims = (["field levels"] if field else []) + (["currents", "current angles"] if polar else ["i_d", "i_q"])
        grid = ((len(fm.i_f),) if field else ()) + tuple(shape)
        add("flux_map", ([f"i_f_{fu}"] if field else []) + ([f"current_peak_{cu}", "gamma_deg_el"] if polar else [])
            + [f"i_d_{cu}", f"i_q_{cu}", f"psi_d_{pu}", f"psi_q_{pu}", "torque_dq_Nm", "torque_femm_Nm", "L_d_H",
               "L_q_H", f"psi_A_{pu}", f"psi_B_{pu}", f"psi_C_{pu}"], rows,
            f"{fm.grid_description()}: grid of {' × '.join(map(str, grid))} ({' × '.join(dims)}) – shape {grid}"
            + ("; the current 0 repeats the no-load point once per angle (so the file reshapes to the grid)"
               if polar else "") + "; L_d, L_q nan where the current is 0")
        if field:
            c = fm.field_curves()
            add("field_levels", [f"i_f_{fu}", f"psi_d0_{pu}", "mtpa_torque_Nm", "mtpa_gamma_deg_el", "power_factor"],
                zip(c["i_f"], c["psi_d0"], c["torque"], c["gamma"], c["power_factor"], strict=True),
                "no-load flux and MTPA at Î_max for every field level")
            fm = fm.top  # MTPA at the highest field current
        mt = fm.mtpa()
        add("mtpa", [f"current_peak_{cu}", "gamma_deg_el", f"i_d_{cu}", f"i_q_{cu}", "torque_Nm", f"psi_d_{pu}",
                     f"psi_q_{pu}"],
            [[mt[k][j] for k in ("current", "gamma", "i_d", "i_q", "torque", "psi_d", "psi_q")]
             for j in range(len(mt["current"]))], "maximum torque per ampere from the flux maps")
    sw = study.angle_sweep
    if sw is not None:
        su = _unit_tag(sw.current_unit or "A")
        add("current_angle_sweep", ["gamma_deg_el", f"i_d_{su}", f"i_q_{su}", f"psi_d_{pu}", f"psi_q_{pu}",
                                    "torque_dq_Nm", "torque_femm_Nm"],
            [[0.0, 0.0, 0.0, sw.psi_d0, sw.psi_q0, 0.0, sw.torque0]]
            + [list(r) for r in zip(sw.gammas, sw.i_d, sw.i_q, sw.psi_d, sw.psi_q, sw.torque_dq, sw.torque,
                                    strict=True)], "first row: no load (current 0); then the angles at Î_max")
    if torque_speed is not None:
        ts = torque_speed
        f = ts.field_current
        add("torque_speed", ["speed_rpm", "torque_Nm", "power_W", "current_phase_peak_A", "gamma_deg_el",
                             "voltage_phase_peak_V", "power_factor"]
            + ([f"i_f_{_unit_tag(ts.field_unit or 'A')}"] if f is not None else []),
            [[_axis(ts.speed_rpm[k]), ts.torque[k], ts.power[k], ts.current[k], ts.gamma[k], ts.voltage[k],
              ts.power_factor[k]] + ([f[k]] if f is not None else []) for k in range(len(ts.speed_rpm))],
            f"{ts.method}; nan above the highest speed with torque (no operating point)")
    lm = study.lossmap
    if lm is not None:
        tables += _loss_map_tables(lm, effmaps, pu, iu)
    for strat, em in (effmaps or {}).items():  # one set of files per operating strategy
        tables += _efficiency_tables(strat, em)
    return tables


_COMPONENT_TAGS = (("hyst", "m3Talpha", 1.0), ("eddy", "m3T2", 2.0), ("excess", "m3T1p5", 1.5))


def _loss_map_tables(lm, effmaps, pu: str, iu: str) -> list[Table]:
    """The loss map (per current, angle and field level: torque, flux linkages and the 1-Hz loss integrals) and the
    coefficients that turn the integrals into W at any speed."""
    from ..femm.losses import LOSS_REGIONS

    regions = [r.lower().replace(" ", "_") for r in LOSS_REGIONS]
    cols = [f"S_{c}_{r}_{u}" for r in regions for c, u, _ in _COMPONENT_TAGS]
    maps = list((effmaps or {}).values())
    data = next((em.magnet for em in maps if getattr(em, "magnet", None) is not None), None)
    s_pm = lm.magnet_s(data) if lm.has_magnets else None  # P_PM = σ·f_1²·S_PM
    sleeve = next((em.sleeve for em in maps if getattr(em, "sleeve", None) is not None), None)
    wdata = next((em.wedge for em in maps if getattr(em, "wedge", None) is not None), None)
    p_wd = lm.wedge_losses(60.0 / lm.model.pole_pairs, wdata) if wdata is not None else None  # f_1 = 1 Hz
    field = lm.has_field
    fu = _unit_tag(lm.field_unit or "A")
    cu = _unit_tag(lm.current_unit or "A")
    rows = [([lm.i_f[fi]] if field else [])
            + [lm.currents[a], lm.gammas[b], lm.torque[fi, a, b], lm.torque_ripple[fi, a, b], lm.psi_d[fi, a, b],
               lm.psi_q[fi, a, b], *lm.integrals[fi, a, b].ravel()]
            + ([s_pm[fi, a, b]] if s_pm is not None else [])
            + ([lm.sleeve_integrals[fi, a, b]] if lm.has_sleeve else [])
            + ([p_wd[fi, a, b]] if p_wd is not None else [])
            for fi in range(len(lm.i_f)) for a in range(len(lm.currents)) for b in range(len(lm.gammas))]
    extra = ((["S_magnet_Wm_per_SHz2"] if s_pm is not None else []) + (["S_sleeve_Wm_per_SHz2"] if lm.has_sleeve
                                                                         else [])
             + (["P_wedge_W_at_f1_1Hz"] if p_wd is not None else []))
    shape = ((len(lm.i_f),) if field else ()) + (len(lm.currents), len(lm.gammas))
    out = [Table("loss_map", ([f"i_f_{fu}"] if field else []) + [f"current_peak_{cu}", "gamma_deg_el",
                                                                 "torque_mean_Nm", "torque_ripple_Nm", f"psi_d_{pu}",
                                                                 f"psi_q_{pu}", *cols, *extra], rows,
                 f"{lm.label}: grid of {' × '.join(map(str, shape))} ("
                 + ("field levels × " if field else "") + f"currents × current angles) – shape {shape}; S_*: loss "
                 "integrals at a fundamental of 1 Hz – the losses in W at any speed: P = coefficient · f_1^n · S "
                 "(loss_map_coefficients.csv)")]
    core = next((em.material for em in maps if getattr(em, "material", None) is not None), None)
    if core is not None:
        scale = core.scale  # (3 regions, 3 components)
        coef = [[f"S_{c}_{r}_{u}", float(scale[i, j]), n] for i, r in enumerate(regions)
                for j, (c, u, n) in enumerate(_COMPONENT_TAGS)]
        if s_pm is not None:
            coef.append(["S_magnet_Wm_per_SHz2", float(data.sigma), 2.0])
        if lm.has_sleeve and sleeve is not None:
            coef.append(["S_sleeve_Wm_per_SHz2", float(sleeve.sigma), 2.0])
        if p_wd is not None:
            coef.append(["P_wedge_W_at_f1_1Hz", 1.0, 2.0])
        alpha = lm.alpha if isinstance(lm.alpha, tuple) else (lm.alpha, lm.alpha)
        out.append(Table("loss_map_coefficients", ["column", "coefficient", "frequency_exponent"], coef,
                         f"P [W] = coefficient · f_1^frequency_exponent · (that column of loss_map.csv), with the "
                         f"electrical frequency f_1 [Hz] = speed_rpm / 60 · {lm.model.pole_pairs} (pole pairs) – the "
                         "material data of the efficiency maps (iron: density, stacking factor, k_h, k_c, k_e and the "
                         "calibration factor; magnets, sleeve: conductivity σ [S/m]); hysteresis exponent α stator / "
                         f"rotor {_alpha_text(alpha[0])} / {_alpha_text(alpha[1])}"))
    return out


def _alpha_text(a) -> str:
    try:
        return f"{float(a):g}"
    except (TypeError, ValueError):  # coefficients over B (a LossShape): α of the run with φ(B)
        return f"{float(getattr(a, 'alpha', math.nan)):g} (with coefficients over B)"


def _cell(v):
    """A table cell as written: numbers exact (the shortest repr that reads back to the same float)."""
    if isinstance(v, bool | str) or v is None:
        return v
    if isinstance(v, int | np.integer):
        return int(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def write_csv(path: str, table: Table) -> None:
    rows = [[_cell(v) for v in r] for r in table.rows]
    text_cells = [table.header] + [[v for v in r if isinstance(v, str)] for r in rows]
    ascii_only = all(s.isascii() for r in text_cells for s in r)
    with open(path, "w", newline="", encoding="utf-8" if ascii_only else "utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(table.header)
        w.writerows(rows)


def sheet_name(name: str) -> str:
    """The sheet of a table in the Excel workbook (at most 31 characters)."""
    return (name.replace("efficiency_map_", "effmap_").replace("flux_density_period_", "B_period_")
            .replace("_generator", "_gen").replace("demagnetisation_", "demag_"))[:31]


def info_text(tables: list[Table], type_id: str | None, files: bool = True) -> str:
    """export_info.txt (the Excel workbook: its sheet "info"): what every file holds, the units and conventions."""
    from .. import __version__

    lines = [f"TorqueForge {__version__} – results export, {_dt.datetime.now():%Y-%m-%d %H:%M}"]
    if type_id:
        lines.append(f"Machine type: {MACHINE_TYPES[type_id].name} ({type_id})")
    lines += ["", *EXPORT_CONVENTIONS, "", "Files:" if files else "Sheets:"]
    for t in tables:
        name = f"{t.name}.csv" if files else sheet_name(t.name)
        lines.append(f"- {name}: {len(t.rows)} rows × {len(t.header)} columns" + (f" – {t.about}" if t.about else ""))
    return "\n".join(lines) + "\n"


def previous_export_files(folder: str) -> set[str]:
    """The files an earlier export wrote into ``folder`` (from its export_info.txt; empty without one)."""
    try:
        with open(os.path.join(folder, INFO_FILE), encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return set()
    return {m.group(1) for m in re.finditer(r"^- ([\w.\-]+\.csv):", text, flags=re.MULTILINE)} | {INFO_FILE}


def export_files(tables: list[Table]) -> list[str]:
    """The file names an export of ``tables`` writes."""
    return [f"{t.name}.csv" for t in tables] + [INFO_FILE]


def write_csv_tables(folder: str, tables: list[Table], type_id: str | None = None) -> list[str]:
    """Write ``tables`` as CSV files and export_info.txt into ``folder``; files of an earlier export into the same
    folder that this one does not write are removed (only those its export_info.txt lists). Returns the paths."""
    old = previous_export_files(folder)
    written = []
    for t in tables:
        path = os.path.join(folder, f"{t.name}.csv")
        write_csv(path, t)
        written.append(path)
    path = os.path.join(folder, INFO_FILE)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(info_text(tables, type_id))
    written.append(path)
    for name in old - {os.path.basename(p) for p in written}:  # the earlier export's files this one has not written
        try:
            os.remove(os.path.join(folder, name))
        except FileNotFoundError:
            pass
    return written


def export_csv(folder: str, study: StudyResult, type_id: str | None, losses=None, torque_speed=None,
               effmaps=None, mech=None, demag=None, machine=None, profile_result=None, analyses=None,
               profile_keys=None, profile_extra=None) -> list[str]:
    """Write the summary table and the raw data of every analysis as CSV files (and export_info.txt, which says what
    they hold) – ``analyses``, ``profile_keys``: a choice of them (:func:`select_tables`). Returns the paths written;
    an error (folder not writable, a file open in another program) raises OSError with the file name."""
    tables = export_tables(study, type_id, losses, torque_speed, effmaps, mech, demag, machine, profile_result,
                           profile_extra)
    tables = select_tables(tables, analyses, profile_result, profile_keys, profile_extra)
    return write_csv_tables(folder, tables, type_id)


def write_xlsx_tables(path: str, tables: list[Table], type_id: str | None = None) -> str:
    """``tables`` as one Excel workbook: a sheet per table and the sheet "info" (:func:`info_text`)."""
    from ..xlsx import write_workbook

    info = info_text(tables, type_id, files=False)
    sheets = [(sheet_name(t.name), [t.header] + [[_cell(v) for v in r] for r in t.rows]) for t in tables]
    sheets.append(("info", [[line] for line in info.splitlines()]))
    return write_workbook(path, sheets)


def export_xlsx(path: str, study: StudyResult, type_id: str | None, losses=None, torque_speed=None, effmaps=None,
                mech=None, demag=None, machine=None, profile_result=None, analyses=None, profile_keys=None,
                profile_extra=None) -> str:
    """The tables of :func:`export_csv` as one Excel workbook (.xlsx): numbers are stored as numbers, so it opens
    correctly in Excel in every language and regional setting (a CSV is read with the system's list separator and
    decimal symbol)."""
    tables = export_tables(study, type_id, losses, torque_speed, effmaps, mech, demag, machine, profile_result,
                           profile_extra)
    tables = select_tables(tables, analyses, profile_result, profile_keys, profile_extra)
    return write_xlsx_tables(path, tables, type_id)
