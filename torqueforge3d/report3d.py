"""Results table of the 3D machine classes (axial and transverse flux) in the sections of the radial-flux table
(:mod:`torqueforge.femm.report`): Model, Machine Constants, one section per analysis. No Qt here.

Rows are ``(section, quantity, value, unit)``; ``"## …"`` quantities are sub-headings, ``Note`` / ``Warning`` /
``Error`` rows carry a text (shown below the table). A section of an analysis that ran with several models (AFM: 2.5D
and 3D compared) shows every value as "2.5D / 3D (× ratio)".

The radial-flux sections of the flux maps, the torque–speed estimate and the demagnetisation check are built from the
same result classes and follow the radial-flux rows (the radial-flux report itself is left unchanged).
"""

from __future__ import annotations

import math

import numpy as np

from torqueforge.femm.report import HEADING, NOTE_NAMES  # noqa: F401 – re-exported for the view
from torqueforge.femm.report import format_value as _f
from torqueforge.winding import CONNECTIONS, line_current_factor, phase_voltage_limit, voltage_limit_label

Row = tuple[str, str, str, str]
SOLVER_LABEL = {"slices": "2.5D (FEMM)", "fem3d": "3D (NGSolve)", "hybrid": "Hybrid (2.5D + 3D)"}
STUDY_SECTION = {"static": "Single Position", "rotation": "Rotation", "no_load": "Open circuit (no load)"}
MACHINE_SECTION = "Machine Constants"
# induced voltages of a summary: proportional to the speed (e = ω·dψ/dθ; the flux linkages do not depend on it)
SPEED_KEYS = ("emf_peak", "emf_fundamental", "emf_line_fundamental")


def at_speed(sums: dict, speed) -> dict:
    """The summaries (solver -> summary) evaluated at ``speed`` [rpm]: the induced voltages scaled from the speed of
    the run (exact: magnetostatic solutions). A summary of a run at standstill keeps its own speed (nothing to scale)."""
    if speed is None:
        return sums
    n = float(speed)
    out = {}
    for solver, d in sums.items():
        n0 = float(d.get("speed", n) or 0.0)
        if n0 > 0 and abs(n - n0) > 1e-9:
            d = dict(d) | {k: float(d[k]) * n / n0 for k in SPEED_KEYS if d.get(k) is not None} | {"speed": n}
        out[solver] = d
    return out


def _multi(vals: list, scale: float = 1.0, digits: int = 4, ratio: bool = True) -> str:
    """One value, or several (models) as "a / b" with the ratio of the last to the first."""
    xs = [None if v is None else float(v) * scale for v in vals]
    fmt = (lambda x: f"{round(x):d}") if digits == 0 else (lambda x: _f(x, digits))  # 0: a count
    if len(xs) == 1:
        return fmt(xs[0]) if xs[0] is not None else "–"
    text = " / ".join(fmt(x) if x is not None else "–" for x in xs)
    a, b = xs[0], xs[-1]
    if ratio and a is not None and b is not None and abs(a) > 1e-12:
        text += f"  (× {b / a:.3f})"
    return text


def _sum_rows(section: str, sums: dict, specs: list) -> list[Row]:
    """Rows of a study from the summaries of its models (``sums``: solver → summary dict); ``specs``: (key, label,
    unit, scale, digits) – a row only where a model has the value."""
    solvers = [s for s in ("slices", "hybrid", "fem3d") if s in sums]
    rows = []
    if len(solvers) > 1:
        rows.append((section, "Models compared", " / ".join(SOLVER_LABEL[s] for s in solvers), ""))
    for key, label, unit, scale, digits in specs:
        vals = [sums[s].get(key) for s in solvers]
        if all(v is None for v in vals):
            continue
        if isinstance(next(v for v in vals if v is not None), str):
            rows.append((section, label, " / ".join(str(v) if v is not None else "–" for v in vals), unit))
            continue
        rows.append((section, label, _multi(vals, scale, digits), unit))
    return rows


WARN = "Caution"  # a warning in the table itself (as the radial-flux table), not only below it
DRIVE_LIMITS = "(Operating Point › Drive Limits)"


def model_rows(ctx: dict) -> list[Row]:
    s = "Model"
    rows = [(s, name, value, unit) for name, value, unit in ctx.get("model", [])]
    p = ctx.get("params", {})
    i, i_max = float(p.get("current", 0.0)), p.get("current_max")
    if i_max is not None:
        rows.append((s, "Maximum phase current Î_max (drive limit: maps)", _f(float(i_max)), "A"))
        if i > float(i_max) * (1 + 1e-9):
            rows.append((s, WARN, (f"The phase current Î = {i:g} A is above the drive limit Î_max = {float(i_max):g} A "
                                  f"{DRIVE_LIMITS}."), ""))
    n, n_max = float(p.get("speed", 0.0)), ctx.get("n_max")
    if n_max and n > float(n_max) * (1 + 1e-9) and ctx.get("summaries"):  # (the speed enters only these results)
        rows.append((s, WARN, (f"The speed {n:g} rpm is above the maximum speed n_max = {float(n_max):g} rpm "
                              f"{DRIVE_LIMITS}."), ""))
    if ctx.get("elapsed"):
        rows.append((s, "Total solver time", _f(ctx["elapsed"]), "s"))
    return rows


def voltage_limit(p: dict) -> float | None:
    """The phase-winding peak voltage the inverter can give (space vector modulation, linear range) or None."""
    u_dc = float(p.get("u_dc", 0.0) or 0.0)
    return phase_voltage_limit(u_dc, p.get("connection", "star")) if u_dc > 0 else None


def voltage_limit_row(section: str, p: dict) -> Row:
    conn = p.get("connection", "star")
    return (section, (f"Voltage limit Û ({voltage_limit_label(conn)}, phase winding peak, U_dc = "
                     f"{float(p['u_dc']):g} V)"), _f(voltage_limit(p)), "V")


def _emf_limit_rows(section: str, sums: dict, p: dict, n_rpm: float, what: str) -> list[Row]:
    """The voltage limit and a warning where the induced voltage of a model (the largest: conservative) exceeds it."""
    v_lim = voltage_limit(p)
    vals = [float(d["emf_fundamental"]) for d in sums.values() if d.get("emf_fundamental") is not None]
    if v_lim is None or not vals:
        return []
    rows = [voltage_limit_row(section, p)]
    e1 = max(vals)
    if e1 > v_lim:
        if what == "load":
            text = (f"The induced voltage alone ({e1:.0f} V fundamental) exceeds the voltage limit Û = {v_lim:.0f} V: "
                    f"the inverter cannot drive this operating point at {n_rpm:g} rpm (the terminal voltage is higher "
                    "still by R·I). Lower the speed, weaken the field (larger current angle γ) or reduce the turns.")
        else:
            text = (f"The back-EMF ({e1:.0f} V fundamental) exceeds the voltage limit Û = {v_lim:.0f} V at {n_rpm:g} "
                    "rpm: the drive needs field weakening there, and with the inverter off the diodes feed the DC link.")
        rows.append((section, WARN, text, ""))
    return rows


def _cogging_rows(section: str, sums: dict, p: dict) -> list[Row]:
    """Warning: too few rotor positions per cogging period (360° mech. / lcm(Q, 2p)) – the ripple is aliased."""
    per = [float(d["positions_per_cogging_period"]) for d in sums.values()
           if d.get("positions_per_cogging_period") is not None]
    if not per or min(per) >= MIN_PER_COGGING - 1e-9:
        return []
    k = min(per)
    need = ""
    if "N_slot" in p and "Zp" in p:
        cog_el = int(p["Zp"]) * 360.0 / math.lcm(int(p["N_slot"]), 2 * int(p["Zp"]))
        need = f" (here at least {math.ceil(MIN_PER_COGGING * 60.0 / cog_el - 1e-9)} positions per 60° el.)"
    what = "cogging torque" if section.startswith("Open") else "torque ripple"
    return [(section, WARN, (f"Only {k:.3g} rotor position{'s' if k != 1 else ''} per cogging period (360° mech. / "
                            f"lcm(Q, 2p)): the {what} is not resolved and may be far off. Use at least "
                            f"{MIN_PER_COGGING} positions per cogging period{need}."), "")]


MIN_PER_COGGING = 4


def constants_rows(ctx: dict) -> list[Row]:
    """Resistance, PM flux linkage, back-EMF constant, inductances, torque / motor constant, masses (as the radial-flux
    machine constants)."""
    s = MACHINE_SECTION
    rows: list[Row] = []
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    p = ctx["params"]
    zp = int(ctx["pole_pairs"])
    cu = ctx.get("copper") or {}
    sums = ctx.get("summaries", {})
    ex = ctx.get("extras")
    add(HEADING + "Electrical", "")
    r_s = None
    if cu and not cu.get("error"):
        r_s = float(cu["R_s"])
        add("Phase resistance R_s (winding temperature)", _f(r_s * 1e3), "mΩ")
    psi, src = None, ""
    nl = _first(sums.get("no_load", {}))
    if nl is not None and nl.get("psi_fundamental"):
        psi, src = float(nl["psi_fundamental"]), "open circuit"
    elif ex is not None and ex.fluxmap is not None:
        psi, src = abs(float(ex.fluxmap.psi_d0)), "flux maps"
    elif ex is not None and ex.angle_sweep is not None:
        psi, src = abs(float(ex.angle_sweep.psi_d0)), "current angle sweep"
    if psi is not None:
        add(f"PM flux linkage ψ_PM – fundamental, peak ({src})", _f(psi), "Wb")
        conn = p.get("connection", "star")
        k_ph = zp * psi * (2 * math.pi * 1000 / 60) / math.sqrt(2)
        add(f"Back-EMF constant k_E (line-to-line rms per 1000 rpm, {conn})",
            _f(k_ph * (math.sqrt(3) if conn == "star" else 1.0)), "V/krpm")
        add("Back-EMF constant k_E = p·ψ (phase peak per mechanical rad/s)", _f(zp * psi), "V·s/rad")
    mt = None
    basis = None if ex is None else (ex.fluxmap or ex.angle_sweep)
    if basis is not None:
        mt = basis.mtpa_at(basis.i_rated)
        msrc = "flux maps" if ex.fluxmap is not None else "current angle sweep"
    rot = _first(sums.get("rotation", {}))
    i_peak = float(p.get("current", 0.0))
    if basis is not None:
        _psi, l_d, l_q = apparent_inductances(basis)
        add(f"L_d at i_d = −Î_max / L_q at i_q = Î_max (apparent, {msrc})", f"{_f(l_d * 1e3)} / {_f(l_q * 1e3)}", "mH")
        if l_d > 0:
            add("Saliency ratio L_q / L_d", _f(l_q / l_d))
    elif rot is not None and i_peak > 0 and rot.get("i_q") is not None:
        i_d, i_q = float(rot["i_d"]), float(rot["i_q"])
        if abs(i_q) > 0.05 * i_peak:
            add("L_q at the operating point (ψ_q / i_q, rotation)", _f(float(rot["psi_q"]) / i_q * 1e3), "mH")
        if abs(i_d) > 0.05 * i_peak and psi is not None:
            add("L_d at the operating point ((ψ_d − ψ_PM) / i_d, rotation)", _f((float(rot["psi_d"]) - psi) / i_d * 1e3),
                "mH")
    torque, where, i_rms = None, "", i_peak / math.sqrt(2)
    st = _first(sums.get("static", {}))
    if rot is not None and i_rms > 0:
        torque, where = float(rot["torque_mean"]), "operating point, rotation"
    elif st is not None and i_rms > 0:
        torque, where = float(st["torque_mean"]), "operating point, single position"
    elif mt is not None and mt["current"] > 0:
        torque, where, i_rms = float(mt["torque"]), "MTPA at Î_max", float(mt["current"]) / math.sqrt(2)
    if torque is not None and i_rms > 0 and abs(torque) > 1e-9:
        k_t = abs(torque) / i_rms
        add(f"Torque constant k_T = T / I_rms ({where})", _f(k_t), "Nm/A")
        if r_s:
            add("Motor constant k_M = T / √P_Cu (DC copper losses)", _f(k_t / math.sqrt(3 * r_s)), "Nm/√W")
    masses = ctx.get("masses") or {}
    if masses:
        add(HEADING + "Masses", "")
        for name, kg in masses.items():
            add(name, _f(kg), "kg")
        total = sum(masses.values())
        add("Total active mass", _f(total), "kg")
        if torque is not None and total > 0:
            add(f"Torque per active mass ({where})", _f(abs(torque) / total), "Nm/kg")
    for n in ctx.get("constants_notes", []):
        add("Note", n)
    return rows


def apparent_inductances(basis) -> tuple[float, float, float]:
    """(ψ_PM, L_d, L_q): L_d = (ψ_d(−Î, 0) − ψ_d0)/(−Î), L_q = ψ_q(0, Î)/Î – defined for every machine (the
    inductances "at MTPA" divide by i_d ≈ 0 for a surface-magnet machine, whose MTPA angle is ≈ 0)."""
    from torqueforge.femm.short_circuit import linear_parameters

    return linear_parameters(basis, basis.i_rated)


def mtpa_ld_text(r: dict) -> str:
    """L_d / L_q at an MTPA point; L_d only where i_d is at least 5 % of the current (else it divides by ≈ 0)."""
    ok_d = abs(r["i_d"]) >= 0.05 * max(r["current"], 1e-12) and not math.isnan(r["L_d"])
    ok_q = abs(r["i_q"]) >= 0.05 * max(r["current"], 1e-12) and not math.isnan(r["L_q"])
    return f"{_f(r['L_d'] * 1e3) if ok_d else '–'} / {_f(r['L_q'] * 1e3) if ok_q else '–'}"


def _first(d: dict) -> dict | None:
    """The summary of the most accurate model of a study (3D, hybrid, else 2.5D)."""
    for s in ("fem3d", "hybrid", "slices"):
        if s in d:
            return d[s]
    return None


STATIC_SPECS = [("torque_mean", "Torque", "Nm", 1.0, 4), ("psi_d", "ψ_d", "Wb", 1.0, 4), ("psi_q", "ψ_q", "Wb", 1.0, 4),
                ("seconds", "Solver time", "s", 1.0, 3)]


def study_rows(ctx: dict) -> list[Row]:
    rows: list[Row] = []
    p = ctx["params"]
    conn = p.get("connection", "star")
    for study, section in STUDY_SECTION.items():
        sums = ctx.get("summaries", {}).get(study)
        if not sums:
            continue
        sums = at_speed(sums, p.get("speed"))  # (the speed of the inputs: evaluated live)
        if conn == "delta":  # the line-to-line voltage is the phase voltage (the summaries: e_A − e_B, star)
            sums = {k: (v | {"emf_line_fundamental": v["emf_fundamental"]} if "emf_fundamental" in v else v)
                    for k, v in sums.items()}
        any_sum = next(iter(sums.values()))
        n_rpm = float(any_sum.get("speed", p.get("speed", 1000.0)))
        if study == "static":
            rows += _sum_rows(section, sums, [("positions", "Rotor positions", "", 1.0, 0)] + STATIC_SPECS)
        elif study == "rotation":
            first = _first(sums)
            no_current = float(p.get("current", first.get("current", 0.0))) == 0.0
            t_abs = max(abs(float(first.get("torque_min", 0.0))), abs(float(first.get("torque_max", 0.0))))
            # (a mean ≈ 0 – only the cogging torque at Î = 0 – gives no meaningful percentage)
            pct = [] if no_current or abs(float(first["torque_mean"])) <= 0.01 * t_abs else [
                ("torque_ripple_pct", "Torque ripple (pk-pk / mean)", "%", 1.0, 3)]
            rows += _sum_rows(section, sums, [
                ("positions", "Rotor positions over ½ electrical period", "", 1.0, 0),
                ("positions_solved", "  … solved (the others from the winding symmetry)", "", 1.0, 0),
                ("torque_mean", "Mean torque", "Nm", 1.0, 4),
                ("torque_ripple_pp", "Torque ripple (pk-pk)", "Nm", 1.0, 4), *pct,
                ("torque_min", "Torque min", "Nm", 1.0, 4), ("torque_max", "Torque max", "Nm", 1.0, 4),
                ("psi_d", "ψ_d (mean)", "Wb", 1.0, 4), ("psi_q", "ψ_q (mean)", "Wb", 1.0, 4),
                ("i_d", "i_d", "A", 1.0, 4), ("i_q", "i_q", "A", 1.0, 4),
                ("emf_fundamental", f"Induced voltage at {n_rpm:g} rpm, phase winding (fundamental, peak)", "V", 1.0,
                 4),
                ("emf_line_fundamental", "Induced voltage, line-to-line (fundamental, peak)", "V", 1.0, 4),
                ("emf_thd_pct", "THD of the phase voltage", "%", 1.0, 3),
                ("seconds", "Solver time", "s", 1.0, 3)])
            rows.append((section, "Connection of the phase windings", dict(CONNECTIONS)[conn], ""))
            rows += _emf_limit_rows(section, sums, p, n_rpm, "load")
            rows += _cogging_rows(section, sums, p)
            if no_current:
                rows.append((section, "Note", ("Î = 0: the torque is the cogging torque of the magnets – the analysis "
                                              "Open circuit evaluates it (and the back-EMF) directly."), ""))
            rows += _hybrid_rows(section, sums)
            rows += [(section, k, v, u) for k, v, u in ctx.get("rotation_extra", [])]
        else:
            rows += _sum_rows(section, sums, [
                ("positions", "Rotor positions over ½ electrical period", "", 1.0, 0),
                ("positions_solved", "  … solved (the others from the winding symmetry)", "", 1.0, 0),
                ("cogging_pp", "Cogging torque (pk-pk)", "Nm", 1.0, 4),
                ("torque_min", "Cogging torque min", "Nm", 1.0, 4), ("torque_max", "Cogging torque max", "Nm", 1.0, 4),
                ("torque_mean", "Mean torque (should be ≈ 0)", "Nm", 1.0, 3),
                ("psi_fundamental", "No-load flux linkage ψ_0 (fundamental, peak)", "Wb", 1.0, 4),
                ("emf_fundamental", f"Back-EMF at {n_rpm:g} rpm, phase winding (fundamental, peak)", "V", 1.0, 4),
                ("emf_line_fundamental", "Back-EMF, line-to-line (fundamental, peak)", "V", 1.0, 4),
                ("emf_thd_pct", "THD of the phase back-EMF", "%", 1.0, 3),
                ("emf_harmonics", "Largest harmonics (order: % of fundamental)", "", 1.0, 3),
                ("seconds", "Solver time", "s", 1.0, 3)])
            first = _first(sums)
            if first and first.get("emf_line_fundamental") and n_rpm > 0:
                rows.append((section, "Back-EMF constant k_e (line-to-line rms per 1000 rpm)",
                             _f(first["emf_line_fundamental"] / math.sqrt(2) * 1000.0 / n_rpm), "V/krpm"))
            rows.append((section, "Connection of the phase windings", dict(CONNECTIONS)[conn], ""))
            rows += _emf_limit_rows(section, sums, p, n_rpm, "no_load")
            rows += _cogging_rows(section, sums, p)
            rows += _hybrid_rows(section, sums)
        if study != "static" and "fem3d" in sums:
            rows.append((section, "Note", MESH_NOISE_NOTE, ""))
        for n in ctx.get("study_notes", {}).get(study, []):
            rows.append((section, "Note", n, ""))
    return rows


# (symmetric positions of the AFM 3D model scatter by 2.4 % coarse, 0.4 % normal,
# 0.27 % fine; with one fixed mesh the symmetries are exact)
MESH_NOISE_NOTE = ("3D model: every rotor position is meshed anew. The scatter between these meshes (about 2 % of the "
                   "torque with the coarse mesh, 0.3 … 0.4 % with the normal and fine ones) adds to the torque ripple "
                   "and the cogging torque of the 3D model – for the ripple, compare with the 2.5D model or a finer "
                   "mesh.")


def _hybrid_rows(section: str, sums: dict) -> list[Row]:
    hyb = sums.get("hybrid", {})
    if "hybrid_torque_factor" not in hyb:
        return []
    refs = ", ".join(f"{float(a):.2f}°" for a in str(hyb.get("hybrid_reference", "")).split() if a)
    return [(section, "Hybrid: 3D correction of the 2.5D model",
             (f"torque × {hyb['hybrid_torque_factor']:.4f}, ψ_d {1e3 * hyb['hybrid_delta_psi_d']:+.2f} mWb, ψ_q "
             f"{1e3 * hyb['hybrid_delta_psi_q']:+.2f} mWb (3D at {refs} mech.)"), "")]


def loss_rows(ctx: dict) -> list[Row]:
    """Copper losses of the operating point and the power balance without iron and magnet losses."""
    s = "Losses (copper)"
    p = ctx["params"]
    cu = ctx.get("copper") or {}
    rot = _first(at_speed(ctx.get("summaries", {}).get("rotation", {}), p.get("speed")))
    st = _first(at_speed(ctx.get("summaries", {}).get("static", {}), p.get("speed")))
    op = rot or st
    if op is None or not cu or cu.get("error"):
        return []
    i = float(p.get("current", 0.0))
    r = float(cu["R_s"])
    n = float(op.get("speed", p.get("speed", 1000.0)))
    w_m = n * math.pi / 30
    p_cu = 1.5 * r * i * i
    t = float(op.get("torque_mean", math.nan))
    p_mech = t * w_m
    rows = [(s, "Phase current Î / R_s", f"{_f(i)} A / {_f(r * 1e3)} mΩ", ""),
            (s, "Copper losses P_Cu = 3/2·R_s·Î² (DC)", _f(p_cu), "W")]
    if i <= 0:  # only the magnets: the mean torque is the (numerical) mean of the cogging torque – no power
        rows.append((s, "Note", ("Î = 0: no electrical power and no efficiency at this operating point (the torque is "
                                "the cogging torque of the magnets)."), ""))
        return rows
    rows.append((s, f"Air-gap power T·ω at {n:g} rpm ({'rotation' if rot else 'single position'})", _f(p_mech), "W"))
    if p_mech > 0:
        rows.append((s, "Efficiency, copper losses only", _f(100 * p_mech / (p_mech + p_cu)), "%"))
    elif p_mech < 0:  # generator: electrical output |P| − P_Cu of the mechanical input |P|
        rows.append((s, "Efficiency as generator, copper losses only ((|P| − P_Cu) / |P|)",
                     _f(100 * (abs(p_mech) - p_cu) / abs(p_mech)), "%"))
    zp = int(ctx["pole_pairs"])
    w_e = w_m * zp
    g = math.radians(float(p.get("gamma", 0.0)))
    i_d, i_q = -i * math.sin(g), i * math.cos(g)
    if i > 0 and "psi_d" in op and "psi_q" in op:  # (summaries of earlier projects may lack them)
        u_d = r * i_d - w_e * float(op["psi_q"])
        u_q = r * i_q + w_e * float(op["psi_d"])
        pf = math.cos(math.atan2(u_q, u_d) - math.atan2(i_q, i_d))
        u = math.hypot(u_d, u_q)
        rows.append((s, "Phase voltage (fundamental, peak) / power factor cos φ", f"{_f(u)} V / {_f(pf)}", ""))
        v_lim = voltage_limit(p)
        if v_lim is not None:
            rows.append(voltage_limit_row(s, p))
            if u > v_lim:
                rows.append((s, WARN, (f"The phase voltage U = {u:.0f} V exceeds the voltage limit Û = {v_lim:.0f} V: "
                                      f"the inverter cannot drive this operating point at {n:g} rpm. Lower the speed, "
                                      "weaken the field (larger current angle γ) or reduce the turns."), ""))
    rows.append((s, "Note", ("Iron losses and the eddy-current losses of the magnets are not computed for the axial- and "
                            "transverse-flux machines: the efficiency includes the copper losses only."), ""))
    return rows


def fluxmap_rows(fm, seconds: float | None, model: str) -> list[Row]:
    s = "Flux maps"
    rows: list[Row] = []
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    add("Field model", model)
    add("Rotor position", _f(fm.rotor_angle_mech), "° mech.")
    add("Grid", fm.grid_description())
    add("Rotor", fm.rotor_note)
    if seconds:
        add("Solver time", _f(seconds), "s")
    add("No-load flux ψ_d0 (magnets)", _f(fm.psi_d0), "Wb")
    add("Cogging torque at this position" if fm.rotor_span_el == 0 else "Mean torque at no load (≈ 0)", _f(fm.torque0),
        "Nm")
    for frac in (0.25, 0.5, 0.75, 1.0):
        r = fm.mtpa_at(frac * fm.i_rated)
        lv = f"Î = {_f(r['current'])} A"
        add(f"{lv}: MTPA angle γ", _f(r["gamma"]), "° el.")
        add(f"{lv}: MTPA torque", _f(r["torque"]), "Nm")
        add(f"{lv}: torque per current", _f(r["kt"]), "Nm/A")
        add(f"{lv}: L_d / L_q at MTPA", mtpa_ld_text(r), "mH")
        add(f"{lv}: power factor at MTPA (R = 0)", _f(r["power_factor"]))
    _psi, l_d, l_q = apparent_inductances(fm)
    add("L_d at i_d = −Î / L_q at i_q = Î (apparent)", f"{_f(l_d * 1e3)} / {_f(l_q * 1e3)}", "mH")
    if l_d > 0:
        add("Saliency ratio L_q / L_d (apparent, at Î)", _f(l_q / l_d))
    add("Characteristic current ψ_d0/L_d", _f(fm.characteristic_current()), "A")
    add("Note", "Torque of the maps from the fluxes, T = 3/2·p·(ψ_d·i_q − ψ_q·i_d) (MTPA, torque–speed); the "
                "Maxwell-stress torque of the solutions is the 'torque' map.")
    return rows


def sweep_rows(sw, seconds: float | None, model: str) -> list[Row]:
    s = "Current angle sweep at Î_max (torque–speed, fast)"
    r = sw.mtpa_at()
    rows = [(s, "Field model", model, ""), (s, "Rotor position", _f(sw.rotor_angle_mech), "° mech."),
            (s, "Angles γ", f"{len(sw.gammas)} ({_f(sw.gammas.min())} … {_f(sw.gammas.max())}) + no load", "° el.")]
    if seconds:
        rows.append((s, "Solver time", _f(seconds), "s"))
    rows += [(s, "No-load flux ψ_d0 (magnets)", _f(sw.psi_d0), "Wb"),
             (s, "Cogging torque at this position", _f(sw.torque0), "Nm"),
             (s, f"Î = {_f(sw.i_rated)} A: MTPA angle γ", _f(r["gamma"]), "° el."),
             (s, "MTPA torque", _f(r["torque"]), "Nm"), (s, "Torque per current", _f(r["kt"]), "Nm/A"),
             (s, "L_d / L_q at MTPA", mtpa_ld_text(r), "mH"),
             (s, "L_d at i_d = −Î / L_q at i_q = Î (apparent)",
              "{} / {}".format(*(_f(x * 1e3) for x in apparent_inductances(sw)[1:])), "mH"),
             (s, "Power factor at MTPA (R = 0)", _f(r["power_factor"]), "")]
    return rows


def torque_speed_rows(ts, error: str = "") -> list[Row]:
    s = "Torque–speed estimate"
    if ts is None:
        return [(s, "Error", error, "")] if error else []
    rows = [(s, "Method", ts.method, ""),
            (s, f"Voltage limit ({voltage_limit_label(ts.connection)}, phase winding peak, {ts.connection})",
             _f(ts.v_max), "V"),
            (s, "Current limit Î (phase winding) / line current",
             f"{_f(ts.i_max)} / {_f(ts.i_max * line_current_factor(ts.connection))}", "A"),
            (s, "Phase resistance", _f(ts.r_phase), "Ω"), (s, "Base speed", _f(ts.base_speed), "rpm"),
            (s, "Torque below base speed", _f(ts.base_torque), "Nm"),
            (s, "Power at base speed", _f(ts.base_torque * ts.base_speed * math.pi / 30 / 1e3), "kW"),
            (s, "Maximum power", _f(ts.max_power / 1e3), "kW"),
            (s, "Speed at maximum power", _f(ts.speed_at_max_power), "rpm"),
            (s, "Highest speed with torque > 0", _f(ts.max_speed), "rpm")]
    rows += [(s, "Note", n, "") for n in ts.notes]
    return rows


def demag_rows(res, ev, dmap=None, model: str = "") -> list[Row]:
    s = "Demagnetisation check"
    if res is None or ev is None:
        return []
    d = ev.data
    rows: list[Row] = []
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    if model:
        add("Field model", model)
    add("Magnet grade", d.label)
    add("Magnet temperature (solutions) / max. working temperature", f"{_f(res.temp)} / {_f(d.tw_max)}", "°C")
    add("H_cJ at 20 °C / at the magnet temperature", f"{_f(d.hcj20 / 1e3)} / {_f(d.hcj(res.temp) / 1e3)}", "kA/m")
    add(f"Knee field H_k = {d.knee:g}·H_cJ", _f(ev.hk / 1e3), "kA/m")
    add("Rotor positions of the check", f"{len(res.rotor_angles)}")
    sc = res.short_circuit
    if sc is not None:
        add("Short circuit: method", sc.label)
        add("Short circuit: speed / R_s", f"{_f(sc.speed_rpm)} / {_f(sc.r_phase * 1e3)}", "rpm / mΩ")
        add("Short circuit: before the fault i_d / i_q", f"{_f(sc.i_d0)} / {_f(sc.i_q0)}", "A")
        add("Short circuit: peak i_d / i_q (most demagnetising)", f"{_f(sc.peak_id)} / {_f(sc.peak_iq)}", "A")
        add("Short circuit: largest |i| / steady i_d", f"{_f(sc.peak_abs)} / {_f(sc.steady_id)}", "A")
        for n in sc.notes:
            add("Note", n)
    for c in ev.cases:
        add(f"{c.label}: i_d / i_q", f"{_f(c.i_d)} / {_f(c.i_q)}", "A")
        add(f"{c.label}: minimum margin H_∥ + H_k", _f(c.min_margin / 1e3), "kA/m")
        add(f"{c.label}: demagnetised magnet volume (tolerated {_f(100 * c.tolerance)} %)", _f(100 * c.demag_share),
            "%")
        add(f"{c.label}: critical current (> {_f(100 * c.tolerance)} % demagnetised)",
            f"{_f(c.crit_factor)} × |i| = {_f(c.crit_current)}", "A")
        add(f"{c.label}: result", "safe" if c.safe else "DEMAGNETISED")
    if dmap is not None and ev.map_share is not None:
        share = ev.map_share
        inside = dmap.currents <= dmap.i_rated * (1 + 1e-9)
        add("d-q map: current range / grid", f"0 … {_f(float(dmap.currents.max()))} A, {len(dmap.currents)} × "
                                             f"{len(dmap.gammas)} (γ = {_f(float(dmap.gammas.min()))} … "
                                             f"{_f(float(dmap.gammas.max()))}°)")
        add("d-q map: largest demagnetised share within |i| ≤ Î / in the map",
            f"{_f(100 * float(share[inside].max()))} / {_f(100 * float(share.max()))}", "%")
        j = int(np.argmin(np.abs(dmap.gammas - 90.0)))
        add(f"d-q map: critical current at γ = {_f(float(dmap.gammas[j]))}° (> {_f(100 * ev.tolerance)} %)",
            _f(float(ev.map_critical[j])), "A")
    for n in res.notes + ev.notes:
        add("Note", n)
    add("Note", "Linear magnets: the check finds the onset of irreversible demagnetisation (H_∥ < −H_k); the critical "
                "current between the solutions and over the temperature is a linear estimate.")
    return rows


def mechanics_rows(mr, ev: dict | None) -> list[Row]:
    s = "Mechanics – centrifugal load"
    if mr is None or ev is None:
        return []
    rows: list[Row] = []
    add = lambda name, value, unit="": rows.append((s, name, value, unit))
    add("Evaluation speed (overspeed × n_max)", _f(ev["speed_rpm"]), "rpm")
    add("Model", f"axisymmetric {'rotor discs' if mr.kind == 'disc' else 'rotor ring'} ({mr.label}), plane stress, "
                 "Lamé")
    if not mr.parts:
        add("Note", "No rotor part with back iron to assess.")
    for name, d in ev["parts"].items():
        add(f"Max. von Mises – {name}", _f(d["max"] / 1e6), "MPa")
        add("  at radius", _f(d["radius"]), "mm")
        add("  hoop stress (max)", _f(d["hoop_max"] / 1e6), "MPa")
    if mr.parts:
        add("Yield strength of the lamination", _f(ev["yield"] / 1e6), "MPa")
        add("Safety factor (yield / max. stress)", _f(ev["safety"]))
        add("Speed at which the lamination yields", _f(ev["yield_speed"]), "rpm")
        growth = ev["growth"] * 1e6
        if mr.gap_radial:
            closes = (growth > 0) != bool(mr.outer)  # an inner rotor grows into the gap, an outer one away
            add(f"Radial growth of the rotor surface at the air gap ({'closes' if closes else 'opens'} it)",
                _f(abs(growth)), "µm")
            add("  in % of the air gap", _f(abs(ev["growth_gap_pct"])), "%")
        else:
            add("Radial growth at the outer edge (along the axial air gap)", _f(growth), "µm")
    for name, kind, stress, where in ev["bond"]:
        label = {"shear": "shear stress", "tension": "tensile stress", "pressure": "contact pressure"}[kind]
        add(f"{name}: {label} ({where})", _f(stress / 1e6), "MPa")
    for n in mr.notes:
        add("Note", n)
    return rows


def all_rows(ctx: dict) -> list[Row]:
    """Every section of the 3D machine classes (``ctx``: see :meth:`torqueforge3d.results3d.Flux3dResultsView`)."""
    from torqueforge.core import stale_notice
    from torqueforge.femm.report import drop_empty_headings

    rows = model_rows(ctx) + constants_rows(ctx) + study_rows(ctx) + loss_rows(ctx)
    if ctx.get("stale"):  # stored results of other inputs: left out (the same notice as the status line)
        rows.insert(0, ("Model", "Warning", stale_notice(ctx["stale"]), ""))
    ex = ctx.get("extras")
    model = lambda part: (getattr(ex, "models", None) or {}).get(part) or getattr(ex, "model", "")
    if ex is not None and ex.fluxmap is not None:
        rows += fluxmap_rows(ex.fluxmap, ex.seconds.get("fluxmap"), model("fluxmap"))
    if ex is not None and ex.angle_sweep is not None:
        rows += sweep_rows(ex.angle_sweep, ex.seconds.get("angle_sweep"), model("angle_sweep"))
    rows += torque_speed_rows(ctx.get("torque_speed"), ctx.get("torque_speed_error", ""))
    if ex is not None and ex.demag is not None:
        rows += demag_rows(ex.demag, ctx.get("demag_eval"), ex.demag_map, model("demag"))
    rows += mechanics_rows(ctx.get("mech"), ctx.get("mech_eval"))
    for sec, notes in (ctx.get("section_notes") or {}).items():
        rows += [(sec, "Note", n, "") for n in notes]
    return drop_empty_headings(rows)
