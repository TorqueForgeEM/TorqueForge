"""What to look at before a run although it can be solved: an operating point outside the drive limits, a load profile the
machine cannot follow. Texts for any front end (plain, one per finding); problems that block a run: ``Session.check``."""

from __future__ import annotations

import math

from .. import core
from ..femm.model import FIELD_WOUND_TYPES, field_range_problem
from ..femm.settings import PM_TYPES
from ..winding import phase_voltage_limit
from .derived import copper

_ABOVE = 1 + 1e-9  # (rounding of coupled inputs)


def operating_point_warnings(inp: dict, field_area: float | None = None) -> list[str]:
    """The single operating point against the drive limits (Î > Î_max, I_f outside its range, n > n_max), no current
    (Î = 0: the rotation then gives the cogging torque – the open-circuit analysis evaluates it), a field voltage the DC
    link cannot supply. ``field_area``: conductor cross-section of the field winding (default: of the inputs)."""
    from ..femm.report import no_current_note
    from ..waveform import CurrentWaveform

    tid, exc, op = inp["type_id"], core.excitation_values(inp), inp["operating"]
    out = []
    i_pk, i_max = float(exc.get("current_peak", 0.0)), float(exc.get("current_max", 0.0))
    try:
        wave = CurrentWaveform.from_values(exc)
    except ValueError:
        wave = CurrentWaveform()
    k_peak = wave.stats()["peak"] if wave.kind != "sine" and not wave.problems() else 1.0
    if i_max > 0 and i_pk > i_max * _ABOVE:
        out.append(f"Î = {i_pk:g} A is above the drive limit Î_max = {i_max:g} A.")
    elif i_max > 0 and i_pk * k_peak > i_max * _ABOVE:  # (a waveform whose peak is above Î)
        out.append(f"The peak of the current waveform, {i_pk * k_peak:.4g} A, is above the drive limit "
                   f"Î_max = {i_max:g} A.")
    wound = tid in FIELD_WOUND_TYPES
    f_op, f_min = float(exc.get("field_current", 0.0)), float(exc.get("field_current_min", 0.0) or 0.0)
    i_f, i_f_max = abs(f_op), float(exc.get("field_current_max", 0.0))
    if wound and i_f_max > 0 and i_f > i_f_max * _ABOVE:
        out.append(f"I_f = {i_f:g} A is above the field current limit I_f,max = {i_f_max:g} A (the maps end there: the "
                   "operating point lies outside them).")
    if wound:  # the minimum field current: its limits, and an operating point below it
        problem = field_range_problem(tid, exc)
        if problem:
            out.append(problem)
        elif i_f <= i_f_max * _ABOVE and f_op < f_min - 1e-9 * max(i_f_max, 1e-12):
            out.append(f"I_f = {f_op:g} A is below the minimum field current I_f,min = {f_min:g} A (the maps start "
                       "there: the operating point lies outside them).")
    n, n_max = float(op.get("speed_rpm", 0.0)), float(op.get("n_max", 0.0))
    if n_max > 0 and n > n_max * _ABOVE:
        out.append(f"The speed {n:g} rpm is above the maximum speed n_max = {n_max:g} rpm.")
    if i_pk == 0 and not (wound and i_f != 0):
        out.append(no_current_note(tid in PM_TYPES))
    if wound:
        out += _field_voltage(inp, i_f, max(i_f_max, abs(f_min)), field_area)
    return out


def _field_voltage(inp: dict, i_f: float, i_top: float, area: float | None) -> list[str]:
    """A field converter fed from the DC link: |R_f·I_f| of the operating point and of the current range (``i_top``)."""
    if area is None:
        try:
            geom = core.femm_geom(inp)
        except Exception:  # noqa: BLE001 – invalid geometry: said by Session.check
            return []
        area = core.conductor_areas(inp["type_id"], geom, core.excitation_values(inp), core.layout_of(inp))["field"]
    r_f, u_dc = (copper(inp).get("R_f") if area > 0 else None), float(inp["operating"].get("u_dc", 0.0))
    if r_f is None or not math.isfinite(r_f) or u_dc <= 0:
        return []
    for what, current in (("|I_f|", i_f), ("max |I_f| of I_f,min … I_f,max", i_top)):
        if r_f * current > u_dc * _ABOVE:
            return [(f"The field voltage at {what} = {current:g} A, |R_f·I_f| = {r_f * current:.4g} V "
                     f"(P_f = {r_f * current ** 2:.4g} W), is above U_dc = {u_dc:g} V – a field converter fed from the DC "
                     "link cannot supply it.")]
    return []


def electrical_limit(inp: dict, torque_speed=None) -> tuple[float, float | None]:
    """``(S = 3/2·Û·Î_max [VA], torque at Î_max [Nm] or None)``: Û the voltage limit of a phase winding from U_dc and the
    connection, Î_max the drive current limit; the torque: of a torque–speed result."""
    try:
        exc = core.excitation_values(inp)
        v_max = phase_voltage_limit(float(inp["operating"]["u_dc"]), exc.get("connection", "star"))
        s_max = 1.5 * v_max * float(exc.get("current_max", exc["current_peak"]))
    except (KeyError, TypeError, ValueError):
        return 0.0, None
    if torque_speed is None:
        return s_max, None
    base = torque_speed.base_torque
    return s_max, float(base) if math.isfinite(base) else float(max(torque_speed.torque))


def load_profile_warnings(inp: dict, profile, torque_speed=None) -> list[str]:
    """Where the load ``profile`` (``loadprofile.LoadProfile``) asks for more than the maximum speed or the electrical
    limit of the machine."""
    from ..loadprofile import electrical_check

    out = []
    n_max = float(inp["operating"].get("n_max", 1e9))
    top = float(profile.speed_rpm.max(initial=0.0))
    if top > n_max * _ABOVE:
        t_above = float(profile.dt[profile.speed_rpm > n_max * _ABOVE].sum())
        out.append(f"The load profile reaches {top:.0f} rpm – above the maximum speed of the machine n_max = {n_max:.0f} "
                   f"rpm (Operating Point › Drive Limits) for {t_above:.0f} s of {profile.duration:.0f} s. Raise n_max, or "
                   "lower the gear ratio / the profile speed; the efficiency map ends at n_max, the points above it have "
                   "no operating point – they are not evaluated (reported with their time share).")
    s_max, t_cur = electrical_limit(inp, torque_speed)
    chk = electrical_check(profile, s_max, t_cur) if s_max > 0 else None
    if chk is not None and chk["mask"].any():
        limit = (f"the torque at Î_max ({t_cur:.1f} Nm) or S = 3/2·Û·Î_max = {s_max / 1e3:.3g} kVA"
                 if t_cur is not None else f"S = 3/2·Û·Î_max = {s_max / 1e3:.3g} kVA")
        later = "" if t_cur is not None else " The torque at Î_max is checked as well once a torque–speed result exists."
        out.append(f"The load profile exceeds the electrical limit of the machine for {chk['time']:.0f} s of "
                   f"{profile.duration:.0f} s: it needs up to {chk['p_peak'] / 1e3:.3g} kW, the limit is {limit} (Û from "
                   f"U_dc and the connection, Î_max the drive limit). Raise U_dc or Î_max, or lower load.{later}")
    return out
