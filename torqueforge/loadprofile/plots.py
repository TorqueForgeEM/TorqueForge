"""Graphs of a load profile and of the losses along it (``loadprofile.ProfileResult``), and the overlay of the
profile on the torque–speed curve and the efficiency map."""

from __future__ import annotations

import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from . import LOSS_LABELS


def _cell_cmap(name: str):
    """Colour map of the binned maps (time / loss energy per cell). Light theme: ``name``. Dark theme: the same
    colours ending bright at the largest cell, without the dark end – the empty cells (not drawn) show the dark
    background and must not look like the largest one."""
    from matplotlib.colors import ListedColormap, to_rgb

    r, g, b = to_rgb(matplotlib.rcParams["axes.facecolor"])
    if 0.2126 * r + 0.7152 * g + 0.0722 * b >= 0.5:
        return name
    base = matplotlib.colormaps[name.removesuffix("_r") if name.endswith("_r") else name + "_r"]
    return ListedColormap(base(np.linspace(0.2, 1.0, 256)), name=f"{name}_dark")

# as the total loss breakdown: copper orange / brown, iron grey, magnets green, sleeve violet, wedges teal
LOSS_COLORS = {"p_cu": "#D97706", "p_field": "#B45309", "p_fe": "#64748B", "p_pm": "#16A34A", "p_sleeve": "#7C3AED",
               "p_wedge": "#0891B2", "p_fw": "#DB2777"}
AC_COLOR = "#FDBA74"  # the AC part of the stator copper (lighter than its DC part)
PROFILE_COLOR = "#E11D48"


def scatter_profile(ax, n, y, inside, outside, label: str = "load profile", beyond: str = "beyond the limit",
                    zorder: int = 5) -> None:
    """The operating points of a load profile: within the limits black × (the text colour of the theme), beyond
    them red dots."""
    if inside.any():
        ax.scatter(n[inside], y[inside], s=12, marker="x", linewidths=0.7, color=matplotlib.rcParams["text.color"],
                   alpha=0.75, zorder=zorder, label=f"{label} – within the limits" if outside.any() else label)
    if outside.any():
        ax.scatter(n[outside], y[outside], s=14, color=PROFILE_COLOR, edgecolors="white", linewidths=0.3,
                   zorder=zorder + 1, label=f"{label} – {beyond}")


INFEASIBLE_COLOR = "#DC2626"


def _components(res) -> list[str]:
    return [k for k in LOSS_LABELS if np.any(np.nan_to_num(res.losses.get(k, 0.0)) > 1e-9)]


def _infeasible(res) -> np.ndarray:
    """bool per sample: no operating point of the machine – not evaluated."""
    mask = getattr(res, "infeasible", None)
    return np.asarray(mask, dtype=bool) if mask is not None else np.zeros(len(res.profile.time), dtype=bool)


def shade_infeasible(ax, res, label: bool = True) -> None:
    """The time spans without an operating point of the machine (not evaluated) as red bands, with their time."""
    mask = _infeasible(res)
    if not mask.any():
        return
    t = res.profile.time
    mid = np.r_[t[0], (t[:-1] + t[1:]) / 2, t[-1]]  # every sample stands for the time between its neighbours' midpoints
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    total = float(np.sum(res.profile.dt[mask]))
    for k, (a, b) in enumerate(zip(edges[::2], edges[1::2], strict=True)):
        ax.axvspan(mid[a], mid[b], color=INFEASIBLE_COLOR, alpha=0.18, lw=0, zorder=3,
                   label=f"no operating point – not evaluated ({total:.0f} s)" if label and k == 0 else None)


def _infeasible_title(res) -> str:
    e = res.energies
    share = 100.0 - float(e.get("share_evaluated", 100.0))
    return f"\n{share:.1f} % of the profile not evaluated: no operating point of the machine" if share > 0 else ""


def plot_profile_time(fig: Figure, profile) -> None:
    """Machine speed and torque over time (drive cycle: the vehicle speed above)."""
    rows = 3 if profile.vehicle_speed_kmh is not None else 2
    axes = fig.subplots(rows, 1, sharex=True)
    k = 0
    if profile.vehicle_speed_kmh is not None:
        axes[0].plot(profile.time, profile.vehicle_speed_kmh, color="C0")
        axes[0].set_ylabel("Vehicle speed [km/h]")
        k = 1
    axes[k].plot(profile.time, profile.speed_rpm, color="C0")
    axes[k].set_ylabel("Machine speed [rpm]")
    axes[k + 1].plot(profile.time, profile.torque, color=PROFILE_COLOR, lw=1)
    axes[k + 1].axhline(0.0, color="#6B7280", lw=0.6)
    axes[k + 1].set_ylabel("Shaft torque [Nm]")
    axes[-1].set_xlabel("Time [s]")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(f"Load profile – {profile.name} (T_rms = {profile.rms_torque():.1f} Nm, "
                      f"{profile.duration:.0f} s)", fontsize=10)


def plot_profile_map(fig: Figure, profile, n_max: float | None = None, limit=None, electrical=None) -> None:
    """The load profile as a speed–torque map: the time spent per cell (shaded) and every operating point, with the
    maximum speed n_max, – from the last results – the torque limit of the machine (``limit``: (speed [rpm],
    torque [Nm])) and the electrical limit (``electrical``: (S = 3/2·Û·Î [W], torque at Î [Nm] or None), see
    :func:`torqueforge.loadprofile.electrical_limit_torque`) with the points beyond it marked."""
    from . import electrical_check, electrical_limit_torque

    ax = fig.add_subplot()
    n, tq = np.abs(profile.speed_rpm), profile.torque
    moving = (n > 1e-9) | (np.abs(tq) > 1e-9)
    n_hi = max(float(n.max(initial=0.0)), float(n_max or 0.0), 1.0)
    t_lo, t_hi = min(float(tq.min(initial=0.0)), 0.0), max(float(tq.max(initial=0.0)), 1e-6)
    if limit is not None:
        t_hi = max(t_hi, float(np.nanmax(limit[1], initial=0.0)))
    if moving.any():
        h, xe, ye = np.histogram2d(n[moving], tq[moving], bins=(30, 30),
                                   range=((0, n_hi * 1.02), (t_lo * 1.05 - 1e-6, t_hi * 1.05)),
                                   weights=profile.dt[moving])
        h = np.where(h > 0, h, np.nan)
        mesh = ax.pcolormesh(xe, ye, h.T, cmap=_cell_cmap("Blues"), shading="flat", alpha=0.85)
        fig.colorbar(mesh, ax=ax, label="Time per Cell [s]")
    outside = np.zeros(len(n), dtype=bool)
    beyond = []
    limit_text = ""
    if limit is not None:
        ax.plot(limit[0], limit[1], color=matplotlib.rcParams["text.color"], lw=1.4, zorder=5,
                label="torque limit (last results)")
        if t_lo < 0:
            ax.plot(limit[0], -np.asarray(limit[1]), color=matplotlib.rcParams["text.color"], lw=1.0, ls=":",
                    zorder=5, label="mirrored for braking")
            t_lo = min(t_lo, -float(np.nanmax(limit[1], initial=0.0)))  # the mirrored limit in view
    if electrical is not None:
        s_max, t_cur = electrical
        nn = np.linspace(0.0, n_hi * 1.04, 300)
        tl = electrical_limit_torque(nn, s_max, t_cur)
        cap = t_hi * 1.12 if t_cur is None else max(t_cur, t_hi) * 1.12
        tl = np.minimum(tl, cap * 2)  # (the hyperbola at zero speed)
        limit_text = (f"{'torque at Î, then ' if t_cur is not None else ''}3/2·Û·Î_max = {s_max / 1e3:.3g} kVA "
                      f"(cos φ = 1)")
        ax.plot(nn, tl, color="C1", lw=1.4, ls="--", zorder=5,
                label="electrical limit")
        if t_lo < 0:
            ax.plot(nn, -tl, color="C1", lw=1.0, ls="--", zorder=5)
        chk = electrical_check(profile, s_max, t_cur)
        if chk["mask"].any():
            outside |= chk["mask"]
            beyond.append("electrical limit")
        t_hi = max(t_hi, min(float(np.max(tl)), cap))
    if n_max:
        over = float(n.max(initial=0.0)) > n_max * (1 + 1e-9)
        if over:
            outside |= n > n_max * (1 + 1e-9)
            beyond.append("n_max")
        ax.axvline(n_max, color="#DC2626" if over else "#6B7280", lw=1.4, ls="--", zorder=6,
                   label=f"n_max = {n_max:.0f} rpm" + (" – exceeded" if over else ""))
    outside &= moving
    t_out = float(profile.dt[outside].sum())
    scatter_profile(ax, n, tq, moving & ~outside, outside, "operating points",
                    f"beyond the {' / '.join(beyond)} ({t_out:.0f} s)" if beyond else "", zorder=7)
    ax.axhline(0.0, color="#6B7280", lw=0.6)
    ax.set_xlim(0, n_hi * 1.04)
    ax.set_ylim(t_lo * 1.08 - (1e-6 if t_lo == 0 else 0), t_hi * 1.12)
    ax.set(xlabel="Speed [rpm]", ylabel="Shaft Torque [Nm]")
    ax.set_title(f"Operating points\n{profile.name}: {len(profile.time)} points, {profile.duration:.0f} s, "
                 f"T_rms = {profile.rms_torque():.1f} Nm" + (f"\nElectrical limit: {limit_text}" if limit_text else ""),
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best", framealpha=0.85)  # (not over the points)


def _cycle_title(name: str, t, v) -> str:
    dist = float(np.trapezoid(v, t) / 3600.0) if len(t) > 1 else 0.0
    dur = float(t[-1] - t[0]) if len(t) else 0.0
    return (f"{name.replace(' – ', chr(10), 1)}: {dist:.2f} km, {dur:.0f} s, v_max = {float(np.max(v, initial=0.0)):.1f} km/h, "
            f"mean {3600.0 * dist / max(dur, 1e-9):.1f} km/h")


def plot_drive_cycle(fig: Figure, profile, preview=None) -> None:
    """The drive cycle of a load profile: vehicle speed and acceleration over time. ``preview``: (name, time [s],
    speed [km/h]) of another cycle – drawn in colour, the cycle in use grey behind it."""
    t, v = profile.time, profile.vehicle_speed_kmh
    ax, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2, 1)})
    accel = lambda tt, vv: np.gradient(vv / 3.6, tt) if len(tt) > 1 else np.zeros(len(tt))
    if preview is not None:
        name, tp, vp = preview
        ax.plot(t, v, color="#9CA3AF", lw=1.0, alpha=0.8, label=f"in use: {profile.name}")
        ax2.plot(t, accel(t, v), color="#9CA3AF", lw=0.8, alpha=0.8)
        ax.plot(tp, vp, color="C0", lw=1.2, label=f"preview: {name}")
        ax.fill_between(tp, 0, vp, color="C0", alpha=0.12)
        ax2.plot(tp, accel(tp, vp), color="C1", lw=0.9)
        ax.legend(fontsize=8, loc="upper right")
        title = _cycle_title(name, tp, vp) + " (preview)"
    else:
        ax.plot(t, v, color="C0", lw=1.1)
        ax.fill_between(t, 0, v, color="C0", alpha=0.12)
        ax2.plot(t, accel(t, v), color="C1", lw=0.9)
        title = _cycle_title(profile.name, t, v)
    ax.set_ylabel("Vehicle Speed [km/h]")
    ax2.axhline(0.0, color="#6B7280", lw=0.6)
    ax2.set_ylabel("Acceleration [m/s²]")
    ax2.set_xlabel("Time [s]")
    for x in (ax, ax2):
        x.grid(alpha=0.3)
    ax.set_title(title, fontsize=10)


STACK_COLORS = ("C0", "C1", "C2", "C3", "C4", "C5", "C7")


def default_stack(profile) -> list[list[str]]:
    """The stacked plots shown first: machine speed and shaft torque."""
    return [["speed"], ["torque"]]


def plot_profile_stack(fig: Figure, profile, res=None, rows=None, controls: bool = False) -> list:
    """Quantities over the time of the load profile in stacked plots – ``rows``: one list of quantity keys per plot
    (:func:`torqueforge.loadprofile.series_quantities`; an empty list: an empty plot); quantities of a second unit in a
    plot on its right axis. ``controls``: a band above every plot kept free (the buttons of the GUI at its right end),
    the title above them all. Returns the axes of the plots (top to bottom)."""
    from . import profile_series, series_quantities

    qs = series_quantities(profile, res)
    rows = [[k for k in row if k in qs] for row in (rows or default_stack(profile))]
    axes = fig.subplots(len(rows), 1, sharex=True, squeeze=False)[:, 0]
    t = profile.time
    k_color = 0
    for ax, row in zip(axes, rows, strict=True):
        if controls:
            ax.set_title(" ", loc="right", fontsize=13)  # (room for the buttons of the plot)
        if not row:
            ax.text(0.5, 0.5, "No signal yet – choose one with “Signals ▾” at the top right", ha="center",
                    va="center", transform=ax.transAxes, color="#6B7280", fontsize=9)
            ax.set_yticks([])
            ax.grid(alpha=0.3)
            continue
        units = list(dict.fromkeys(qs[k][1] for k in row))
        right = ax.twinx() if len(units) > 1 else None
        side = {u: (ax if i == 0 or right is None else right) for i, u in enumerate(units)}
        lines = []
        for key in row:
            label, unit = qs[key]
            a = side[unit]
            color = LOSS_COLORS.get(key) or (matplotlib.rcParams["text.color"] if key == "p_loss"
                                             else STACK_COLORS[k_color % len(STACK_COLORS)])
            lines += a.plot(t, profile_series(profile, res, key), lw=1.0, color=color,  # losses: their colours
                            label=f"{label} [{unit}]" if unit not in ("", "-") else label)
            k_color += 1
        for u, a in ((units[0], ax), *(((u, right) for u in units[1:2]) if right is not None else ())):
            a.set_ylabel(f"[{u}]" if len(row) > 1 or u in ("", "-") else f"{qs[row[0]][0]} [{u}]")
        if right is not None and len(units) > 2:
            right.set_ylabel(" / ".join(f"[{u}]" for u in units[1:]))
        lo = min(float(np.nanmin(ln.get_ydata(), initial=0.0)) for ln in lines)
        if lo < 0:
            ax.axhline(0.0, color="#6B7280", lw=0.6)
        if res is not None:
            shade_infeasible(ax, res, label=ax is axes[0])
            if ax is axes[0] and _infeasible(res).any():
                lines += [h for h, lab in zip(*ax.get_legend_handles_labels(), strict=True)
                          if lab.startswith("no operating point")]
        if len(row) > 1 or len(lines) > len(row):
            ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time [s]")
    if not any(rows) and len(t) > 1:  # only empty plots: still the time of the profile
        axes[0].set_xlim(float(t[0]), float(t[-1]))
    title = f"Load profile – {profile.name} ({profile.duration:.0f} s)" + (_infeasible_title(res) if res is not None
                                                                          else "")
    if controls:  # (a line of its own: the band above the first plot holds its buttons)
        fig.suptitle(title, fontsize=10)
    else:
        axes[0].set_title(title, fontsize=10)
    return list(axes)


def plot_profile_losses(fig: Figure, res) -> None:
    """The losses by component over time (stacked) and the loss energy accumulated."""
    ax = fig.add_subplot()
    t = res.profile.time
    keys = _components(res)
    ax.stackplot(t, *[res.losses[k] for k in keys], labels=[LOSS_LABELS[k] for k in keys],
                 colors=[LOSS_COLORS[k] for k in keys], alpha=0.85, lw=0)
    ax.set(xlabel="Time [s]", ylabel="Losses [W]")
    shade_infeasible(ax, res)
    ax2 = ax.twinx()
    cum = np.cumsum(np.nan_to_num(res.losses["p_loss"]) * res.profile.dt) / 3600.0  # (not evaluated: no energy)
    ax2.plot(t, cum, color=matplotlib.rcParams["text.color"], lw=1.4, label="loss energy (evaluated samples)"
             if _infeasible(res).any() else "loss energy")
    ax2.set_ylabel("Loss energy [Wh]")
    ax2.set_ylim(bottom=0)
    lines = ax.get_legend_handles_labels()
    l2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + l2[0], lines[1] + l2[1], fontsize=8, loc="upper left")
    e = res.energies
    ax.set_title(f"Losses over time – {res.profile.name}: {e['E_loss']:.1f} Wh in total, mean {e['mean_loss']:.0f} W"
                 + _infeasible_title(res), fontsize=10)
    ax.grid(alpha=0.3)


def plot_profile_energy(fig: Figure, res) -> None:
    """The loss energy accumulated over the profile, stacked by component (as the losses over time); the spans
    without an operating point (not evaluated) marked."""
    ax = fig.add_subplot()
    t, w = res.profile.time, res.profile.dt / 3600.0
    keys = _components(res)
    ax.stackplot(t, *[np.cumsum(np.nan_to_num(res.losses[k]) * w) for k in keys], labels=[LOSS_LABELS[k] for k in keys],
                 colors=[LOSS_COLORS[k] for k in keys], alpha=0.85, lw=0)
    shade_infeasible(ax, res)
    ax.set(xlabel="Time [s]", ylabel="Loss energy [Wh]")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], fontsize=8, loc="upper left")  # in the order of the stack, top first
    e = res.energies
    extra = f", {e['wh_per_km']:.1f} Wh/km" if "wh_per_km" in e else ""
    ax.set_title(f"Loss energy over time – {res.profile.name}: {e['E_loss']:.1f} Wh, cycle efficiency "
                 f"{e['eta_cycle']:.2f} %{extra}" + _infeasible_title(res), fontsize=10)
    ax.grid(alpha=0.3)


def plot_profile_breakdown(fig: Figure, res) -> None:
    """Loss energy by component, as the total loss breakdown of a rotation: bars with energy and share (and the split
    into motoring / generating / no load), a donut of the shares."""
    from ..femm.plots import GROUP_COLORS, plot_breakdown

    keys = [k for k in _components(res) if k != "p_loss"]
    pm, w = res.p_mech, res.profile.dt / 3600.0
    ok = ~_infeasible(res)  # (the samples without an operating point are not evaluated)
    running = np.abs(res.profile.speed_rpm) > 1e-9
    parts, notes = {}, {}
    for k in keys:
        name = LOSS_LABELS[k]
        parts[name] = float(np.sum((w * res.losses[k])[ok]))
        split = [(lab, float(np.sum(w[m] * res.losses[k][m]))) for lab, m in
                 (("mot.", ok & (pm > 0)), ("gen.", ok & (pm < 0)), ("no load", ok & (pm == 0) & running),
                  ("standstill", ok & (pm == 0) & ~running))]
        notes[name] = " · ".join(f"{lab} {v:.1f}" for lab, v in split if v > 0.05)
    colors = {LOSS_LABELS[k]: LOSS_COLORS[k] for k in keys} | {"Copper": LOSS_COLORS["p_cu"]}
    ac = res.losses.get("p_cu_ac")
    name = LOSS_LABELS["p_cu"]
    if ac is not None and name in parts:  # AC winding losses: the stator copper as DC + AC
        e_ac = float(np.sum((w * np.nan_to_num(ac))[ok]))
        if e_ac > 0:
            dc = {"p": res.losses["p_cu"] - np.nan_to_num(ac), "lab": f"{name} DC"}
            split_parts, split_notes = {}, {}
            for k, v in parts.items():
                if k != name:
                    split_parts[k], split_notes[k] = v, notes[k]
                    continue
                for lab, x in ((dc["lab"], dc["p"]), (f"{name} AC", ac)):
                    x = np.nan_to_num(x)
                    split_parts[lab] = float(np.sum((w * x)[ok]))
                    sp = [(t, float(np.sum(w[m] * x[m]))) for t, m in
                          (("mot.", ok & (pm > 0)), ("gen.", ok & (pm < 0)), ("no load", ok & (pm == 0) & running),
                           ("standstill", ok & (pm == 0) & ~running))]
                    split_notes[lab] = " · ".join(f"{t} {u:.1f}" for t, u in sp if u > 0.05)
            parts, notes = split_parts, split_notes
            colors |= {f"{name} DC": LOSS_COLORS["p_cu"], f"{name} AC": AC_COLOR}
    groups = {}
    for k in keys:  # copper (stator + field), iron, the rotor eddy currents
        g = {"p_cu": "Copper", "p_field": "Copper", "p_fe": "Iron", "p_pm": "Magnets", "p_sleeve": "Sleeve",
             "p_wedge": "Wedges", "p_fw": "Mechanical"}.get(k, LOSS_LABELS[k])
        groups[g] = groups.get(g, 0.0) + sum(v for lab, v in parts.items()
                                             if lab == LOSS_LABELS[k] or lab.startswith(LOSS_LABELS[k] + " "))
    e = res.energies
    plot_breakdown(fig, parts, GROUP_COLORS | colors, "Wh",
                   f"Loss energy by component: {e['E_loss']:.1f} Wh, cycle efficiency {e['eta_cycle']:.2f} %"
                   + _infeasible_title(res),
                   "Loss energy (motoring · generating · no load · standstill) [Wh]",
                   {g: v for g, v in groups.items() if v > 0}, notes)


def plot_profile_loss_density(fig: Figure, res, motor_map=None) -> None:
    """Where the loss energy arises: the loss energy of the profile binned over speed and torque (with the torque
    limits of the maps, in view) – the operating region the machine should be optimised for. The samples without an
    operating point are not evaluated (counted in the title)."""
    ax = fig.add_subplot()
    ok = ~_infeasible(res) & np.isfinite(res.torque)
    n, tq = np.abs(res.profile.speed_rpm)[ok], res.torque[ok]
    e = (res.losses["p_loss"] * res.profile.dt / 3600.0)[ok]
    n_hi = max(float(n.max(initial=0.0)), 1.0)
    t_lo, t_hi = min(float(tq.min(initial=0.0)), 0.0), max(float(tq.max(initial=0.0)), 1e-6)
    h, xe, ye = np.histogram2d(n, tq, bins=(30, 30), range=((0, n_hi * 1.02), (t_lo * 1.05 - 1e-6, t_hi * 1.05)),
                               weights=e)
    h = np.where(h > 0, h, np.nan)
    mesh = ax.pcolormesh(xe, ye, h.T, cmap=_cell_cmap("inferno_r"), shading="flat")
    fig.colorbar(mesh, ax=ax, label="Loss energy per cell [Wh]")
    y_lo, y_hi = t_lo, t_hi
    if motor_map is not None:
        env = motor_map.envelope
        ax.plot(motor_map.speed_rpm, env, color=matplotlib.rcParams["text.color"], lw=1.2, label="torque limit")
        y_hi = max(y_hi, float(np.nanmax(env, initial=0.0)))  # the limits in view
        gm = getattr(motor_map, "generator_map", None) or getattr(res, "generator_map", None)
        if gm is not None and t_lo < 0:
            ax.plot(gm.speed_rpm, -gm.envelope, color=matplotlib.rcParams["text.color"], lw=1.2, ls="--",
                    label="generator limit")
            y_lo = min(y_lo, -float(np.nanmax(gm.envelope, initial=0.0)))
        ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, n_hi * 1.02)
    ax.set_ylim(y_lo * 1.05 - (1e-6 if y_lo == 0 else 0), y_hi * 1.08)
    ax.axhline(0.0, color="#6B7280", lw=0.6)
    ax.set(xlabel="Speed [rpm]", ylabel="Torque [Nm]")
    ax.set_title(f"Loss energy over speed and torque – {res.profile.name}" + _infeasible_title(res), fontsize=10)
    ax.grid(alpha=0.25)


def overlay_profile(ax, profile, y_axis: str = "torque", res=None, label: str = "load profile",
                    outside=None, beyond: str = "beyond the torque limit", n_max: float | None = None) -> None:
    """The operating points of ``profile`` on a speed–torque (or speed–power) plot – within the limits black ×,
    beyond them red dots, at the demanded torque (``outside``: a mask; with ``res`` the demands above the motor limit
    and the braking beyond the generator limit of the maps the losses were evaluated with), the samples without
    an operating point (``res``: not evaluated) red squares. With ``res``, braking points and a generator limit the
    plot does not show itself (motor-only map: the mirrored motor operation), that generator limit dotted.
    ``n_max``: the maximum speed as a dashed line (red when the profile runs faster); the axis limits grow to include
    them."""
    n = np.abs(profile.speed_rpm)
    tq = profile.torque
    infeasible = _infeasible(res) if res is not None else np.zeros(len(n), dtype=bool)
    if outside is None:
        outside = np.zeros(len(n), dtype=bool)
        if res is not None:
            outside = np.asarray(res.short, dtype=bool) | (np.nan_to_num(res.p_brake) > 0)
    y = tq * n * math.pi / 30.0 / 1e3 if y_axis == "power" else tq
    moving = (n > 1e-9) | (np.abs(tq) > 1e-9)
    outside = np.asarray(outside, dtype=bool) & moving & ~infeasible
    scatter_profile(ax, n, y, moving & ~outside & ~infeasible, outside, label, beyond)
    if (infeasible & moving).any():
        t_inf = float(np.sum(profile.dt[infeasible]))
        ax.scatter(n[infeasible & moving], y[infeasible & moving], s=16, marker="s", facecolors="none",
                   edgecolors=PROFILE_COLOR, linewidths=0.8, zorder=7,
                   label=f"{label} – no operating point, not evaluated ({t_inf:.0f} s)")
    gm = getattr(res, "generator_map", None) if res is not None else None
    if (gm is not None and np.any(tq < 0) and getattr(res.motor_map, "generator_map", None) is None
            and y_axis in ("torque", "power")):
        g = -np.asarray(gm.envelope, dtype=float)
        sp = np.asarray(gm.speed_rpm, dtype=float)
        ax.plot(sp, g * sp * math.pi / 30.0 / 1e3 if y_axis == "power" else g, color=matplotlib.rcParams["text.color"],
                lw=1.0, ls=":", zorder=5, label=f"generator limit of the braking points ({res.generator_model})")
    lo, hi = ax.get_ylim()
    y_min, y_max = float(np.min(y[moving], initial=0.0)), float(np.max(y[moving], initial=0.0))
    ax.set_ylim(min(lo, y_min * 1.05), max(hi, y_max * 1.05))
    x_lo, x_hi = ax.get_xlim()
    ax.set_xlim(max(x_lo, 0.0), max(x_hi, float(n.max(initial=0.0)) * 1.02))
    if n_max:
        over = float(n.max(initial=0.0)) > n_max * (1 + 1e-9)
        ax.axvline(n_max, color="#DC2626" if over else "#6B7280", lw=1.4, ls="--", zorder=6,
                   label=f"n_max = {n_max:.0f} rpm" + (" – exceeded" if over else ""))
        ax.set_xlim(right=max(ax.get_xlim()[1], n_max * 1.04))
