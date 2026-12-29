"""Graphs of the simulation model (Results › Simulation Model): the tables the Simulink models are built from.

The flux maps ψ_d, ψ_q (ψ_f) over (i_d, i_q) and their differential inductances as the lookup tables hold them
(``simmodel.sim_tables``: i_q < 0 mirrored, the mean over the period or one rotor position), the torque of the dq
formula against FEMM, and – after the inverse-flux models were written – the inverse maps i(ψ), the share of the flux
grid the current range reaches, the round trip ψ(i(ψ)) − ψ and the flux grid over the values of the maps.

Every function takes the tables and a :class:`Slice` (field level, flux level of the inverse grid, rotor position)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure

SURF = {"cmap": "viridis", "linewidth": 0, "antialiased": True, "alpha": 0.92}
OUTSIDE = "#9CA3AF"  # grey of the flux grid beyond the current range


@dataclass
class Slice:
    """Which part of the tables a graph shows: ``level`` the field level (index of ``i_f``), ``flux`` the level of the
    third flux axis of the inverse grid (ψ_f or z_3), ``pos`` the rotor position (index of ``theta_el``; None: the
    fundamental tables, the mean over the period)."""

    level: int = 0
    flux: int = 0
    pos: int | None = None


# ---------------------------------------------------------------------------------------------- what is there
def has_field(t: dict) -> bool:
    return "i_f" in t


def has_inverse(t: dict) -> bool:
    return "inv_id" in t


def rotated(t: dict) -> bool:
    return "inv_V" in t


def positions(t: dict, inverse: bool = False) -> np.ndarray:
    """Rotor positions [° el.] of the position tables (without the wrap point θ_0 + period); empty: none.
    ``inverse``: those of the inverse tables (the solved positions – the forward tables may be refined)."""
    if "theta_el" not in t or (inverse and "inv_id_th" not in t):
        return np.empty(0)
    return np.asarray(t.get("inv_theta_el", t["theta_el"]) if inverse else t["theta_el"], float)[:-1]


def inverse_pos(t: dict, sl: Slice) -> int | None:
    """Index of the inverse tables' position nearest to the rotor position of ``sl`` (None: the fundamental tables)."""
    inv = positions(t, inverse=True)
    if sl.pos is None or not len(inv):
        return None
    return int(np.argmin(np.abs(inv - positions(t)[sl.pos])))


def flux_axes(t: dict) -> tuple[list[np.ndarray], list[str]]:
    """The axes of the inverse flux grid and their names (ψ_d, ψ_q, ψ_f – or z_1, z_2, z_3 of the principal axes)."""
    if rotated(t):
        keys, names = ("z1_ax", "z2_ax", "z3_ax"), ["z_1", "z_2", "z_3"]
    else:
        keys, names = ("psid_ax", "psiq_ax", "psif_ax"), ["ψ_d", "ψ_q", "ψ_f"]
    axes = [np.asarray(t[k], float).ravel() for k in keys if k in t]
    return axes, names[:len(axes)]


def level_labels(t: dict) -> list[str]:
    unit = t.get("field_unit", "A")
    return [f"i_f = {v:.4g} {unit}" for v in np.asarray(t.get("i_f", []), float)]


def flux_labels(t: dict) -> list[str]:
    axes, names = flux_axes(t)
    if len(axes) < 3:
        return []
    return [f"{names[2]} = {v:.4g} Wb" for v in axes[2]]


def position_labels(t: dict, inverse: bool = False) -> list[str]:
    """θ_el of every position; positions of refined tables between the solved ones marked "interpolated"."""
    solved = np.asarray(t.get("src", {}).get("theta_el", t.get("theta_el", [])), float)
    return [f"θ_el = {v:.4g}°" + ("" if np.any(np.isclose(v, solved)) else " (interpolated)")
            for v in positions(t, inverse)]


def _pos_note(t: dict, sl: Slice, inverse: bool = False) -> str:
    if sl.pos is None:
        return "mean over the period" if "theta_el" in t else "one rotor position"
    if inverse:
        th, k = positions(t), inverse_pos(t, sl)
        inv = positions(t, inverse=True)[k]
        return f"θ_el = {inv:.4g}°" + ("" if abs(inv - th[sl.pos]) < 1e-9 else " (nearest solved position)")
    return f"θ_el = {positions(t)[sl.pos]:.4g}°"


# ---------------------------------------------------------------------------------------------- slices
def forward(t: dict, key: str, sl: Slice) -> np.ndarray:
    """A table over (i_d, i_q) at the field level and rotor position of ``sl``."""
    if sl.pos is not None and key + "_th" in t:
        a = np.take(np.asarray(t[key + "_th"], float), sl.pos, axis=2)
    else:
        a = np.asarray(t[key], float)
    return a[..., min(sl.level, a.shape[-1] - 1)] if a.ndim == 3 else a


def inverse(t: dict, cur: str, sl: Slice) -> np.ndarray:
    """An inverse table i(ψ) (``cur`` "id", "iq" or "if") over the first two flux axes at the flux level and rotor
    position of ``sl``."""
    if sl.pos is not None and f"inv_{cur}_th" in t:
        a = np.take(np.asarray(t[f"inv_{cur}_th"], float), inverse_pos(t, sl), axis=-1)
    else:
        a = np.asarray(t[f"inv_{cur}"], float)
    return a[:, :, min(sl.flux, a.shape[2] - 1)] if a.ndim == 3 else a


def _currents(t: dict) -> list[tuple[str, str, np.ndarray]]:
    """(key of the inverse table, name, current axis) per current."""
    out = [("id", "i_d", np.asarray(t["id"], float)), ("iq", "i_q", np.asarray(t["iq"], float))]
    if has_field(t) and "inv_if" in t:
        out.append(("if", "i_f", np.asarray(t["i_f"], float)))
    return out


def reached(t: dict, sl: Slice) -> np.ndarray:
    """The flux-grid points of the slice whose currents lie inside the range the maps were solved in (inverted
    exactly; the others lie on the maps continued with their edge inductance – where the Simulink model sets
    ``outside_maps``)."""
    ok = None
    for key, _, ax in _currents(t):
        c = inverse(t, key, sl)
        tol = 1e-9 * (ax[-1] - ax[0])
        inside = (c >= ax[0] - tol) & (c <= ax[-1] + tol)
        ok = inside if ok is None else ok & inside
    return ok


def grid_points(t: dict, sl: Slice) -> list[np.ndarray]:
    """ψ (ψ_d, ψ_q[, ψ_f]) at the grid points of the slice (rotated grid: ψ = c + V·z)."""
    axes, _ = flux_axes(t)
    za, zb = np.meshgrid(axes[0], axes[1], indexing="ij")
    z = [za, zb] + ([np.full_like(za, axes[2][min(sl.flux, len(axes[2]) - 1)])] if len(axes) == 3 else [])
    if not rotated(t):
        return z
    v, c = np.asarray(t["inv_V"], float), np.asarray(t["inv_c"], float).ravel()
    zz = np.stack([a.ravel() for a in z], axis=1)
    psi = c[None, :] + zz @ v.T
    return [psi[:, k].reshape(za.shape) for k in range(psi.shape[1])]


def round_trip(t: dict, sl: Slice) -> np.ndarray:
    """|ψ(i(ψ)) − ψ| relative to the flux range, the largest of the fluxes, over the slice: the forward maps (the
    same splines as the inversion, continued beyond the current range) at the inverted currents."""
    from .inverse_flux import Forward

    src = t.get("src", t)  # (the maps the inversion used: not the refined forward tables)
    cur = _currents(src | {k: v for k, v in t.items() if k.startswith("inv_")})
    names = ["psid", "psiq"] + (["psif"] if len(cur) == 3 else [])
    th = sl.pos is not None and "inv_id_th" in t

    def tab(n):
        return np.take(np.asarray(src[n + "_th"], float), inverse_pos(t, sl), axis=2) if th             else np.asarray(src[n], float)

    fwd = Forward([ax for _, _, ax in cur], [tab(n) for n in names], extend=True)
    x = np.stack([inverse(t, key, sl).ravel() for key, _, _ in cur], axis=1)
    psi = fwd(x, jacobian=False)[0]
    target = np.stack([g.ravel() for g in grid_points(t, sl)], axis=1)
    span = np.array([np.ptp(np.asarray(src[n], float)) for n in names])
    err = np.max(np.abs(psi - target) / np.maximum(span, 1e-30), axis=1)
    return err.reshape(inverse(t, "id", sl).shape)


# ---------------------------------------------------------------------------------------------- forward graphs
def _grid(t: dict):
    return np.meshgrid(np.asarray(t["id"], float), np.asarray(t["iq"], float), indexing="ij")


def _surfaces(fig: Figure, t: dict, panels, unit_scale: float, unit: str, title: str, cols: int) -> None:
    dd, qq = _grid(t)
    rows = -(-len(panels) // cols)
    cu = t.get("current_unit", "A")
    for k, (name, z) in enumerate(panels):
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        z = z * unit_scale
        ax.plot_surface(dd, qq, z, **SURF)
        _flat_limits(ax, z)
        ax.set_xlabel(f"i_d [{cu}]", fontsize=8)
        ax.set_ylabel(f"i_q [{cu}]", fontsize=8)
        ax.set_title(f"{name} [{unit}]", fontsize=10)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=25, azim=-130)
        ax.set_box_aspect(None, zoom=0.82)
    fig.suptitle(title, fontsize=11)


def _flat_limits(ax, z) -> None:
    """A table constant to rounding (a linear machine): a range around its value instead of the rounding noise."""
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    mid = 0.5 * (lo + hi)
    if hi - lo <= 1e-9 * max(abs(mid), 1e-30) or hi - lo < 1e-15:
        half = 0.05 * abs(mid) or 1.0
        ax.set_zlim(mid - half, mid + half)


def _field_note(t: dict, sl: Slice) -> str:
    return f", {level_labels(t)[min(sl.level, len(t['i_f']) - 1)]}" if has_field(t) else ""


def plot_flux_maps(fig: Figure, t: dict, sl: Slice) -> None:
    """ψ_d, ψ_q (ψ_f) over (i_d, i_q) as the tables of the model hold them."""
    panels = [("ψ_d", forward(t, "psid", sl)), ("ψ_q", forward(t, "psiq", sl))]
    if "psif" in t:
        panels.append(("ψ_f", forward(t, "psif", sl)))
    _surfaces(fig, t, panels, 1.0, "Wb", f"Flux maps of the simulation model ({_pos_note(t, sl)}{_field_note(t, sl)})",
              len(panels))


def plot_inductances(fig: Figure, t: dict, sl: Slice) -> None:
    """The differential inductances ∂ψ/∂i of the d-q axes (the L matrix of the differential-L models)."""
    panels = [(n, forward(t, k, sl)) for n, k in (("L_dd = ∂ψ_d/∂i_d", "Ldd"), ("L_dq = ∂ψ_d/∂i_q", "Ldq"),
                                                  ("L_qd = ∂ψ_q/∂i_d", "Lqd"), ("L_qq = ∂ψ_q/∂i_q", "Lqq"))]
    _surfaces(fig, t, panels, 1e3, "mH", "Differential inductances of the simulation model "
              f"({_pos_note(t, sl)}{_field_note(t, sl)})", 2)


def plot_field_inductances(fig: Figure, t: dict, sl: Slice) -> None:
    """The inductances of the field winding: ∂ψ/∂i_f (PCHIP through the field levels) and ∂ψ_f/∂i_d, ∂ψ_f/∂i_q –
    L_df against L_fd and L_qf against L_fq show how reciprocal the maps are."""
    panels = [(n, forward(t, k, sl)) for n, k in (("L_df = ∂ψ_d/∂i_f", "Ldf"), ("L_qf = ∂ψ_q/∂i_f", "Lqf"),
                                                  ("L_ff = ∂ψ_f/∂i_f", "Lff"), ("L_fd = ∂ψ_f/∂i_d", "Lfd"),
                                                  ("L_fq = ∂ψ_f/∂i_q", "Lfq"))]
    _surfaces(fig, t, panels, 1e3, "mH", "Field-winding inductances of the simulation model "
              f"({_pos_note(t, sl)}{_field_note(t, sl)})", 3)


def plot_torque(fig: Figure, t: dict, sl: Slice) -> None:
    """The torque of the dq formula 3/2·p·(ψ_d·i_q − ψ_q·i_d) (what the fundamental models compute) against the FEMM
    torque of the maps (the mean over the period)."""
    dd, qq = _grid(t)
    te, tf = forward(t, "Te", Slice(sl.level)), forward(t, "Te_femm", Slice(sl.level))
    cu = t.get("current_unit", "A")
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(dd, qq, te, **SURF)
    ax.set_xlabel(f"i_d [{cu}]", fontsize=8)
    ax.set_ylabel(f"i_q [{cu}]", fontsize=8)
    ax.set_title("T_e = 3/2·p·(ψ_d·i_q − ψ_q·i_d) [Nm]", fontsize=10)
    ax.view_init(elev=25, azim=-130)
    ax.set_box_aspect(None, zoom=0.82)
    ax2 = fig.add_subplot(1, 2, 2)
    diff = te - tf
    lim = float(np.nanmax(np.abs(diff)))
    scale = max(lim, 1e-9 * (float(np.nanmax(np.abs(tf))) or 1.0))  # (identical: a range around zero all the same)
    cf = ax2.contourf(dd, qq, diff, levels=np.linspace(-scale, scale, 21), cmap="RdBu_r")
    fig.colorbar(cf, ax=ax2, label="T_e − T_FEMM [Nm]")
    ax2.set_xlabel(f"i_d [{cu}]")
    ax2.set_ylabel(f"i_q [{cu}]")
    peak = float(np.nanmax(np.abs(tf))) or 1.0
    ax2.set_title(f"dq formula − FEMM torque (max {lim:.3g} Nm = {100 * lim / peak:.2g} % of the peak)", fontsize=10)
    note = f" ({level_labels(t)[min(sl.level, len(t['i_f']) - 1)]})" if has_field(t) else ""
    fig.suptitle(f"Torque of the simulation model{note}", fontsize=11)


# ---------------------------------------------------------------------------------------------- inverse graphs
def _inverse_note(t: dict, sl: Slice) -> str:
    labels = flux_labels(t)
    parts = [_pos_note(t, sl, inverse=True) if sl.pos is not None else "fundamental"]
    if labels:
        parts.append(labels[min(sl.flux, len(labels) - 1)])
    return ", ".join(parts)


def _shade_outside(ax, za, zb, ok) -> None:
    if ok.all():
        return
    ax.contourf(za, zb, (~ok).astype(float), levels=[0.5, 1.5], colors=[OUTSIDE], alpha=0.35)
    ax.contourf(za, zb, (~ok).astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
    ax.contour(za, zb, ok.astype(float), levels=[0.5], colors="black", linewidths=1.0)


def plot_inverse_maps(fig: Figure, t: dict, sl: Slice) -> None:
    """i_d, i_q (i_f) over the first two flux axes: hatched where the current range of the maps does not reach (the
    maps continued with their edge inductance; the model warns there)."""
    axes, names = flux_axes(t)
    za, zb = np.meshgrid(axes[0], axes[1], indexing="ij")
    ok = reached(t, sl)
    cur = _currents(t)
    unit = {"i_f": t.get("field_unit", "A")}
    for k, (key, name, ax_c) in enumerate(cur):
        ax = fig.add_subplot(1, len(cur), k + 1)
        c = inverse(t, key, sl)
        cf = ax.contourf(za, zb, c, levels=21, cmap="viridis")
        cs = ax.contour(za, zb, c, levels=9, colors="white", linewidths=0.5)
        ax.clabel(cs, fmt="%.3g", fontsize=6)
        _shade_outside(ax, za, zb, ok)
        fig.colorbar(cf, ax=ax, location="bottom", shrink=0.9,
                     label=f"{name} [{unit.get(name, t.get('current_unit', 'A'))}]")
        ax.set_xlabel(f"{names[0]} [Wb]")
        ax.set_ylabel(f"{names[1]} [Wb]")
        ax.set_title(f"{name}({', '.join(names)})", fontsize=10)
    note = "z = Vᵀ·(ψ − c), " if rotated(t) else ""
    fig.suptitle(f"Inverse flux maps ({note}{_inverse_note(t, sl)})\nInside the current range: "
                 f"{100 * ok.mean():.0f} % of this slice, {100 * float(t.get('inv_reached', np.nan)):.0f} % of the "
                 "grid – hatched: the maps continued with their edge inductance", fontsize=10)


def plot_inverse_3d(fig: Figure, t: dict, sl: Slice) -> None:
    """The inverse maps as surfaces (grey: beyond the current range)."""
    axes, names = flux_axes(t)
    za, zb = np.meshgrid(axes[0], axes[1], indexing="ij")
    ok = reached(t, sl)
    cur = _currents(t)
    for k, (key, name, _) in enumerate(cur):
        ax = fig.add_subplot(1, len(cur), k + 1, projection="3d")
        c = inverse(t, key, sl)
        inside = np.where(ok, c, np.nan)
        ax.plot_surface(za, zb, inside, **SURF)
        if not ok.all():
            ax.plot_surface(za, zb, np.where(ok, np.nan, c), color=OUTSIDE, alpha=0.35, linewidth=0)
        ax.set_xlabel(f"{names[0]} [Wb]", fontsize=8)
        ax.set_ylabel(f"{names[1]} [Wb]", fontsize=8)
        unit = t.get("field_unit", "A") if name == "i_f" else t.get("current_unit", "A")
        ax.set_title(f"{name} [{unit}]", fontsize=10)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=25, azim=-130)
        ax.set_box_aspect(None, zoom=0.82)
    fig.suptitle(f"Inverse flux maps – 3D ({_inverse_note(t, sl)}; grey: beyond the current range)", fontsize=11)


def plot_round_trip(fig: Figure, t: dict, sl: Slice) -> None:
    """ψ(i(ψ)) − ψ: the forward maps at the inverted currents against the grid point – the accuracy of the
    inversion itself (Newton to 1e-9 of the flux range)."""
    axes, names = flux_axes(t)
    za, zb = np.meshgrid(axes[0], axes[1], indexing="ij")
    err = round_trip(t, sl)
    ok = reached(t, sl)
    ax = fig.add_subplot()
    logerr = np.log10(np.maximum(err, 1e-16))
    cf = ax.contourf(za, zb, logerr, levels=np.arange(-16, 0.5, 1.0), cmap="magma", extend="both")
    fig.colorbar(cf, ax=ax, label="log₁₀ |ψ(i(ψ)) − ψ| / flux range")
    if not ok.all():
        ax.contour(za, zb, ok.astype(float), levels=[0.5], colors="white", linewidths=1.2)
    ax.set_xlabel(f"{names[0]} [Wb]")
    ax.set_ylabel(f"{names[1]} [Wb]")
    inside = err[ok] if ok.any() else err.ravel()
    ax.set_title(f"Inversion round trip ({_inverse_note(t, sl)})\nmax {inside.max():.1e} inside the current range, "
                 f"{err.max():.1e} over the slice (white line: edge of the current range)", fontsize=10)


def plot_flux_grid(fig: Figure, t: dict, sl: Slice) -> None:
    """The flux grid of the inverse maps over the values of the forward maps: ψ_d against ψ_f for a field-wound
    machine (where the principal axes turn the grid), else ψ_d against ψ_q – how much of the grid the maps cover."""
    field = "inv_if" in t
    names = ["psid", "psiq"] + (["psif"] if field else [])
    th = sl.pos is not None and "psid_th" in t
    vals = [np.asarray(t[n + "_th"], float).take(sl.pos, axis=2) if th else np.asarray(t[n], float) for n in names]
    a, b = (0, 2) if field else (0, 1)
    ax = fig.add_subplot()
    ax.plot(vals[a].ravel(), vals[b].ravel(), "o", ms=2.5, mfc="C0", mec="none", alpha=0.6,
            label="values of the maps (every current of the tables)")
    axes, gnames = flux_axes(t)
    lo, hi = [x[0] for x in axes], [x[-1] for x in axes]
    corners = np.array([[lo[0], lo[-1]], [hi[0], lo[-1]], [hi[0], hi[-1]], [lo[0], hi[-1]], [lo[0], lo[-1]]])
    if field:  # the box in (axis 1, axis 3), ψ_q at its middle
        z = np.zeros((5, 3))
        z[:, 0], z[:, 2] = corners[:, 0], corners[:, 1]
        z[:, 1] = 0.5 * (lo[1] + hi[1])
        if rotated(t):
            v, c = np.asarray(t["inv_V"], float), np.asarray(t["inv_c"], float).ravel()
            z = c[None, :] + z @ v.T
        box = z[:, [0, 2]]
    else:
        box = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]], [lo[0], lo[1]]])
    ax.plot(box[:, 0], box[:, 1], "-", color="C3", lw=1.8,
            label="flux grid of the inverse maps" + (" (principal axes)" if rotated(t) else ""))
    if rotated(t) and field:  # the principal axes through c, as far as the grid reaches
        c = np.asarray(t["inv_c"], float).ravel()
        v = np.asarray(t["inv_V"], float)
        for j, col in ((0, "C1"), (2, "C2")):
            ends = c[None, :] + np.outer([lo[j], hi[j]], v[:, j])
            ax.annotate("", xy=(ends[1, 0], ends[1, 2]), xytext=(ends[0, 0], ends[0, 2]),
                        arrowprops={"arrowstyle": "->", "color": col, "lw": 1.6})
            ax.text(ends[1, 0], ends[1, 2], f" {gnames[j]}", color=col, fontsize=9)
    ax.set_xlabel("ψ_d [Wb]")
    ax.set_ylabel("ψ_f [Wb]" if field else "ψ_q [Wb]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(f"Flux grid over the maps ({_pos_note(t, sl) if th else 'fundamental'}) – "
                 f"{100 * float(t.get('inv_reached', np.nan)):.0f} % of the grid inside the current range", fontsize=10)
