"""Simulink simulation models of the machine (Analyses tab › Simulation model).

The analysis solves flux maps of its own on an i_d × i_q grid (``plan["simmodel"]``: i_q ≥ 0, from the rotor position
θ_el = 0 – the d-axis on the phase-A axis – either at that position or at every position of one period: 60° el. where
the winding and the rotor give the 1/6-period symmetry, else 360° el.). :func:`write_simulation_model` turns them into
lookup tables and writes into a folder:

* ``<name>_tables.mat`` – the tables (struct ``tf_lut`` in MATLAB, see :func:`sim_tables`);
* ``<name>_cross_section.svg`` / ``.png`` – the full cross-section, the mask image of the subsystems (SVG: vector
  graphic from MATLAB R2023a on, the PNG for older releases);
* ``build_<name>.m`` – a MATLAB script that builds ``<name>.slx`` with one masked subsystem per ticked model, all
  with the inputs u_abc [V], ω_mech [rad/s] (field-wound machines also u_f) and the outputs i_abc [A], T_e [Nm]
  (field-wound machines also i_f) and info, a bus of all model quantities; a warning each time the operating point
  leaves the maps the model was built with.

Models (``settings.SIM_MODELS``): the differential-inductance models integrate the dq currents,

    L(i, θ)·di/dt = u_dq − R·i − ω·(∂ψ/∂θ + J·ψ),   J·ψ = (−ψ_q, ψ_d),   ω = p·ω_mech,   θ_mech = ∫ω_mech dt

with ψ, the differential inductances L = ∂ψ/∂i (the derivatives of the splines of the maps) and – spatial harmonics
– ∂ψ/∂θ (periodic splines over the positions) and the FEMM torque over θ; the fundamental model has ∂ψ/∂θ = 0 and
the torque 3/2·p·(ψ_d·i_q − ψ_q·i_d). The inverse-flux models integrate the fluxes,

    dψ/dt = u_dq − R·i(ψ, θ) − ω·J·ψ,

with the currents from the inverse maps i(ψ[, θ]) on a regular flux grid (:mod:`torqueforge.inverse_flux`: Newton on
the splines of the maps, the flux points outside the current range on the maps continued with their edge
inductance; optionally the flux grid in the principal axes of the maps). Field-wound machines always with the field
voltage equation: the field current a state (diff L) or ψ_f a state (inverse flux), u_f the input.

Mirror (``mirror=True``): the tables are extended to i_q < 0 by the symmetry of a machine symmetric about the d-axis,
ψ_d(i_d, −i_q, θ) = ψ_d(i_d, i_q, −θ), ψ_q(i_d, −i_q, θ) = −ψ_q(i_d, i_q, −θ), T(i_d, −i_q, θ) = −T(i_d, i_q, −θ)
(θ measured from the phase-A axis; the positions start at θ_el = 0, so −θ lies on the grid).
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import re

import numpy as np

from .femm.fluxmap import FieldFluxMaps, FluxMapResult, grid_derivatives, theta_derivative
from .inverse_flux import inverse_tables

MODEL_TITLES = {("fundamental", "dl"): "Fundamental diff L", ("fundamental", "if"): "Fundamental inverse flux",
                ("harmonics", "dl"): "Spatial harmonics diff L", ("harmonics", "if"): "Spatial harmonics inverse flux"}


def model_name(text: str) -> str:
    """A valid Simulink model name (MATLAB identifier, ≤ 63 characters) from ``text``."""
    name = re.sub(r"\W+", "_", text).strip("_") or "machine"
    if not name[0].isalpha():
        name = "TF_" + name
    return name[:63]


# ---------------------------------------------------------------------------------------------- tables
def _levels(maps) -> list:
    levels = list(maps.maps) if isinstance(maps, FieldFluxMaps) else [maps]
    if not all(isinstance(m, FluxMapResult) for m in levels):
        raise TypeError("The simulation model needs flux maps on the i_d × i_q grid.")
    return levels


def _has_positions(fm) -> bool:
    return getattr(fm, "theta_el", None) is not None and getattr(fm, "psi_d_pos", None) is not None


def _mirror(i_q: np.ndarray, arrays: dict, odd: set, theta_idx: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """i_q ≥ 0 → −i_q,max … i_q,max: the rows i_q > 0 mirrored (odd quantities with the sign reversed; arrays with a
    position axis (third) also at −θ: ``theta_idx`` the index of −θ_j)."""
    if abs(i_q[0]) > 1e-12 * max(1.0, abs(i_q[-1])):
        raise ValueError("Mirroring to i_q < 0 needs the row i_q = 0.")
    out = {}
    for key, a in arrays.items():
        neg = a[:, :0:-1]  # i_q > 0, from the largest down
        if a.ndim >= 3 and theta_idx is not None:
            neg = neg[:, :, theta_idx]
        out[key] = np.concatenate([-neg if key in odd else neg, a], axis=1)
    return np.concatenate([-i_q[:0:-1], i_q]), out


def _level_tables(fm: FluxMapResult, harmonics: bool, mirror: bool) -> dict:
    """The tables of one map (one field level)."""
    p = int(fm.model.pole_pairs)
    i_d, i_q = np.asarray(fm.i_d, float), np.asarray(fm.i_q, float)
    arrays = {"psid": np.asarray(fm.psi_d, float), "psiq": np.asarray(fm.psi_q, float),
              "Te_femm": np.asarray(fm.torque, float)}
    field = getattr(fm, "psi_f", None) is not None  # the field winding's flux linkage (EESM, HESM)
    if field:
        arrays["psif"] = np.asarray(fm.psi_f, float)
    pos = harmonics and _has_positions(fm)
    theta = period = idx = None
    if pos:
        period = float(fm.rotor_span_el)
        theta = np.asarray(fm.theta_el, float)
        theta = theta - period * math.floor(theta[0] / period + 1e-9)
        arrays |= {"psid_th": np.asarray(fm.psi_d_pos, float), "psiq_th": np.asarray(fm.psi_q_pos, float),
                   "Te_th": np.asarray(fm.torque_pos, float)}
        field = field and getattr(fm, "psi_f_pos", None) is not None
        if field:
            arrays["psif_th"] = np.asarray(fm.psi_f_pos, float)
        if mirror:
            if abs(theta[0]) > 1e-6:
                raise ValueError("Mirroring over the rotor angle needs positions from θ_el = 0.")
            idx = (-np.arange(len(theta))) % len(theta)  # −θ_j = θ_(n−j) (periodic)
    if mirror:  # ψ_d and ψ_f (on the d-axis) even in i_q, ψ_q and the torque odd
        i_q, arrays = _mirror(i_q, arrays, {"psiq", "Te_femm", "psiq_th", "Te_th"}, idx)
    dd, qq = np.meshgrid(i_d, i_q, indexing="ij")
    out = {"id": i_d, "iq": i_q, "psid": arrays["psid"], "psiq": arrays["psiq"], "Te_femm": arrays["Te_femm"],
           "Te": 1.5 * p * (arrays["psid"] * qq - arrays["psiq"] * dd)}
    (out["Ldd"], out["Ldq"]), (out["Lqd"], out["Lqq"]) = (grid_derivatives(i_d, i_q, out[k]) for k in ("psid", "psiq"))
    if field:
        out["psif"] = arrays["psif"]
        out["Lfd"], out["Lfq"] = grid_derivatives(i_d, i_q, arrays["psif"])
    if pos:
        wrap = lambda a: np.concatenate([a, a[..., :1]], axis=-1)  # θ_0 + period: the values of θ_0 (periodic)
        (ldd, ldq), (lqd, lqq) = (grid_derivatives(i_d, i_q, arrays[k]) for k in ("psid_th", "psiq_th"))
        out |= {"theta_el": np.append(theta, theta[0] + period), "theta_period_el": period,
                "psid_th": wrap(arrays["psid_th"]), "psiq_th": wrap(arrays["psiq_th"]), "Te_th": wrap(arrays["Te_th"]),
                "Ldd_th": wrap(ldd), "Ldq_th": wrap(ldq), "Lqd_th": wrap(lqd), "Lqq_th": wrap(lqq),
                "dpsid_dth": wrap(theta_derivative(theta, arrays["psid_th"], period)),
                "dpsiq_dth": wrap(theta_derivative(theta, arrays["psiq_th"], period))}
        if field:
            lfd, lfq = grid_derivatives(i_d, i_q, arrays["psif_th"])
            out |= {"psif_th": wrap(arrays["psif_th"]), "Lfd_th": wrap(lfd), "Lfq_th": wrap(lfq),
                    "dpsif_dth": wrap(theta_derivative(theta, arrays["psif_th"], period))}
    return out


def _field_derivatives(out: dict, i_f: np.ndarray) -> None:
    """∂ψ/∂i_f along the field levels (the last axis): L_df, L_qf, L_ff (and over θ) – the derivative of the
    monotone cubic (PCHIP) through the levels. (A cubic spline overshoots between strongly saturating levels: with
    five levels of a real EESM it gave L_ff < 0 at the top level – an L matrix that is not positive definite and an
    unstable model. PCHIP passes through the same values and keeps ψ(i_f) monotone, so L_ff ≥ 0.)"""
    from scipy.interpolate import PchipInterpolator

    for sfx in ("", "_th"):
        for name, key in (("Ldf", "psid"), ("Lqf", "psiq"), ("Lff", "psif")):
            if key + sfx in out:
                out[name + sfx] = PchipInterpolator(i_f, out[key + sfx], axis=-1).derivative()(i_f)


AXES = ("id", "iq", "theta_el", "theta_period_el")
_SRC = ("id", "iq", "i_f", "psid", "psiq", "psif", "psid_th", "psiq_th", "psif_th", "theta_el", "field_model")
_JAC = {(0, 0): "Ldd", (0, 1): "Ldq", (1, 0): "Lqd", (1, 1): "Lqq", (0, 2): "Ldf", (1, 2): "Lqf",
        (2, 0): "Lfd", (2, 1): "Lfq", (2, 2): "Lff"}


def subdivide(axis: np.ndarray, factor: int) -> np.ndarray:
    """``axis`` with every interval split into ``factor`` equal parts (the original points kept)."""
    axis = np.asarray(axis, float)
    if factor <= 1 or len(axis) < 2:
        return axis
    t = np.arange(factor) / factor
    inner = (axis[:-1, None] + np.diff(axis)[:, None] * t[None, :]).ravel()
    return np.append(inner, axis[-1])


def _surface_at(axes, arr: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Values of the map surface of ``arr`` over ``axes`` (i_d, i_q[, i_f]) at the currents ``x`` (N, n): the bicubic
    spline over (i_d, i_q) per field level, PCHIP along i_f – the interpolation of the maps everywhere in TorqueForge."""
    from .femm.fluxmap import _spline
    from .inverse_flux import pchip_rows

    if len(axes) == 2:
        return _spline(axes[0], axes[1], arr).ev(x[:, 0], x[:, 1])
    v = np.stack([_spline(axes[0], axes[1], arr[..., k]).ev(x[:, 0], x[:, 1]) for k in range(arr.shape[-1])], axis=1)
    return pchip_rows(axes[2], v, x[:, 2])[0]


def _refine_slice(axes, fine, fluxes: dict, extra: dict) -> dict:
    """ψ, the differential inductances (the Jacobian of the map surface) and the ``extra`` arrays (torque) of one
    rotor position on the ``fine`` current axes."""
    from .inverse_flux import Forward

    shape = tuple(len(a) for a in fine)
    x = np.stack([g.ravel() for g in np.meshgrid(*fine, indexing="ij")], axis=1)
    names = list(fluxes)
    psi, jac = Forward(axes, [fluxes[n] for n in names])(x)
    out = {n: psi[:, a].reshape(shape) for a, n in enumerate(names)}
    n = len(names)
    out |= {_JAC[(a, b)]: jac[:, a, b].reshape(shape) for a in range(n) for b in range(n)}
    out |= {k: _surface_at(axes, v, x).reshape(shape) for k, v in extra.items()}
    return out


def refine_tables(tables: dict, factor: int = 1, factor_th: int = 1, factor_f: int | None = None) -> dict:
    """The forward tables of :func:`sim_tables` on finer axes – no new solutions: every current interval of the maps
    split into ``factor`` parts (i_d, i_q and the field levels – these into ``factor_f`` if given), every position
    interval into ``factor_th``.

    The values come from the interpolation of the maps itself (bicubic spline over i_d × i_q, PCHIP along i_f,
    periodic cubic spline over θ), the differential inductances and ∂ψ/∂θ are its exact derivatives at the new
    points. So ψ and L of the tables belong to one smooth surface, and the model's linear lookup between the denser
    points follows it more closely (the error falls with the square of the spacing). At the original points the
    values are those of the unrefined tables. ``src``: the unrefined axes and flux tables (the inverse maps come
    from them); ``refine``: the two factors."""
    factor, factor_th = max(1, int(factor)), max(1, int(factor_th))
    factor_f = factor if factor_f is None else max(1, int(factor_f))
    th = "psid_th" in tables
    if factor == 1 and factor_f == 1 and (factor_th == 1 or not th):
        return tables
    volt = tables.get("field_model") == "voltage"
    names = ["psid", "psiq"] + (["psif"] if volt else [])
    axes = [np.asarray(tables["id"], float), np.asarray(tables["iq"], float)]
    if volt:
        axes.append(np.asarray(tables["i_f"], float))
    fine = [subdivide(a, f) for a, f in zip(axes, (factor, factor, factor_f))]
    out = dict(tables)
    out["src"] = {k: tables[k] for k in _SRC if k in tables}
    out |= {"id": fine[0], "iq": fine[1]} | ({"i_f": fine[2]} if volt else {})
    out["refine"] = np.array([factor, factor_th if th else 1])
    out |= _refine_slice(axes, fine, {n: np.asarray(tables[n], float) for n in names},
                         {"Te_femm": np.asarray(tables["Te_femm"], float)})
    dd, qq = np.meshgrid(fine[0], fine[1], indexing="ij")
    if volt:
        dd, qq = dd[..., None], qq[..., None]
    out["Te"] = 1.5 * int(tables["p"]) * (out["psid"] * qq - out["psiq"] * dd)
    if th:
        out |= _refine_positions(tables, axes, fine, names, factor_th)
    return out


def _refine_positions(tables: dict, axes, fine, names, factor_th: int) -> dict:
    """The tables over θ of :func:`refine_tables`: every position on the fine current axes, then along θ the periodic
    cubic spline through the positions (∂ψ/∂θ its derivative) on the subdivided positions."""
    from scipy.interpolate import CubicSpline

    theta = np.asarray(tables["theta_el"], float)  # with the wrap point θ_0 + period

    def at(key, k):  # position k of a table over (i_d, i_q, θ[, i_f])
        return np.take(np.asarray(tables[key], float), k, axis=2)

    keys = names + [_JAC[(a, b)] for a in range(len(names)) for b in range(len(names))] + ["Te_th"]
    per = {k: [] for k in keys}
    for k in range(len(theta) - 1):
        sl = _refine_slice(axes, fine, {n: at(n + "_th", k) for n in names}, {"Te_th": at("Te_th", k)})
        for key in keys:
            per[key].append(sl[key])
    fine_th = subdivide(theta, factor_th)  # (ends at the wrap point again)
    t, tf = np.radians(theta), np.radians(fine_th)
    out = {"theta_el": fine_th}
    for key in keys:
        s = CubicSpline(t, np.stack(per[key] + per[key][:1], axis=-1), axis=-1, bc_type="periodic")
        out[key if key == "Te_th" else key + "_th"] = np.moveaxis(s(tf), -1, 2)
        if key in names:
            out["d" + key + "_dth"] = np.moveaxis(s.derivative()(tf), -1, 2)
    return out


def sim_tables(maps, models, mirror: bool = True) -> dict:
    """Lookup tables of the simulation model's maps (``FluxMapResult`` or ``FieldFluxMaps`` of them).

    Always (fundamental): axes ``id``, ``iq`` [A] (``iq`` from −k·Î_max with ``mirror``), tables over (id, iq):
    ``psid``, ``psiq`` [Wb] (the mean over the period, or the one position), the differential inductances ``Ldd``,
    ``Ldq``, ``Lqd``, ``Lqq`` [H], ``Te`` = 3/2·p·(ψ_d i_q − ψ_q i_d) and ``Te_femm`` (FEMM torque) [Nm].
    With a spatial-harmonics model ticked and the maps solved over a period: ``theta_el`` [° el., d-axis from the
    phase-A axis, from 0; the last = the first + one period] and ``theta_period_el``, tables over (id, iq, θ):
    ``psid_th``, ``psiq_th``, ``Ldd_th`` … ``Lqq_th``, ``dpsid_dth``, ``dpsiq_dth`` [Wb/rad el.], ``Te_th`` (FEMM).
    Field-wound machines: ``i_f`` and the field level as the last axis of every table; with the field winding's flux
    linkage read (``psi_f`` of the maps) also ``psif``, ``Lfd``, ``Lfq`` (∂ψ_f/∂i_d, ∂ψ_f/∂i_q), ``Ldf``, ``Lqf``,
    ``Lff`` (∂ψ/∂i_f) and over θ ``psif_th``, ``Lfd_th`` …, ``dpsif_dth`` – ``field_model`` "voltage" (the field
    current a state, u_f the input: the only field model; the field current in A from the drive limits, the flux
    linkage of the whole winding with its turns). Plus ``p``, ``current_unit``."""
    levels = _levels(maps)
    harmonics = any(kind == "harmonics" for kind, _ in models)
    per = [_level_tables(fm, harmonics, mirror) for fm in levels]
    keys = [k for k in per[0] if all(k in t for t in per)]  # (ψ_f: only where every level has it)
    out = {k: per[0][k] for k in keys if k in AXES}
    for k in keys:
        if k not in AXES:
            out[k] = per[0][k] if len(per) == 1 else np.stack([t[k] for t in per], axis=-1)
    if isinstance(maps, FieldFluxMaps):
        i_f = np.asarray(maps.i_f, float)
        out |= {"i_f": i_f, "field_unit": maps.field_unit}
        if "psif" not in out or len(i_f) < 2 or maps.field_unit != "A":
            raise ValueError("The simulation model of a field-wound machine needs the field winding's flux linkage "
                             "at two field currents (in A) at least – run the simulation model analysis again.")
        _field_derivatives(out, i_f)
        out["field_model"] = "voltage"
    out |= {"p": int(levels[0].model.pole_pairs), "current_unit": levels[0].current_unit}
    return out


# ---------------------------------------------------------------------------------------------- image
def save_cross_section(machine, paths: list[str], size_px: int = 1200) -> None:
    """The full cross-section of ``machine`` as a square image without axes or legend (white background), one file
    per path, the format from the extension (``.svg``: vector graphic; ``.png``: ``size_px`` × ``size_px``)."""
    from matplotlib.figure import Figure

    from .plotting import plot_machine

    fig = Figure(figsize=(6, 6), dpi=size_px / 6)
    ax = fig.add_axes((0, 0, 1, 1))
    plot_machine(machine, ax, show_legend=False, show_grid=False, show_phase_labels=False, show_region_points=False)
    ax.set_axis_off()
    ax.set_aspect("equal")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    half = 0.52 * max(x1 - x0, y1 - y0)  # square view around the centre, small margin
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    for path in paths:
        fig.savefig(path, dpi=size_px / 6, facecolor="white")


# ---------------------------------------------------------------------------------------------- MATLAB
def _m_str(text: str) -> str:
    """``text`` inside a MATLAB char literal."""
    return text.replace("'", "''")


def matlab_run_args(script: str) -> list[str]:
    """Arguments of ``matlab`` that run ``script`` without a window and quit (exit code ≠ 0 on an error)."""
    return ["-batch", f"run('{_m_str(os.path.abspath(script).replace(os.sep, '/'))}')"]


def matlab_env(env: dict | None = None) -> dict:
    """Environment for the MATLAB process: ``env`` (default: this process's) without the Qt and Python variables of
    TorqueForge (``QT_*``, ``PYTHON*``) – MATLAB brings its own Qt (``QT_QPA_PLATFORM=offscreen`` makes it crash)
    and its own Python setup."""
    env = dict(os.environ if env is None else env)
    return {k: v for k, v in env.items() if not k.upper().startswith(("QT_", "PYTHON"))}


def _release_key(path: str) -> tuple:
    m = re.search(r"R(\d{4})([ab])", path)
    return (int(m.group(1)), m.group(2)) if m else (0, "")


def find_matlab(preferred: str = "") -> str:
    """Path of the MATLAB executable: ``preferred`` if it exists, else ``matlab`` on the PATH, else the newest
    release installed under the usual folders; "" if none is found."""
    import glob
    import shutil

    if preferred and os.path.isfile(preferred):
        return preferred
    found = shutil.which("matlab")
    if found:
        return found
    exe = "matlab.exe" if os.name == "nt" else "matlab"
    roots = ([os.path.join(os.environ.get(v, ""), "MATLAB") for v in ("ProgramFiles", "ProgramW6432")]
             if os.name == "nt" else ["/usr/local/MATLAB", "/opt/MATLAB", "/Applications"])
    hits = {p for r in roots if r for p in glob.glob(os.path.join(r, "*R20*", "bin", exe))}
    return max(hits, key=_release_key) if hits else ""


def _common_head(outs: str, args: str, title: str) -> list[str]:
    return [f"function [{outs}] = dq_model({args})",
            "%#codegen",
            f"% TorqueForge: {title}",
            "p = tf_lut.p;",
            "th = p*theta_m + tf_lut.theta_offset_el*pi/180;  % d-axis from the phase-A axis [rad el.]",
            "w = p*omega_m;",
            "k = 2*pi/3;",
            "ud = 2/3*(u_abc(1)*cos(th) + u_abc(2)*cos(th - k) + u_abc(3)*cos(th + k));",
            "uq = -2/3*(u_abc(1)*sin(th) + u_abc(2)*sin(th - k) + u_abc(3)*sin(th + k));"]


def info_names(method: str, field: str) -> list[str]:
    """Names of the signals of the info bus of a model (``method`` "dl" / "if", ``field`` "" / "voltage"), in the
    order of the ``info`` vector of its MATLAB Function block."""
    f = field == "voltage"
    names = ["u_a", "u_b", "u_c", "u_d", "u_q"] + (["u_f"] if f else []) + ["i_a", "i_b", "i_c", "i_d", "i_q"] \
        + (["i_f"] if f else []) + ["psi_d", "psi_q"] + (["psi_f"] if f else []) \
        + ["theta_el", "omega_el", "theta_m", "omega_m", "T_e", "P_el", "P_mech"]
    if method == "dl":
        names += ["L_dd", "L_dq", "L_qd", "L_qq"] + (["L_df", "L_qf", "L_fd", "L_fq", "L_ff"] if f else [])
    return names + ["outside_maps"]


def warning_function_code(method: str, field: str) -> list[str]:
    """MATLAB Function block of the triggered subsystem map_warning (rising edge of outside_maps): a warning with the
    time, the currents and the range of the maps each time the operating point leaves the maps."""
    f = field == "voltage"
    names = info_names(method, field)
    cur = "i_d = %.4g A, i_q = %.4g A" + (", i_f = %.4g A" if f else "")
    rng = "i_d %.4g ... %.4g A, i_q %.4g ... %.4g A" + (", i_f %.4g ... %.4g A" if f else "")
    vals = ", ".join(f"info({names.index(n) + 1})" for n in ("i_d", "i_q") + (("i_f",) if f else ()))
    lims = ("tf_lut.id(1), tf_lut.id(end), tf_lut.iq(1), tf_lut.iq(end)"
            + (", tf_lut.i_f(1), tf_lut.i_f(end)" if f else ""))
    what = "operating point" if method == "if" else "current"
    return ["function map_warning(info, t, tf_lut)",
            "%#codegen",
            "% TorqueForge: runs each time outside_maps rises (the operating point leaves the maps)",
            "coder.extrinsic('warning');",
            (f"warning('TorqueForge:outsideMaps', ['TorqueForge: at t = %.6g s the {what} left the maps the model was "
             f"built with (' '{cur}; maps: {rng}' '). The tables are held at their edge - the model is not valid "
             f"there.'], t, {vals}, {lims});")]


def dl_function_code(harmonics: bool, field: str = "") -> list[str]:
    """MATLAB Function block of a differential-inductance model, the state x integrated outside. ``field``: "" (no
    field winding) – ``[dx, i_abc, T, info] = dq_model(u_abc, theta_m, omega_m, x, tf_lut)`` with x = [i_d; i_q];
    "voltage" (field winding) – x = [i_d; i_q; i_f], the input u_f after x and the output i_f before info, the 3×3
    system

        [L_dd L_dq L_df; L_qd L_qq L_qf; L_fd L_fq L_ff]·dx/dt
            = [u_d − R_s·i_d − ω(∂ψ_d/∂θ − ψ_q); u_q − R_s·i_q − ω(∂ψ_q/∂θ + ψ_d); u_f − R_f·i_f − ω·∂ψ_f/∂θ].

    Amplitude-invariant Park transform with the d-axis θ_el = p·θ_mech + θ_offset from the phase-A axis (as
    TorqueForge); the tables are looked up linearly, the currents clamped to their range. ``info``: the signals of
    :func:`info_names` (outside_maps: the currents beyond the maps, the tables held at their edge)."""
    if field not in ("", "voltage"):
        raise ValueError("The field winding is always modelled with its voltage equation.")
    sfx = "_th" if harmonics else ""
    volt = field == "voltage"
    ax = ["tf_lut.id", "tf_lut.iq"] + (["tf_lut.theta_el"] if harmonics else []) + (["tf_lut.i_f"] if volt else [])
    at = ["cid", "ciq"] + (["th_t"] if harmonics else []) + (["cif"] if volt else [])
    look = lambda t: f"interpn({', '.join(ax)}, tf_lut.{t}, {', '.join(at)})"
    args = "u_abc, theta_m, omega_m, x" + (", u_f" if volt else "") + ", tf_lut"
    outs = "dx, i_abc, T" + (", i_f" if volt else "") + ", info"
    title = ("differential-inductance model " + ("with spatial harmonics" if harmonics else "(fundamental)")
             + (", field winding with its voltage equation (3x3)" if volt else ""))
    lines = _common_head(outs, args, title)
    lines += ["cid = min(max(x(1), tf_lut.id(1)), tf_lut.id(end));",
              "ciq = min(max(x(2), tf_lut.iq(1)), tf_lut.iq(end));"]
    if volt:
        lines.append("cif = min(max(x(3), tf_lut.i_f(1)), tf_lut.i_f(end));")
    if harmonics:
        lines.append("th_t = mod(th*180/pi - tf_lut.theta_el(1), tf_lut.theta_period_el) + tf_lut.theta_el(1);")
    lines += [f"psid = {look('psid' + sfx)};", f"psiq = {look('psiq' + sfx)};"]
    if volt:
        lines += [f"psif = {look('psif' + sfx)};",
                  f"L = [{look('Ldd' + sfx)}, {look('Ldq' + sfx)}, {look('Ldf' + sfx)}; ...",
                  f"     {look('Lqd' + sfx)}, {look('Lqq' + sfx)}, {look('Lqf' + sfx)}; ...",
                  f"     {look('Lfd' + sfx)}, {look('Lfq' + sfx)}, {look('Lff' + sfx)}];"]
    else:
        lines.append(f"L = [{look('Ldd' + sfx)}, {look('Ldq' + sfx)}; {look('Lqd' + sfx)}, {look('Lqq' + sfx)}];")
    if harmonics:
        lines += [f"dpsid = {look('dpsid_dth')};", f"dpsiq = {look('dpsiq_dth')};", f"T = {look('Te_th')};"]
        if volt:
            lines.append(f"dpsif = {look('dpsif_dth')};")
    else:
        lines += ["dpsid = 0; dpsiq = 0;", "T = 1.5*p*(psid*x(2) - psiq*x(1));"] + (["dpsif = 0;"] if volt else [])
    rhs = "ud - tf_lut.Rs*x(1) - w*(dpsid - psiq); uq - tf_lut.Rs*x(2) - w*(dpsiq + psid)"
    if volt:
        rhs += "; u_f - tf_lut.Rf*x(3) - w*dpsif"
    n = 3 if volt else 2
    lines += [f"dx = L \\ [{rhs}];",
              ("i_abc = [x(1)*cos(th) - x(2)*sin(th); x(1)*cos(th - k) - x(2)*sin(th - k); "
               "x(1)*cos(th + k) - x(2)*sin(th + k)];"),
              f"outside = any(x(1:{n}) ~= [cid; ciq" + ("; cif" if volt else "") + "]);"]
    if volt:
        lines.append("i_f = x(3);")
    p_el = "1.5*(ud*x(1) + uq*x(2))" + (" + u_f*x(3)" if volt else "")
    l_info = "L(1,1); L(1,2); L(2,1); L(2,2)" + ("; L(1,3); L(2,3); L(3,1); L(3,2); L(3,3)" if volt else "")
    lines.append("info = [u_abc(:); ud; uq; " + ("u_f; " if volt else "") + f"i_abc(:); x(1:{n}); psid; psiq; "
                 + ("psif; " if volt else "") + f"mod(th, 2*pi); w; mod(theta_m, 2*pi); omega_m; T; {p_el}; "
                 f"T*omega_m; {l_info}; double(outside)];")
    return lines


def if_function_code(harmonics: bool, field: str = "", rotated: bool = False) -> list[str]:
    """MATLAB Function block of an inverse-flux model, the state x (the fluxes) integrated outside: the signature as
    :func:`dl_function_code`, x = [ψ_d; ψ_q] ("voltage": [ψ_d; ψ_q; ψ_f]),

        dψ_d/dt = u_d − R_s·i_d + ω·ψ_q,   dψ_q/dt = u_q − R_s·i_q − ω·ψ_d,   (dψ_f/dt = u_f − R_f·i_f)

    with the currents from the inverse maps i(ψ[, θ]) – the fluxes as states carry the rotor-angle dependence
    themselves (no ∂ψ/∂θ term). ``rotated``: the flux grid in the principal axes z = Vᵀ·(ψ − c) of the maps
    (``tf_lut.inv_V``, ``tf_lut.inv_c``, axes ``tf_lut.z1_ax`` …). Torque: 3/2·p·(ψ_d·i_q − ψ_q·i_d), spatial
    harmonics the FEMM torque over (ψ, θ). A warning when the currents leave the current range of the maps or the
    fluxes the flux grid (outside_maps)."""
    if field not in ("", "voltage"):
        raise ValueError("The field winding is always modelled with its voltage equation.")
    sfx = "_th" if harmonics else ""
    volt = field == "voltage"
    n = 3 if volt else 2
    grid = [f"tf_lut.z{j + 1}_ax" for j in range(n)] if rotated else \
        ["tf_lut.psid_ax", "tf_lut.psiq_ax", "tf_lut.psif_ax"][:n]
    cz = ["cz1", "cz2", "cz3"][:n]
    ax = grid + (["tf_lut.inv_theta_el"] if harmonics else [])
    at = cz + (["th_t"] if harmonics else [])
    look = lambda t: f"interpn({', '.join(ax)}, tf_lut.{t}, {', '.join(at)})"
    args = "u_abc, theta_m, omega_m, x" + (", u_f" if volt else "") + ", tf_lut"
    outs = "dx, i_abc, T" + (", i_f" if volt else "") + ", info"
    title = ("inverse-flux model " + ("with spatial harmonics" if harmonics else "(fundamental)")
             + (", field winding with its voltage equation" if volt else "")
             + (", flux grid in the principal axes (PCA)" if rotated else ""))
    lines = _common_head(outs, args, title)
    lines.append(f"z = tf_lut.inv_V.' * (x(1:{n}) - tf_lut.inv_c);  % principal axes of the maps" if rotated
                 else f"z = x(1:{n});")
    lines += [f"{c} = min(max(z({j + 1}), {g}(1)), {g}(end));" for j, (c, g) in enumerate(zip(cz, grid))]
    if harmonics:
        lines.append("th_t = mod(th*180/pi - tf_lut.theta_el(1), tf_lut.theta_period_el) + tf_lut.theta_el(1);")
    lines += [f"id = {look('inv_id' + sfx)};", f"iq = {look('inv_iq' + sfx)};"]
    if volt:
        lines.append(f"ifd = {look('inv_if' + sfx)};")
    lines.append(f"T = {look('inv_Te_th')};" if harmonics else "T = 1.5*p*(x(1)*iq - x(2)*id);")
    rhs = "ud - tf_lut.Rs*id + w*x(2); uq - tf_lut.Rs*iq - w*x(1)" + ("; u_f - tf_lut.Rf*ifd" if volt else "")
    cur = "[id; iq" + ("; ifd" if volt else "") + "]"
    lo = "[tf_lut.id(1); tf_lut.iq(1)" + ("; tf_lut.i_f(1)" if volt else "") + "]"
    hi = "[tf_lut.id(end); tf_lut.iq(end)" + ("; tf_lut.i_f(end)" if volt else "") + "]"
    lines += [f"dx = [{rhs}];",
              "i_abc = [id*cos(th) - iq*sin(th); id*cos(th - k) - iq*sin(th - k); id*cos(th + k) - iq*sin(th + k)];",
              f"cur = {cur};",
              f"outside = any(z ~= [{'; '.join(cz)}]) || any(cur < {lo} | cur > {hi});"]
    if volt:
        lines.append("i_f = ifd;")
    p_el = "1.5*(ud*id + uq*iq)" + (" + u_f*ifd" if volt else "")
    lines.append("info = [u_abc(:); ud; uq; " + ("u_f; " if volt else "") + f"i_abc(:); cur; x(1:{n}); "
                 f"mod(th, 2*pi); w; mod(theta_m, 2*pi); omega_m; T; {p_el}; T*omega_m; double(outside)];")
    return lines


def _ports_and_mask(sub: str, field: str, method: str) -> list[str]:
    """Inports / outports of a model subsystem and its mask (cross-section image, port labels). ``field``: "" (none)
    or "voltage" (input u_f, output i_f); always the output info (the bus of :func:`info_names`)."""
    volt = field == "voltage"
    lines = [(f"add_block('simulink/Sources/In1', [{sub} '/u_abc'], 'Port', '1', 'PortDimensions', '3', "
              "'Position', [40 63 70 77]);"),
             f"add_block('simulink/Sources/In1', [{sub} '/omega_m'], 'Port', '2', 'Position', [40 143 70 157]);",
             f"add_block('simulink/Sinks/Out1', [{sub} '/i_abc'], 'Port', '1', 'Position', [760 83 790 97]);",
             f"add_block('simulink/Sinks/Out1', [{sub} '/T_e'], 'Port', '2', 'Position', [760 163 790 177]);"]
    labels = ["port_label(''input'', 1, ''u_{abc}'', ''texmode'', ''on'');",
              "port_label(''input'', 2, ''\\\\omega_m'', ''texmode'', ''on'');",
              "port_label(''output'', 1, ''i_{abc}'', ''texmode'', ''on'');",
              "port_label(''output'', 2, ''T_e'', ''texmode'', ''on'');"]
    if volt:
        lines += [f"add_block('simulink/Sources/In1', [{sub} '/u_f'], 'Port', '3', 'Position', [40 223 70 237]);",
                  f"add_block('simulink/Sinks/Out1', [{sub} '/i_f_out'], 'Port', '3', 'Position', [760 243 790 257]);"]
        labels += ["port_label(''input'', 3, ''u_f'', ''texmode'', ''on'');",
                   "port_label(''output'', 3, ''i_f'', ''texmode'', ''on'');"]
    n_info = 4 if volt else 3
    lines.append(f"add_block('simulink/Sinks/Out1', [{sub} '/info'], 'Port', '{n_info}', "
                 "'Position', [760 403 790 417]);")
    labels.append(f"port_label(''output'', {n_info}, ''info'');")
    desc = ("Inverse-flux dq model from TorqueForge: the fluxes as states, the currents from i(psi) (tables: "
            "model workspace, struct tf_lut). Output info: bus of all model quantities; a warning when the operating "
            "point leaves the maps." if method == "if" else
            "Differential-inductance dq model from TorqueForge (tables: model workspace, struct tf_lut). Output info: "
            "bus of all model quantities; a warning when the currents leave the maps.")
    lines += ["dsp = sprintf(['image(tf_img);\\n' ...",
              *[f"    '{lab}\\n' ..." for lab in labels],
              "    '']);",
              f"set_param({sub}, 'Mask', 'on', 'MaskInitialization', init, 'MaskDisplay', dsp, ...",
              "    'MaskIconOpaque', 'opaque', 'MaskIconUnits', 'normalized', 'MaskType', 'TorqueForge machine', ...",
              f"    'MaskDescription', '{desc}');"]
    return lines


def _matlab_function(blk: str, pos: str, code: list[str]) -> list[str]:
    """MATLAB lines adding a MATLAB Function block ``blk`` (a MATLAB expression) with ``code``, tf_lut a parameter."""
    return ["code = strjoin({ ...", *[f"    '{_m_str(c)}', ..." for c in code], "    }, newline);",
            f"add_block('simulink/User-Defined Functions/MATLAB Function', {blk}, 'Position', {pos});",
            f"ch = find(sfroot, '-isa', 'Stateflow.EMChart', 'Path', {blk});",
            "ch.Script = code;",
            "dat = find(ch, '-isa', 'Stateflow.Data', 'Name', 'tf_lut'); dat.Scope = 'Parameter'; dat.Tunable = false;"]


def _subsystem(title: str, row: int, method: str, harmonics: bool, field: str = "", rotated: bool = False) -> list[str]:
    """MATLAB lines that build one model subsystem: ``method`` "dl" (differential inductances, the currents as
    states) or "if" (inverse flux, the fluxes as states); ``field`` as :func:`dl_function_code`, ``rotated`` as
    :func:`if_function_code`. The info vector of the MATLAB Function block goes through a demux into a bus creator
    with the named signals of :func:`info_names` (output info)."""
    y = 60 + row * 300
    volt = field == "voltage"
    lines = ["", f"%% {title}", f"sub = [mdl '/{title}'];",
             f"add_block('simulink/Ports & Subsystems/Subsystem', sub, 'Position', [300 {y} 520 {y + 220}]);",
             "Simulink.SubSystem.deleteContents(sub);"]
    lines += _ports_and_mask("sub", field, method)
    inverse = method == "if"
    code = if_function_code(harmonics, field, rotated) if inverse else dl_function_code(harmonics, field)
    ic = ("tf_lut.psi0_th" if harmonics else "tf_lut.psi0") if inverse else f"zeros({3 if volt else 2}, 1)"
    names = info_names(method, field)
    info_out = 5 if volt else 4
    ws = "[sub '/map_warning']"
    lines += _matlab_function("[sub '/dq_model']", "[300 50 460 250]", code)
    lines += [("add_block('simulink/Continuous/Integrator', [sub '/theta_m'], 'InitialCondition', 'tf_lut.theta_m0', "
               "'Position', [150 100 190 130]);"),
              (f"add_block('simulink/Continuous/Integrator', [sub '/x'], 'InitialCondition', '{ic}', "
               "'Position', [360 290 400 320], 'Orientation', 'left');"),
              "add_block('simulink/Sources/Clock', [sub '/t'], 'Position', [540 560 570 590]);",
              (f"add_block('simulink/Signal Routing/Demux', [sub '/info_demux'], 'Outputs', '{len(names)}', "
               f"'Position', [540 300 545 {300 + 12 * len(names)}]);"),
              (f"add_block('simulink/Signal Routing/Bus Creator', [sub '/info_bus'], 'Inputs', '{len(names)}', "
               f"'Position', [640 300 645 {300 + 12 * len(names)}]);"),
              "add_line(sub, 'u_abc/1', 'dq_model/1', 'autorouting', 'smart');",
              "add_line(sub, 'omega_m/1', 'theta_m/1', 'autorouting', 'smart');",
              "add_line(sub, 'theta_m/1', 'dq_model/2', 'autorouting', 'smart');",
              "add_line(sub, 'omega_m/1', 'dq_model/3', 'autorouting', 'smart');",
              "add_line(sub, 'x/1', 'dq_model/4', 'autorouting', 'smart');",
              "add_line(sub, 'dq_model/1', 'x/1', 'autorouting', 'smart');",
              "add_line(sub, 'dq_model/2', 'i_abc/1', 'autorouting', 'smart');",
              "add_line(sub, 'dq_model/3', 'T_e/1', 'autorouting', 'smart');",
              f"add_line(sub, 'dq_model/{info_out}', 'info_demux/1', 'autorouting', 'smart');",
              "names = {" + ", ".join(f"'{nm}'" for nm in names) + "};",
              "for j = 1:numel(names)",
              "    h = add_line(sub, sprintf('info_demux/%d', j), sprintf('info_bus/%d', j));",
              "    set_param(h, 'Name', names{j});",
              "end",
              "add_line(sub, 'info_bus/1', 'info/1', 'autorouting', 'smart');",
              "% warning each time the operating point leaves the maps: triggered by the rising edge of outside_maps",
              f"add_block('simulink/Ports & Subsystems/Subsystem', {ws}, 'Position', [640 540 720 600]);",
              f"Simulink.SubSystem.deleteContents({ws});",
              f"add_block('simulink/Ports & Subsystems/Trigger', [{ws} '/outside_maps'], 'TriggerType', 'rising');",
              f"add_block('simulink/Sources/In1', [{ws} '/info'], 'Port', '1', 'Position', [40 60 70 74]);",
              f"add_block('simulink/Sources/In1', [{ws} '/t'], 'Port', '2', 'Position', [40 120 70 134]);"]
    lines += _matlab_function(f"[{ws} '/warn']", "[150 50 300 150]", warning_function_code(method, field))
    lines += [f"add_line({ws}, 'info/1', 'warn/1');",
              f"add_line({ws}, 't/1', 'warn/2');",
              f"add_line(sub, 'dq_model/{info_out}', 'map_warning/1', 'autorouting', 'smart');",
              "add_line(sub, 't/1', 'map_warning/2', 'autorouting', 'smart');",
              f"add_line(sub, 'info_demux/{len(names)}', 'map_warning/Trigger', 'autorouting', 'smart');"]
    if volt:
        lines += ["add_line(sub, 'u_f/1', 'dq_model/5', 'autorouting', 'smart');",
                  "add_line(sub, 'dq_model/4', 'i_f_out/1', 'autorouting', 'smart');"]
    return lines


def build_script(name: str, mat_file: str, img_file: str, models, info: dict) -> str:
    """MATLAB script that builds ``name``.slx with one masked subsystem per model of ``models`` ((kind, method))."""
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    field = info.get("field_model", "")  # "" (no field winding) or "voltage" (3x3, u_f)
    harm = info.get("theta_period")
    rotated = bool(info.get("inv_rotated"))
    volt = field == "voltage"
    lines = [f"%% build_{name}  -  Simulink models of the machine \"{info.get('machine', name)}\"",
             f"% Created by TorqueForge on {stamp}. Run in MATLAB with Simulink: creates {name}.slx in this folder.",
             "%",
             "% One masked subsystem per model, all with the inputs u_abc [V] (3 phases), omega_m [rad/s mech., the",
             "% rotor speed]" + (" and u_f [V, field voltage]" if volt else "")
             + " and the outputs i_abc [A], T_e [Nm]" + (", i_f [A]" if volt else "") + " and info (a bus of all model",
             "% quantities: u_abc, u_dq, i_abc, i_dq, fluxes, theta_el, omega_el, theta_m, omega_m, torque, powers,",
             "% outside_maps; diff-L models also the inductances). A warning each time the operating point leaves the",
             "% maps the model was built with (the tables are held at their edge there):"]
    for kind, method in models:
        lines.append(f"%   {MODEL_TITLES[(kind, method)]}")
    lines += ["%",
              "% Differential-inductance models (state i_dq, Park transform amplitude-invariant):",
              "%   L*di/dt = u_dq - Rs*i - w*(dpsi/dtheta + J*psi),  J*psi = [-psi_q; psi_d],  w = p*omega_m,",
              "%   theta_m = integral of omega_m (start tf_lut.theta_m0 = 0: the rotor angle 0 of TorqueForge),",
              "%   theta_el = p*theta_m + tf_lut.theta_offset_el (d-axis from the phase-A axis).",
              *(["% Field winding (state i_f, 3x3): [Ldd Ldq Ldf; Lqd Lqq Lqf; Lfd Lfq Lff]*d[id; iq; if]/dt =",
                 "%   [ud - Rs*id - w*(dpsid/dth - psiq); uq - Rs*iq - w*(dpsiq/dth + psid); uf - Rf*if - w*dpsif/dth]."]
                if volt else []),
              *(["% Inverse-flux models (state psi_dq" + (", psi_f" if field == "voltage" else "") + "):",
                 "%   dpsi_d/dt = u_d - Rs*i_d + w*psi_q,  dpsi_q/dt = u_q - Rs*i_q - w*psi_d"
                 + (",  dpsi_f/dt = u_f - Rf*i_f" if field == "voltage" else "") + ",",
                 ("%   i = i(z[, theta]) from the inverse maps (tf_lut.inv_*) on the flux grid in the principal axes "
                  "z = inv_V'*(psi - inv_c)" if rotated else
                  "%   i = i(psi[, theta]) from the inverse maps (tf_lut.inv_*, axes tf_lut.psid_ax, tf_lut.psiq_ax"
                  + (", tf_lut.psif_ax" if volt else "") + ")") + ", start: tf_lut.psi0 (zero current)."]
                if any(m == "if" for _, m in models) else []),
              f"% Tables: {mat_file} -> model workspace, struct tf_lut (axes tf_lut.id, tf_lut.iq"
              + (", tf_lut.theta_el" if harm else "") + (", tf_lut.i_f" if field else "") + ").",
              f"%   {info.get('mirror_note', '')}",
              f"%   {info.get('rotor_note', '')}",
              "",
              f"mdl  = '{name}';",
              "here = fileparts(mfilename('fullpath'));",
              f"img  = '{img_file}';   % SVG (vector, R2023a and later) ...",
              f"png  = '{img_file[:-4]}.png';   % ... else this PNG",
              f"matf = '{mat_file}';",
              "",
              "if bdIsLoaded(mdl), close_system(mdl, 0); end",
              "if exist(fullfile(here, [mdl '.slx']), 'file'), delete(fullfile(here, [mdl '.slx'])); end",
              "new_system(mdl);",
              "",
              "%% tables -> model workspace (numbers in tf_lut, texts in tf_info)",
              "s = load(fullfile(here, matf)); f = fieldnames(s); tf_lut = struct(); tf_info = struct();",
              "for n = 1:numel(f)",
              "    v = s.(f{n});",
              "    if ischar(v) || isstring(v), tf_info.(f{n}) = char(v); else, tf_lut.(f{n}) = double(v); end",
              "end",
              "if ~isfinite(tf_lut.Rs), warning('TorqueForge: no phase resistance - Rs = 0 used.'); tf_lut.Rs = 0; end",
              "if isfield(tf_lut, 'Rf') && ~isfinite(tf_lut.Rf), warning('TorqueForge: no field resistance - Rf = 0 used.'); tf_lut.Rf = 0; end",
              "hws = get_param(mdl, 'ModelWorkspace');",
              "assignin(hws, 'tf_lut', tf_lut); assignin(hws, 'tf_info', tf_info);",
              "",
              "% mask image: the SVG as vector graphic where Simulink supports it",
              "init = sprintf(['d = fileparts(get_param(bdroot(gcbh), ''FileName''));\\n' ...",
              "    'svg = exist(''isMATLABReleaseOlderThan'', ''file'') && ~isMATLABReleaseOlderThan(''R2023a'');\\n' ...",
              "    'if svg, f = ''%s''; else, f = ''%s''; end\\n' ...",
              "    'if ~isempty(d) && isfile(fullfile(d, f)), f = fullfile(d, f); end\\n' ...",
              "    'if svg, tf_img = f; else, tf_img = imread(f); end'], img, png);"]
    for row, (kind, method) in enumerate(models):
        lines += _subsystem(MODEL_TITLES[(kind, method)], row, method, kind == "harmonics", field, rotated)
    lines += ["",
              "save_system(mdl, fullfile(here, [mdl '.slx']));",
              "fprintf('TorqueForge: %s.slx created in %s\\n', mdl, here);"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- files
def write_simulation_model(folder: str, name: str, machine, maps, models, mirror: bool = True,
                           r_phase: float = math.nan, r_field: float = math.nan, n_psi: int = 40,
                           rotated: bool = False, refine: int = 1, refine_th: int = 1, progress=None) -> dict:
    """Tables, cross-section image and build script of the ticked ``models`` (``settings.sim_models``) from the
    simulation model's ``maps`` into ``folder`` (inverse-flux models: ``n_psi`` points per flux axis, ``rotated``: the
    flux grid in the principal axes, as :func:`torqueforge.inverse_flux.inverse_tables`; ``refine`` / ``refine_th``:
    the forward tables on subdivided current / position axes, :func:`refine_tables` – the inverse maps from the maps
    themselves). ``progress(stage, share)``: the stage being worked on ("refine", "invert", "write"), ``share`` 0 … 1
    while inverting (else None). Returns ``{"paths", "tables", "name", "notes"}``."""
    from scipy.io import savemat

    from .femm.runner import dq_angle

    models = tuple(models)
    if not models:
        raise ValueError("Tick at least one simulation model.")
    os.makedirs(folder, exist_ok=True)
    name = model_name(name)
    mat_file, m_file = f"{name}_tables.mat", f"build_{name}.m"
    svg_file, png_file = f"{name}_cross_section.svg", f"{name}_cross_section.png"
    tables = sim_tables(maps, models, mirror)
    notes = []
    top = _levels(maps)[0]
    harmonics = any(kind == "harmonics" for kind, _ in models)
    if harmonics and "theta_el" not in tables:
        notes.append("The maps hold no values per rotor position: the spatial-harmonics models cannot be built – "
                     "run the simulation model analysis again.")
        models = tuple(m for m in models if m[0] != "harmonics")
    model = top.model
    theta_offset = float(dq_angle(model, 0.0)) if hasattr(model, "a_axis_el") else 90.0
    say = progress if progress is not None else (lambda stage, share=None: None)
    base = tables
    if max(refine, refine_th if harmonics else 1) > 1:
        say("refine", None)
    tables = refine_tables(base, refine, refine_th if harmonics else 1)
    if tables is not base:
        n_new = int(np.prod([len(tables[k]) for k in ("id", "iq", "i_f") if k in tables]))
        n_old = int(np.prod([len(base[k]) for k in ("id", "iq", "i_f") if k in base]))
        notes.append(f"Forward tables refined from the map splines: {n_old} → {n_new} current points"
                     + (f", {len(base['theta_el']) - 1} → {len(tables['theta_el']) - 1} positions"
                        if "theta_el" in base and len(tables["theta_el"]) != len(base["theta_el"]) else "") + ".")
    data = {k: v for k, v in tables.items() if k != "src"}
    data |= {"Rs": float(r_phase), "theta_offset_el": theta_offset, "theta_m0": 0.0, "machine": machine.name,
             "mirror": int(bool(mirror))}
    if tables.get("field_model") == "voltage":
        data["Rf"] = float(r_field)
    if any(method == "if" for _, method in models):
        say("invert", 0.0)
        inv = inverse_tables(base, any(m == ("harmonics", "if") for m in models), n_psi, theta_offset, rotated,
                             progress=lambda share: say("invert", share))
        tables |= inv
        data |= inv
        notes.append(f"Inverse maps: {100 * inv['inv_reached']:.0f} % of the flux grid lies inside the current range "
                     "(inverted exactly), the rest on the maps continued with the inductance of their edge"
                     + (" (flux grid in the principal axes of the maps)." if rotated else "."))
    say("write", None)
    savemat(os.path.join(folder, mat_file), data, do_compression=True)
    if tables is not base:  # (refined: the size Simulink holds in the model workspace)
        mb = sum(np.asarray(v).nbytes for v in data.values() if isinstance(v, np.ndarray)) / 2**20
        notes.append(f"Tables {mb:.0f} MB in memory" + (" – large: loading and saving the .slx gets slow, fewer "
                                                         "subdivisions keep it smaller." if mb > 200 else "."))
    save_cross_section(machine, [os.path.join(folder, svg_file), os.path.join(folder, png_file)])
    span = float(getattr(top, "rotor_span_el", 0.0))
    info = {"machine": machine.name, "field_model": tables.get("field_model", ""), "inv_rotated": "inv_V" in tables,
            "theta_period": tables.get("theta_period_el"),
            "mirror_note": ("i_q < 0 mirrored from i_q > 0 (machine symmetric about the d-axis)." if mirror else
                            "i_q >= 0 only (no mirror)."),
            "rotor_note": (f"Maps solved at every position of {span:g} deg el. from theta_el = 0 (fundamental tables: "
                           "the mean)." if span else "Maps solved at one rotor position (theta_el = 0).")}
    with open(os.path.join(folder, m_file), "w", encoding="utf-8") as f:
        f.write(build_script(name, mat_file, svg_file, models, info))
    paths = {"script": os.path.join(folder, m_file), "tables": os.path.join(folder, mat_file),
             "image": os.path.join(folder, svg_file), "image_png": os.path.join(folder, png_file)}
    return {"paths": paths, "tables": tables, "name": name, "notes": notes}
