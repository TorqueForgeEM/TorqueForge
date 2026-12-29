"""The key figures and charts of the web front end as plain data, from the current results of a session.

:func:`charts_of` lists the charts the results allow, for every machine class:

* ``{"id", "kind": "lines", "title", "note", "x", "y", "series"}`` with ``x`` / ``y`` ``{"label", "unit"}`` and the
  series ``{"name", "x", "y"}``;
* ``{"id", "kind": "map", "title", "note", "x", "y", "z", "grid", "levels", "line"}`` with ``grid`` ``{"x", "y", "z"}``
  as rows of equal length (a point outside the operating range: z = None), ``levels`` the limits of the colour bands
  and ``line`` a curve to draw over them (the maximum torque), or None.

:func:`figures_of` picks the key figures of ``session.metrics()`` that have a place on the page.
"""

from __future__ import annotations

import math
import traceback

import numpy as np

MAX_POINTS = 1500  # of a line
MAX_SIDE = 61  # points along one side of a map
PHASES = ("Phase A", "Phase B", "Phase C")
POSITION = {"label": "Rotor position", "unit": "° el."}
SPEED = {"label": "Speed", "unit": "rpm"}
TORQUE = {"label": "Torque", "unit": "Nm"}

# name in metrics() -> (label, unit, factor)
FIGURES = {"static_torque": ("Torque, single position", "Nm", 1), "torque_mean": ("Mean torque", "Nm", 1),
           "torque_ripple": ("Torque ripple, peak to peak", "Nm", 1), "torque_ripple_pct": ("Torque ripple", "%", 1),
           "cogging_pkpk": ("Cogging torque, peak to peak", "Nm", 1),
           "back_emf_line_peak": ("Induced voltage, line to line, peak", "V", 1),
           "back_emf_phase_peak": ("Induced voltage, phase, peak", "V", 1),
           "losses_total": ("Total losses", "W", 1), "torque_max": ("Maximum torque", "Nm", 1),
           "power_max": ("Maximum power", "kW", 1e-3), "phase_resistance": ("Phase resistance", "mΩ", 1e3)}


def figures_of(metrics: dict) -> list[dict]:
    """The key figures ``{"label", "value", "unit"}`` in the order of :data:`FIGURES`, then the peak efficiencies."""
    from ..femm.efficiency import STRATEGIES

    out = [{"label": label, "value": metrics[name] * k, "unit": unit}
           for name, (label, unit, k) in FIGURES.items() if name in metrics]
    peaks = {k.partition(".")[2]: v for k, v in metrics.items() if k.startswith("eta_peak.")}
    return out + [{"label": "Peak efficiency" + (f", {STRATEGIES.get(s, s)}" if len(peaks) > 1 else ""), "value": v,
                   "unit": "%"} for s, v in peaks.items()]


def charts_of(session) -> list[dict]:
    """The charts of the current results (none: an empty list)."""
    r = session.results
    if r is None:
        return []
    out: list[dict] = []
    for part in (_studies3d if session.machine_class != "radial" else _studies, _angle_sweep, _flux_maps,
                 _torque_speed, _efficiency):
        try:
            out += part(r)
        except Exception:  # noqa: BLE001 – a defect in one chart: the others and the table are still shown
            traceback.print_exc()
    return out


# ---------------------------------------------------------------------------------------------- helpers
def _numbers(a, digits: int = 6) -> list:
    """An array (1-D or 2-D) as lists of numbers with ``digits`` significant digits; not finite: None."""
    a = np.asarray(a, dtype=float)
    if a.ndim > 1:
        return [_numbers(row, digits) for row in a]
    return [float(f"{v:.{digits}g}") if math.isfinite(v) else None for v in a.tolist()]


def _pick(n: int, most: int) -> np.ndarray:
    """At most ``most`` of ``n`` indices, evenly spread, with both ends."""
    return np.arange(n) if n <= most else np.unique(np.linspace(0, n - 1, most).round().astype(int))


def _lines(cid: str, title: str, x: dict, y: dict, series, note: str = "") -> dict:
    """``series``: ``(name, x values, y values)``."""
    out = []
    for name, xs, ys in series:
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        keep = _pick(len(xs), MAX_POINTS)
        out.append({"name": name, "x": _numbers(xs[keep]), "y": _numbers(ys[keep])})
    return {"id": cid, "kind": "lines", "title": title, "note": note, "x": x, "y": y, "series": out}


def _phases(angle, values) -> list[tuple]:
    values = np.asarray(values, dtype=float)
    return [(name, angle, values[:, k]) for k, name in enumerate(PHASES)]


def _levels(z, n: int = 9) -> list[float]:
    """Round limits of at most ``n`` + 1 colour bands over the finite values of ``z``."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0 or not float(np.ptp(z)) > 0:
        return []
    lo, hi = float(z.min()), float(z.max())
    raw = (hi - lo) / n
    p = 10.0 ** math.floor(math.log10(raw))
    step = next(s * p for s in (1, 2, 2.5, 5, 10) if s * p >= raw * (1 - 1e-9))
    lo, hi = lo + 0.01 * (hi - lo), hi - 0.01 * (hi - lo)  # (no band for a sliver at the ends)
    first = math.floor(lo / step) + 1
    return [float(f"{k * step:.6g}") for k in range(first, first + n + 1) if k * step < hi]


def _map(cid: str, title: str, x: dict, y: dict, z: dict, grid, note: str = "", levels=None, line=None) -> dict:
    gx, gy, gz = (np.asarray(a, dtype=float) for a in grid)
    i, j = np.ix_(_pick(gz.shape[0], MAX_SIDE), _pick(gz.shape[1], MAX_SIDE))
    gx, gy, gz = gx[i, j], gy[i, j], gz[i, j]
    return {"id": cid, "kind": "map", "title": title, "note": note, "x": x, "y": y, "z": z,
            "grid": {"x": _numbers(gx), "y": _numbers(gy), "z": _numbers(gz)},
            "levels": _levels(gz) if levels is None else levels, "line": line}


# ---------------------------------------------------------------------------------------------- studies over the rotor position
def _voltage_title(no_load: bool) -> str:
    return "Induced voltage at no load" if no_load else "Induced voltage at the operating point"


def _flux_title(no_load: bool) -> str:
    return "Flux linkage at no load" if no_load else "Flux linkage at the operating point"


def _studies(r) -> list[dict]:
    """Radial flux: rotation and open circuit (``SweepResult``)."""
    out = []
    for sweep, no_load in ((r.rotation, False), (r.open_circuit, True)):
        if sweep is None or len(sweep.angle_el) < 2:
            continue
        cid = "open_circuit" if no_load else "rotation"
        out.append(_lines(f"{cid}_torque", "Cogging torque" if no_load else "Torque over rotor position", POSITION,
                          TORQUE, [("Torque", sweep.angle_el, sweep.torque)]))
        per_turn = sweep.current_unit != "A"
        angle, psi = sweep.flux_linkage_full_period()
        out.append(_lines(f"{cid}_flux", _flux_title(no_load), POSITION,
                          {"label": "Flux linkage", "unit": "Wb per turn" if per_turn else "Wb"}, _phases(angle, psi)))
        angle, e = sweep.back_emf()
        out.append(_lines(f"{cid}_voltage", _voltage_title(no_load), POSITION,
                          {"label": "Phase voltage", "unit": "V per turn" if per_turn else "V"}, _phases(angle, e),
                          f"At {sweep.speed_rpm:g} rpm."))
    return out


def _studies3d(r) -> list[dict]:
    """Axial and transverse flux: rotation and open circuit, per field model (torque) or of the best one."""
    from torqueforge3d.report3d import SOLVER_LABEL

    out = []
    for name, no_load in (("rotation", False), ("open_circuit", True)):
        studies = {m: s for m, s in getattr(r, name).items() if len(s.angles) > 1}
        if not studies:
            continue
        travelled = lambda s: s.p * (np.asarray(s.angles, dtype=float) - s.angles[0])
        out.append(_lines(f"{name}_torque", "Cogging torque" if no_load else "Torque over rotor position", POSITION,
                          TORQUE, [(SOLVER_LABEL.get(m, m), travelled(s), s.torque) for m, s in studies.items()]))
        best = next(m for m in ("fem3d", "hybrid", "slices", *studies) if m in studies)
        s = studies[best]
        note = f"Field model: {SOLVER_LABEL.get(best, best)}." if len(studies) > 1 else ""
        angle, psi = s.full_period()
        out.append(_lines(f"{name}_flux", _flux_title(no_load), POSITION, {"label": "Flux linkage", "unit": "Wb"},
                          _phases(angle, psi), note))
        angle, e = s.back_emf()
        out.append(_lines(f"{name}_voltage", _voltage_title(no_load), POSITION, {"label": "Phase voltage", "unit": "V"},
                          _phases(angle, e), f"At {float(r.params.get('speed', 0.0)):g} rpm. {note}".strip()))
    return out


# ---------------------------------------------------------------------------------------------- maps and curves
def _angle_sweep(r) -> list[dict]:
    sweep = getattr(r, "current_angle_sweep", None) or getattr(r, "angle_sweep", None)
    if sweep is None:
        return []
    return [_lines("angle_sweep", "Torque over current angle", {"label": "Current angle from the q-axis", "unit": "° el."},
                   TORQUE, [("Torque", sweep.gammas, sweep.torque_dq)],
                   f"At {sweep.i_rated:.4g} {sweep.current_unit}.")]


def _flux_maps(r) -> list[dict]:
    fm = r.flux_map
    if fm is None:
        return []
    note = ""
    if hasattr(fm, "maps"):  # one map per field current: the one at the strongest excitation
        fm = fm.top
        note = f"At the strongest excitation, {fm.field_current:.4g} {fm.field_unit}." if fm.field_current else ""
    i_d, i_q = fm.fine_grid(MAX_SIDE)
    psi_d, psi_q = (f(i_d, i_q) for f in fm.interpolators())
    torque = 1.5 * fm.model.pole_pairs * (psi_d * i_q - psi_q * i_d)
    x = {"label": "d-axis current", "unit": fm.current_unit}
    y = {"label": "q-axis current", "unit": fm.current_unit}
    unit = "Wb per turn" if fm.flux_linkage_per_turn else "Wb"
    return [_map("flux_d", "Flux map, d-axis", x, y, {"label": "Flux linkage", "unit": unit}, (i_d, i_q, psi_d), note),
            _map("flux_q", "Flux map, q-axis", x, y, {"label": "Flux linkage", "unit": unit}, (i_d, i_q, psi_q), note),
            _map("flux_torque", "Torque over the currents", x, y, TORQUE, (i_d, i_q, torque), note)]


def _torque_speed(r) -> list[dict]:
    ts = r.torque_speed
    if ts is None:
        return []
    ok = np.isfinite(np.asarray(ts.torque, dtype=float))
    n = np.asarray(ts.speed_rpm)[ok]
    if len(n) < 2:
        return []
    note = f"Base speed {ts.base_speed:.4g} rpm." if math.isfinite(float(ts.base_speed)) else ""
    return [_lines("torque_speed", "Maximum torque over speed", SPEED, TORQUE, [("Torque", n, ts.torque[ok])], note),
            _lines("power_speed", "Maximum power over speed", SPEED, {"label": "Mechanical power", "unit": "kW"},
                   [("Power", n, np.asarray(ts.power)[ok] / 1e3)])]


ETA_LEVELS = (50.0, 60.0, 70.0, 75.0, 80.0, 85.0, 88.0, 90.0, 92.0, 94.0, 95.0, 96.0, 97.0, 98.0)


def _efficiency(r) -> list[dict]:
    out = []
    maps = getattr(r, "efficiency_maps", None) or {}
    for strategy, em in maps.items():
        line = {"name": "Maximum torque", "x": _numbers(em.speed_rpm), "y": _numbers(em.envelope)}
        for key, title, z in (("eta", "Efficiency map", {"label": "Efficiency", "unit": "%"}),
                              ("p_loss", "Loss map", {"label": "Total losses", "unit": "W"})):
            if key not in em.data:
                continue
            grid = em.contour_grid(em.data[key], em.edge.get(key))
            levels = None
            if key == "eta":
                peak = float(np.nanmax(em.data[key])) if np.isfinite(em.data[key]).any() else 0.0
                levels = [v for v in ETA_LEVELS if v < peak][-9:]
            out.append(_map(f"{key}_{strategy}", title, SPEED, TORQUE, z, grid,
                            f"{em.label}." if len(maps) > 1 else "", levels, line))
    return out
