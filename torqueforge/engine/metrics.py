"""Key figures of a session's results as plain numbers with stable names – the objectives and constraints of an
optimiser, the columns of a batch table.

Two groups:

* curated names (``torque_mean``, ``torque_ripple``, ``cogging_pkpk``, ``losses_total``, ``eta_peak`` …) taken from
  the result objects – present when the analysis that gives them ran;
* every number of the results table as ``table.<section>.<quantity>`` (lower case, words joined by ``_``), so that
  nothing the GUI shows is out of reach.
"""

from __future__ import annotations

import math
import re

import numpy as np

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def slug(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text).lower().replace("–", "-")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "x"


def _add(out: dict, name: str, fn) -> None:
    try:
        v = float(fn())
    except Exception:  # noqa: BLE001 – a figure the results cannot give
        return
    if math.isfinite(v):
        out[name] = v


def metrics_of(session) -> dict[str, float]:
    """``{name: value}`` of the session's current results (empty without results)."""
    r = session.results
    if r is None:
        return {}
    out: dict[str, float] = {}
    if r.static is not None:
        _add(out, "static_torque", lambda: r.static.torque_nm)
    if r.rotation is not None:
        t = r.rotation.torque
        _add(out, "torque_mean", lambda: np.mean(t))
        _add(out, "torque_ripple", lambda: np.ptp(t))
        _add(out, "torque_ripple_pct", lambda: 100 * np.ptp(t) / abs(np.mean(t)))
    if r.open_circuit is not None:
        _add(out, "cogging_pkpk", lambda: np.ptp(r.open_circuit.torque))
        _add(out, "back_emf_line_peak", lambda: np.max(np.abs(r.open_circuit.line_emf()[1])))
    if r.iron_losses is not None:
        _add(out, "losses_total", lambda: r.iron_losses.total)
        _add(out, "losses_magnets", lambda: r.iron_losses.magnet_total)
        _add(out, "losses_copper", lambda: r.iron_losses.copper_total)
    for key, em in (r.efficiency_maps or {}).items():
        _add(out, f"eta_peak.{key}", lambda em=em: em.peak("eta")[0])
    if r.torque_speed is not None:
        ts = r.torque_speed
        _add(out, "torque_max", lambda: np.nanmax(ts.torque))
        _add(out, "power_max", lambda: np.nanmax(ts.power))
    if r.mechanics:
        for k, v in r.mechanics.items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                _add(out, f"mechanics.{slug(k)}", lambda v=v: v)
    return out | table_metrics(r.summary())


def table_metrics(rows) -> dict[str, float]:
    """``table.<section>.<quantity>`` of every row (section, quantity, value, unit) of a results table that holds
    exactly one number (a repeated name: numbered)."""
    out: dict[str, float] = {}
    seen: dict[str, int] = {}
    for sec, q, v, _unit in rows:
        nums = _NUM.findall(str(v).replace("−", "-"))
        if len(nums) != 1:
            continue
        name = f"table.{slug(sec)}.{slug(q)}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name += f".{seen[name]}"
        out[name] = float(nums[0])
    return out
