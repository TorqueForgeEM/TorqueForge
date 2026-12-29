"""Adaptive current levels of the flux and loss maps.

Where the iron saturates depends on the geometry – a field winding may saturate within the first tenth of its current
range, a stator much later. Fixed uneven levels therefore suit one machine only. The adaptive grid keeps the even levels
of the resolution and adds a few levels where this machine needs them: first a few cheap probes (one magnetostatic
solution each, fixed rotor position) give the flux linkages along the stator current and along the field current; then
each extra level goes, one after the other, into the interval whose interpolation is worst – where the probed
characteristic departs most from the straight line between the levels around it (plus a term for the interval width,
for quantities that are curved anyway, such as torque and losses), at its point of largest departure. A straight
characteristic thus gets its extra levels into the widest intervals, a saturating one at its knee. Only the placement
of the FEMM points changes – every map point is solved exactly as on the even grid, and the map is interpolated over
its levels as before.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

PROBE_POINTS = 17  # probe solutions per characteristic (over the range, both ends included)
PROBE_GAMMAS = (0.0, 45.0)  # current angles of the stator-current probes [° el.]: q-axis and halfway to the d-axis
WIDTH_WEIGHT = 1.0  # weight of the (normalised) interval width² against the departure of the characteristics
MIN_GAP = 0.02  # no extra level closer than this (part of the range) to a level
FINE = 401  # points of the interpolated characteristics the extra levels are chosen from


def probe_fractions(lo: float, hi: float, n: int = PROBE_POINTS) -> np.ndarray:
    """Probe abscissae over lo … hi (0 included when inside)."""
    x = np.linspace(lo, hi, max(3, int(n)))
    if lo < 0 < hi:
        x = np.unique(np.append(x, 0.0))
    return x


def refine_levels(base, x, curves, extra: int, width_weight: float = WIDTH_WEIGHT) -> np.ndarray:
    """``base`` levels (sorted, the range ends among them) plus ``extra`` levels, one after the other into the interval
    with the largest error: the largest departure of the probed characteristics ``curves`` (values at the probe
    abscissae ``x``, interpolated shape-preserving; all scaled by one common scale, the largest range among them – a
    flux linkage that hardly changes adds little) from the chord between the interval's levels, plus ``width_weight``
    times its width² (x scaled to 0 … 1 over the range); the level goes to the point of largest departure, or to the
    middle where the width decides. No probe: the extra levels halve the widest intervals."""
    from scipy.interpolate import PchipInterpolator

    lv = np.unique(np.asarray(base, dtype=float))
    if extra <= 0 or len(lv) < 2:
        return lv
    lo, hi = float(lv[0]), float(lv[-1])
    span_x = hi - lo
    fine = np.unique(np.concatenate([np.linspace(lo, hi, FINE), lv]))
    ys = ([PchipInterpolator(np.asarray(x, dtype=float), np.asarray(c, dtype=float))(fine) for c in curves]
          if curves and x is not None else [])
    span = max((float(np.ptp(y)) for y in ys), default=0.0)
    ys = [y / span for y in ys] if span > 1e-15 else []
    for _ in range(int(extra)):
        best = None
        idx = np.searchsorted(fine, lv)
        for a, b in pairwise(idx):
            inner = np.arange(a + 1, b)
            inner = inner[(fine[inner] - fine[a] >= MIN_GAP * span_x) & (fine[b] - fine[inner] >= MIN_GAP * span_x)]
            if inner.size == 0:
                continue
            dev = np.zeros(inner.size)
            for y in ys:
                chord = y[a] + (y[b] - y[a]) * (fine[inner] - fine[a]) / (fine[b] - fine[a])
                dev = np.maximum(dev, np.abs(y[inner] - chord))
            w2 = width_weight * ((fine[b] - fine[a]) / span_x) ** 2
            err = float(dev.max()) + w2
            at = (fine[inner[int(dev.argmax())]] if dev.max() >= w2
                  else fine[inner[np.argmin(np.abs(fine[inner] - 0.5 * (fine[a] + fine[b])))]])
            if best is None or err > best[0]:
                best = (err, at)
        if best is None:
            break
        lv = np.unique(np.append(lv, best[1]))
    return lv


# ---------------------------------------------------------------------------------------------- the probes of a run
def _fmt(levels) -> str:
    return ", ".join(f"{v:.3g}" for v in levels)


def _field_probe(ad: dict) -> bool:
    return int(ad.get("add_f", 0)) > 0


def probe_count(plan: dict, part: str) -> int:
    """FEMM solutions of the probes of ``part`` ("effmap" or "fluxmap") when its levels are adaptive (0 otherwise):
    the stator current (two angles, or along the d- and the q-axis of a Cartesian map) and, with extra field levels,
    the field current (at no load and at half the current)."""
    ad = plan.get(f"{part}_adaptive")
    if not ad:
        return 0
    k = float(ad.get("k", 1.0))
    n = PROBE_POINTS
    stator = (len(probe_fractions(-k, k)) + n) if ad.get("grid") == "dq" else (n - 1) * len(PROBE_GAMMAS) + 1
    field = 2 * len(probe_fractions(ad["field_range"][0], 1.0)) if _field_probe(ad) else 0
    return stator + field


def resolve(study, plan: dict) -> dict:
    """``plan`` with the extra levels of the adaptive flux / loss maps placed along the probed characteristics (the
    probes solved now, in one batch); the plan itself if nothing is adaptive."""
    todo = [p for p in ("effmap", "fluxmap") if plan.get(p) and plan.get(f"{p}_adaptive")]
    if not todo:
        return plan
    field_on = bool(study.field_value)
    parts, keys = [], []
    for part in todo:
        ad = plan[f"{part}_adaptive"]
        k = float(ad.get("k", 1.0))
        with_field = field_on and _field_probe(ad)
        top = 1.0 if with_field else None  # the stator probes at the strongest excitation
        if ad.get("grid") == "dq":
            parts.append(study.flux_map_jobs(probe_fractions(-k, k), [0.0], field=top))
            parts.append(study.flux_map_jobs([0.0], probe_fractions(0.0, k), field=top))
            keys += [(part, "d"), (part, "q")]
        else:
            parts.append(study.flux_map_polar_jobs(probe_fractions(0.0, k), PROBE_GAMMAS, field=top))
            keys.append((part, "I"))
        if with_field:
            parts.append(study.flux_map_field_jobs(probe_fractions(ad["field_range"][0], 1.0), "polar", [0.0, 0.5],
                                                   [45.0]))
            keys.append((part, "f"))
    got = dict(zip(keys, study.execute(parts, "Adaptive grid: probing the characteristics"), strict=True))
    plan = dict(plan)
    for part in todo:
        ad = plan[f"{part}_adaptive"]
        add_i, add_f = int(ad.get("add_i", 0)), int(ad.get("add_f", 0))
        cur_key = "em_current_fractions" if part == "effmap" else "current_fractions"
        fld_key = "em_field_fractions" if part == "effmap" else "field_fractions"
        if (part, "f") in got and plan.get(fld_key) is not None:
            fm = got[(part, "f")]
            x = np.asarray(fm.i_f, dtype=float) / study.field_value
            curves = [[m.psi_d[0, 0] for m in fm.maps], [m.psi_d[-1, 0] for m in fm.maps],
                      [m.psi_q[-1, 0] for m in fm.maps]]
            plan[fld_key] = refine_levels(plan[fld_key], x, curves, add_f)
        if (part, "I") in got:
            pm = got[(part, "I")]
            x = np.asarray(pm.currents, dtype=float) / study.amplitude
            curves = [pm.psi_d[:, j] for j in range(pm.psi_d.shape[1])] + [pm.psi_q[:, j]
                                                                        for j in range(pm.psi_q.shape[1])]
            plan[cur_key] = refine_levels(plan[cur_key], x, curves, add_i)
        if (part, "d") in got:
            fd, fq = got[(part, "d")], got[(part, "q")]
            xd = np.asarray(fd.i_d, dtype=float) / study.amplitude
            xq = np.asarray(fq.i_q, dtype=float) / study.amplitude
            plan["id_fractions"] = refine_levels(plan["id_fractions"], xd, [fd.psi_d[:, 0], fd.psi_q[:, 0]], add_i)
            plan["iq_fractions"] = refine_levels(plan["iq_fractions"], xq, [fq.psi_q[0, :], fq.psi_d[0, :]], add_i)
        shown = (("id_fractions", "i_d/Î_max"), ("iq_fractions", "i_q/Î_max")) if ad.get("grid") == "dq" else (
            (cur_key, "Î/Î_max"),)
        if (part, "f") in got:
            shown += ((fld_key, "i_f/I_f,max"),)
        texts = [f"{what} = {_fmt(plan[key])}" for key, what in shown]
        plan[f"{part}_levels_text"] = "; ".join(texts)
        study.say(f"{'Efficiency map' if part == 'effmap' else 'Flux map'}: adaptive levels {'; '.join(texts)}")
    return plan
