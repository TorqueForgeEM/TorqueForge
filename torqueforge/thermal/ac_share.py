"""The AC winding losses of the meshed conductors in the thermal cross-section.

The AC winding losses (``torqueforge_transient.ac_multistatic``) give the loss of every conductor of the stator
winding with its coil side and its radial position in the slot (rank: 0 next to the slot opening). The thermal
cross-section with meshed conductors (``section_fe``) knows the conductors of its reference slot with the same two
numbers. The AC excess P_AC − P_DC of every thermal conductor is the mean excess of the AC conductors at its radial
position in its coil side (all slots of the machine; interpolated linearly between the positions where the two
placements differ in the number of conductors per coil side). The DC part stays uniform over the copper.

The excess of a class of conductors beyond its copper share then moves from the uniform winding heat to that class
(exact redistribution patterns of the reduced FE, :func:`section_fe.reduce`). The shape of the excess distribution is
that of the AC result (Operating Point); its amount follows the copper losses of every load (p_cu_ac).
"""

from __future__ import annotations

import numpy as np


def excess_shares(patterns: dict, ac) -> np.ndarray | None:
    """Share of the AC excess of every conductor class (sums to 1) from an AC result (``AcOperatingPoint`` or
    ``AcResult``); None without a usable excess."""
    res = getattr(ac, "result", ac)
    if res is None or not patterns:
        return None
    p = np.asarray(getattr(res, "per_conductor", ()), float)
    side = np.asarray(getattr(res, "side", ()), int)
    rank = np.asarray(getattr(res, "rank", ()), int)
    if not p.size or len(side) != p.size or len(rank) != p.size:
        return None
    ex = p - float(res.p_dc_active) / p.size  # the excess of every conductor (equal copper areas: DC uniform)
    if not np.isfinite(ex).all() or ex.sum() <= 0:
        return None

    def curve(sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = rank[sel]
        ranks = np.unique(r)
        mean = np.array([ex[sel][r == k].mean() for k in ranks])
        z = ranks / max(int(ranks.max()), 1)
        return z, mean

    curves = {int(s): curve(side == s) for s in np.unique(side)}
    pooled = curve(np.ones(p.size, bool))
    c_side = np.asarray(patterns["cond_side"], int)
    c_pos = np.asarray(patterns["cond_pos"], float)
    ex_t = np.empty(len(c_side))
    for j, (s, z) in enumerate(zip(c_side, c_pos, strict=True)):
        zs, m = curves.get(int(s), pooled)
        ex_t[j] = np.interp(z, zs, m) if len(zs) > 1 else m[0]
    if ex_t.sum() <= 0:  # (single conductors may lose against DC – circulating currents –, the whole may not)
        return None
    n_c = len(patterns["area_share"])
    out = np.bincount(np.asarray(patterns["cond_class"], int), weights=ex_t, minlength=n_c)
    return out / out.sum()
