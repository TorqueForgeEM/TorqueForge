"""The default parameters of version 0.1.2 (48 slots / 8 poles; SynRM 36 / 4), frozen in ``data/defaults_48_8.json``.

Tests whose expected values (reference geometry, FEMM torques, counts of slots and poles) were derived from those
templates use them, so the templates themselves can change without touching the references."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path


@cache
def _all() -> dict:
    return json.loads((Path(__file__).parent / "data" / "defaults_48_8.json").read_text(encoding="utf-8"))


def legacy_params(type_id: str) -> dict:
    """A copy of the 0.1.2 default parameters of ``type_id`` (types added later: their current defaults)."""
    if type_id not in _all():
        from torqueforge.geometry import default_params

        return default_params(type_id)
    p = dict(_all()[type_id])
    if "hps_c" in p and not type_id.startswith("outer_"):
        # 0.1.2 measured the eccentric shoe's tip drop from the pole apex; it is now measured from the rotor circle
        # (the same shoe)
        th_half = p["alpha_pu"] * math.pi / (2 * p["Zp"])
        p["hps_c"] = p["hps_c"] - p["r_out"] * (1.0 - math.cos(th_half))
    return p
