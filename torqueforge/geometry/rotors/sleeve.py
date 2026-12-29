"""Rotor sleeve (retaining sleeve / bandage) of inner rotors: a ring on the rotor surface inside the air gap.

The sleeve lies on the rotor outer radius r_out and reaches r_out + t_sl; rotor radius and stator bore stay, so the
sleeve takes part of the air gap (magnetic gap R_in − r_out, mechanical gap R_in − r_out − t_sl). It is drawn as the
preview polygon ``"sleeve"`` of the rotor builders.
"""

from __future__ import annotations

import math
from collections.abc import Callable

SLEEVE_KEY, SLEEVE_T = "sleeve", "sleeve_thickness"
SLEEVE_KEYS = (SLEEVE_KEY, SLEEVE_T)
MIN_CLEARANCE = 0.1  # smallest mechanical air gap left by a sleeve [mm] (room for the air-gap element)


def sleeve_thickness(geom: dict) -> float:
    """Sleeve thickness [mm] of a parameter set (0 without sleeve)."""
    return float(geom.get(SLEEVE_T, 0.0) or 0.0) if geom.get(SLEEVE_KEY) else 0.0


def with_sleeve(build: Callable, outer_radius: Callable[[dict], float]) -> Callable:
    """A rotor builder that adds the sleeve ring (polygon ``"sleeve"``) when ``geom["sleeve"]`` is set."""
    from ..shapes import annular_sector, annulus

    def build_sleeved(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
        polys, para, valid = build(geom, num_poles, rotate_deg)
        t = sleeve_thickness(geom)
        if t > 0:
            r = outer_radius(geom)
            zp = int(geom.get("Zp", 1))
            if num_poles >= 2 * zp:
                polys["sleeve"] = annulus(r, r + t, 720)
            else:
                th0 = math.radians(rotate_deg)
                th1 = th0 + num_poles * math.pi / zp
                polys["sleeve"] = annular_sector(r, r + t, th0, th1, max(60, round(math.degrees(th1 - th0) * 4)))
            if "R_in" in geom and r + t > geom["R_in"] - MIN_CLEARANCE:
                valid = False
        return polys, para, valid

    build_sleeved.__wrapped__ = getattr(build, "__wrapped__", build)  # the plain builder (HESM, double rotors)
    return build_sleeved
