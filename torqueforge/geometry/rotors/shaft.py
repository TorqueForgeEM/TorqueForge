"""Hollow shaft of inner rotors: a central bore of air in the shaft.

The shaft fills r_bore … r_in (the inner radius of the lamination); the bore 0 … r_bore is air in every model – the
cross-section, the FEMM model (an "Air" region of its own), the mechanics (the shaft is a ring with a free inner
surface) and the 3D model. r_bore = 0 (the default) is a solid shaft. Outer rotors
have no shaft (the stator is inside); a double-rotor machine has the bore in its inner rotor.

The rotor builders draw the solid shaft (polygon ``"shaft"``); :func:`with_shaft_bore` cuts the bore out of it and
adds it as the air polygon ``"bore"``.
"""

from __future__ import annotations

from collections.abc import Callable

SHAFT_BORE_KEY = "r_bore"
SHAFT_MIN_WALL = 1.0  # [mm] smallest wall r_in − r_bore of a hollow shaft
BORE_KEY = "bore"  # rotor polygon of the bore (air)
_BORE_POINTS = 1440  # vertices of the bore circle (sag 0.02 % of the radius; FEMM and DXF draw it as exact arcs)


def shaft_bore_radius(geom: dict) -> float:
    """Bore radius r_bore [mm] of the shaft (0: solid shaft)."""
    return float(geom.get(SHAFT_BORE_KEY, 0.0) or 0.0)


def check_shaft_bore(geom: dict) -> None:
    """ValueError naming the inputs unless 0 ≤ r_bore ≤ r_in − SHAFT_MIN_WALL (or r_bore = 0)."""
    r_b = shaft_bore_radius(geom)
    if r_b == 0.0:
        return
    r_in = float(geom.get("r_in", 0.0) or 0.0)
    if r_b < 0.0:
        raise ValueError(f"Shaft bore radius r_bore = {r_b:g} mm must not be negative (0 = solid shaft).")
    if r_b > r_in - SHAFT_MIN_WALL + 1e-9:
        raise ValueError(f"Shaft bore radius r_bore = {r_b:g} mm is too large: at most the shaft radius r_in = "
                         f"{r_in:g} mm minus the minimum wall of {SHAFT_MIN_WALL:g} mm ({r_in - SHAFT_MIN_WALL:g} mm); "
                         f"0 = solid shaft.")


def with_shaft_bore(build: Callable) -> Callable:
    """A rotor builder whose shaft has the bore r_bore (``geom["r_bore"]``): the bore is cut out of the polygon
    ``"shaft"`` and added as the air polygon ``"bore"``. No change for r_bore = 0 or a rotor without a shaft."""
    from ..shapes import disk, interior_point, intersect, subtract

    def build_hollow(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
        polys, para, valid = build(geom, num_poles, rotate_deg)
        r_b = shaft_bore_radius(geom)
        shaft = polys.get("shaft")
        if r_b <= 0.0 or shaft is None or shaft.is_empty or polys.get(BORE_KEY) is not None:
            return polys, para, valid
        hole = disk(r_b, _BORE_POINTS)
        polys = dict(polys)
        polys[BORE_KEY] = intersect(shaft, hole)
        polys["shaft"] = subtract(shaft, hole)
        pts = para.get("region_points") if isinstance(para, dict) else None
        if isinstance(pts, dict) and not polys["shaft"].is_empty:
            para = dict(para)
            para["region_points"] = dict(pts) | {"shaft": interior_point(polys["shaft"]),
                                                 BORE_KEY: interior_point(polys[BORE_KEY])}
        return polys, para, valid

    build_hollow.__wrapped__ = getattr(build, "__wrapped__", build)  # the plain builder (HESM, double rotors)
    return build_hollow
