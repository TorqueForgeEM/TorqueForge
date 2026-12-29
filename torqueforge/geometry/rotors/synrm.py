"""Synchronous reluctance rotor with fluid-shaped (Zhukovsky) flux barriers."""

from __future__ import annotations

import math

import numpy as np

from ..shapes import (
    has_overlap,
    interior_point,
    polygon,
    rotate,
    subtract,
    union,
)
from .common import rotor_core, shaft_shape
from .layers import split_layer


def fluid_constant(theta: float, d: float, Zp: int, r_out: float, r_shaft: float) -> float:
    """Constant C of the fluid flux-barrier line at distance ``d`` below the rotor surface.

    Eq. (1) in "Optimal Number of Rotor Parameters for the Automatic Design of Synchronous
    Reluctance Machines".
    """
    if r_shaft <= 0:
        raise ValueError("The fluid-shaped flux barriers follow the flux lines around the shaft: the shaft radius r_in "
                         "must be larger than 0.")
    q = (r_out - d) / r_shaft
    return math.sin(Zp * theta) * (q ** (2 * Zp) - 1) / q**Zp


def bridge_angle(C: float, d: float, Zp: int, r_out: float, r_shaft: float) -> float:
    """Polar angle where the fluid line C meets the circle ``r_out - d`` (within the first pole)."""
    q = (r_out - d) / r_shaft
    s = C * q**Zp / (q ** (2 * Zp) - 1)
    if abs(s) > 1:
        raise ValueError("Flux barrier does not reach the bridge circle – check distances/bridges.")
    return math.asin(s) / Zp


def _fluid_line(C: float, th: np.ndarray, Zp: int, r_shaft: float):
    sin_z = np.sin(Zp * th)
    r = r_shaft * ((C + np.sqrt(np.maximum(0.0, C**2 + 4 * sin_z**2))) / (2 * sin_z)) ** (1 / Zp)
    return r * np.cos(th), r * np.sin(th)


def layer_specs(geom: dict) -> list[tuple[float, float, float]]:
    """``(depth of the outer edge on the pole axis, thickness, bridge)`` of each barrier layer.
    ``Distance_i`` is measured from the rotor surface (layer 1) or the previous barrier."""
    out, depth = [], 0.0
    for i in range(1, geom.get("num_layers", 2) + 1):
        depth += geom.get(f"Distance_{i}", 8.0) + (geom.get(f"Dicke_{i - 1}", 5.0) if i > 1 else 0.0)
        out.append((depth, geom.get(f"Dicke_{i}", 5.0), geom.get(f"Bridge_{i}", geom.get("Bridge", 1.0))))
    return out


def fluid_barriers(geom: dict) -> tuple[list, list[dict], dict]:
    """Fluid-shaped barriers of the first pole (polar range [0, pole pitch]):
    ``(barrier polygons, layer frame for dimensioning, interior points)``."""
    Zp = geom.get("Zp", geom.get("z_p", 2))
    r_out, r_in = geom["r_out"], geom["r_in"]
    pitch = math.pi / Zp
    layers_1pole, layer_frame, layer_points = [], [], {}
    theta_mid = math.pi / (2 * Zp)  # d-axis of the first pole
    specs = layer_specs(geom)
    depth, thick, _ = specs[-1]
    if depth + thick >= r_out - r_in - 1.0:  # the fluid lines of deeper barriers run into the shaft (no solution)
        raise ValueError(f"The barrier layers ({depth + thick:.1f} mm deep) do not fit into the rotor "
                         f"({r_out - r_in:.1f} mm from surface to shaft) – fewer layers, smaller distances / "
                         "thicknesses or a smaller shaft.")
    for i, (distance, thick, bridge) in enumerate(specs, start=1):
        C1 = fluid_constant(theta_mid, distance, Zp, r_out, r_in)
        C3 = fluid_constant(theta_mid, distance + thick, Zp, r_out, r_in)
        th1 = bridge_angle(C1, bridge, Zp, r_out, r_in)
        th3 = bridge_angle(C3, bridge, Zp, r_out, r_in)

        x1, y1 = _fluid_line(C1, np.linspace(th1, pitch - th1, 50), Zp, r_in)  # outer edge
        x2, y2 = _fluid_line(C3, np.linspace(pitch - th3, th3, 50), Zp, r_in)  # inner edge, reversed
        r_b = r_out - bridge
        a_left = np.linspace(pitch - th1, pitch - th3, 15)[1:-1]
        a_right = np.linspace(th3, th1, 15)[1:-1]
        b = polygon(
            np.concatenate([x1, r_b * np.cos(a_left), x2, r_b * np.cos(a_right)]),
            np.concatenate([y1, r_b * np.sin(a_left), y2, r_b * np.sin(a_right)]),
        )
        layers_1pole.append(b)
        layer_points[f"barrier_layer_{i}"] = interior_point(b)
        layer_frame.append({"r_outer": r_out - distance, "r_inner": r_out - distance - thick,
                            "th_outer": th1, "th_inner": th3, "bridge": bridge})
    return layers_1pole, layer_frame, layer_points


def synrm_rotor(geom: dict, num_poles: int = 1, rotate_deg: float = 0.0):
    """``num_layers`` barriers per pole; layer i is set by ``Distance_i``, ``Dicke_i`` (thickness)
    and ``Bridge_i``. Distances are measured inward from the rotor surface / previous barrier."""
    Zp = geom.get("Zp", geom.get("z_p", 2))
    r_out, r_in = geom["r_out"], geom["r_in"]
    pitch = math.pi / Zp

    t_pole = np.linspace(0, pitch, 101)
    shaft_1pole = polygon(np.concatenate([[0.0], r_in * np.cos(t_pole)]), np.concatenate([[0.0], r_in * np.sin(t_pole)]))

    layers_1pole, layer_frame, layer_points = fluid_barriers(geom)
    # centre webs (rotors/layers.py): cut in the pole frame (pole axis at pitch/2)
    half = math.degrees(pitch / 2)
    layers_1pole = [rotate(split_layer(rotate(b, -half), i, geom, False, fr["r_outer"], r_out - fr["bridge"])[0], half)
                    for i, (b, fr) in enumerate(zip(layers_1pole, layer_frame, strict=True), start=1)]

    n_poles = min(2 * Zp, num_poles)
    is_full = n_poles == 2 * Zp
    rot = math.radians(rotate_deg)
    shaft = shaft_shape(r_in, n_poles, pitch, rot, is_full)

    shifts = [k * math.degrees(pitch) for k in range(n_poles)]
    replicate = lambda g: rotate(union(*(rotate(g, s) for s in shifts)), rotate_deg)
    # Core in one piece: a union of per-pole sectors leaves seams between the poles
    sector = rotor_core(r_in, r_out, n_poles, pitch, rot, is_full)
    layers = [replicate(b) for b in layers_1pole]
    barriers = union(*layers)

    polys = {"shaft": shaft, "iron": subtract(sector, barriers), "barriers": barriers}
    for i, b in enumerate(layers, start=1):
        polys[f"barrier_layer_{i}"] = b

    valid = not has_overlap([shaft_1pole, *layers_1pole])
    para = {
        "parameters": {**geom, "Zp": Zp},
        "barrier_points_1pole": layer_points,
        "frame": {"rot_deg": rotate_deg, "pitch": pitch, "layers": layer_frame},
        "region_points": {"shaft": interior_point(shaft), "iron": interior_point(polys["iron"]),
                          "barriers": interior_point(barriers)},
    }
    return polys, para, valid
