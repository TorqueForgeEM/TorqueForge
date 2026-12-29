"""Mechanical losses: bearing friction and windage, a loss curve P(n) over the speed.

They depend on the speed only (not on the current), so they never change the operating point a strategy chooses;
they are added to the total losses of the single operating point and of every efficiency-map cell, like the iron
losses (P_in = T·Ω + P_loss).

Models (``FRICTION_METHODS``):

* ``off`` (default) – no mechanical losses.
* ``estimate`` – an estimate from the geometry:

  - Bearings (Palmgren, load-independent part): M_0 = 10⁻⁷·f_0·(ν·n)^(2/3)·d_m³ [N·mm] for ν·n ≥ 2000
    (below: 160·10⁻⁷·f_0·d_m³), per bearing, P = M_0·Ω. ν: kinematic viscosity of the lubricant at operating
    temperature [mm²/s], n [rpm], d_m = (d + D)/2 [mm]. The bore d is taken from the shaft (its diameter at the
    lamination, stepped down to 80 % and to a multiple of 5 mm, the bearing seat) unless set; the outer diameter of a
    deep-groove ball bearing of the 62 series is D ≈ 1.6·d + 15 mm, so d_m ≈ 1.3·d + 7.5 mm. The load term
    M_1 = f_1·P_1·d_m (the rotor weight: a few percent) is left out.
  - Air gap (Taylor–Couette flow, Bilgen & Boulos 1973): P = ½·k_r·C_d·π·ρ·Ω³·r⁴·L with the torque coefficient
    C_d of the Couette Reynolds number Re = ρ·Ω·r·δ/μ (r: rotor radius at the gap, δ: gap, L: stack length):
    10·(δ/r)^0.3/Re (Re < 64), 2·(δ/r)^0.3/Re^0.6 (< 500), 1.03·(δ/r)^0.3/Re^0.5 (< 10⁴), else
    0.065·(δ/r)^0.3/Re^0.2.
  - Rotor end faces (rotating disc, Saari / Pyrhönen): P = ½·k_r·C_M·ρ·Ω³·(r_o⁵ − r_i⁵) per face, two faces,
    C_M = max(3.87/Re_r^0.5, 0.146/Re_r^0.2) with Re_r = ρ·Ω·r_o²/μ (laminar or turbulent, the larger: continuous,
    turbulent above Re_r ≈ 5.5·10⁴).

  Air at about 60 °C (ρ = 1.06 kg/m³, μ = 2.0·10⁻⁵ Pa·s); k_r: roughness factor (1: smooth, salient or slotted
  rotors about 1.5 … 2.5; 0: no windage).
* ``table`` – a measured or given curve (speed [rpm], loss [W]), interpolated linearly; P(0) = 0 unless given;
  above the last point extrapolated as a power law through the last two points (exponent 1 … 3).

Seals, fans and oil drag are not in the estimate: give them as a table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FRICTION_METHODS = (("off", "Off (no mechanical losses)"), ("estimate", "Estimate (bearings + windage)"),
                    ("table", "Loss curve (table)"))
AIR_RHO = 1.06  # [kg/m³] air at about 60 °C
AIR_MU = 2.0e-5  # [Pa·s]
DEFAULT_F0 = 1.0  # Palmgren factor of grease-lubricated deep-groove ball bearings (about 0.7 … 2)
DEFAULT_NU = 20.0  # [mm²/s] base-oil viscosity of the grease at operating temperature


def bearing_bore(shaft_diameter_mm: float) -> float:
    """Bore of the bearing [mm] for a shaft of ``shaft_diameter_mm`` at the lamination: 80 % (the stepped bearing
    seat), down to a multiple of 5 mm, at least 10 mm."""
    return max(10.0, 5.0 * math.floor(0.8 * shaft_diameter_mm / 5.0 + 1e-9))


def bearing_mean_diameter(d_mm: float) -> float:
    """Mean diameter d_m = (d + D)/2 [mm] of a deep-groove ball bearing of the 62 series (D ≈ 1.6·d + 15 mm)."""
    return 1.3 * d_mm + 7.5


@dataclass(frozen=True)
class FrictionGeometry:
    """What the estimate takes from the machine: [mm]."""
    shaft_diameter: float  # at the bearings' side of the lamination (outer runners: the stationary axle)
    gaps: tuple[tuple[float, float], ...]  # (rotor radius at the gap, gap length) of every air gap
    end_faces: tuple[float, float]  # (inner, outer) radius of the rotating end faces
    length: float  # stack length


@dataclass(frozen=True)
class FrictionModel:
    method: str = "off"
    geometry: FrictionGeometry | None = None
    n_bearings: int = 2
    bore: float = 0.0  # bearing bore d [mm]; 0: from the shaft
    f0: float = DEFAULT_F0
    nu: float = DEFAULT_NU  # [mm²/s]
    k_windage: float = 1.0
    table: tuple[tuple[float, float], ...] = field(default=())

    def __post_init__(self):
        if self.method not in dict(FRICTION_METHODS):
            raise ValueError(f"Unknown friction model {self.method!r}: one of {', '.join(dict(FRICTION_METHODS))}.")

    @property
    def active(self) -> bool:
        if self.method == "estimate":
            return self.geometry is not None
        return self.method == "table" and len(self.table) > 0

    @property
    def bearing_d(self) -> float:
        """Bore d of the bearings [mm] (set, or from the shaft)."""
        if self.bore > 0:
            return float(self.bore)
        return bearing_bore(self.geometry.shaft_diameter) if self.geometry is not None else 0.0

    @property
    def bearing_dm(self) -> float:
        return bearing_mean_diameter(self.bearing_d)

    # ------------------------------------------------------------------------------------------------ the parts
    def bearings(self, n_rpm) -> np.ndarray:
        """Friction of all bearings [W] (Palmgren, load-independent part)."""
        n = np.abs(np.asarray(n_rpm, dtype=float))
        vn = self.nu * n
        m0 = np.where(vn >= 2000.0, 1e-7 * self.f0 * np.maximum(vn, 2000.0) ** (2 / 3), 160e-7 * self.f0)
        m0 = m0 * self.bearing_dm ** 3 * 1e-3  # [N·m]
        return self.n_bearings * m0 * n * (2 * math.pi / 60.0)

    def gap_windage(self, n_rpm) -> np.ndarray:
        """Windage of the rotor surfaces at the air gaps [W] (Bilgen & Boulos)."""
        w = np.abs(np.asarray(n_rpm, dtype=float)) * (2 * math.pi / 60.0)
        out = np.zeros_like(w)
        if self.geometry is None or self.k_windage <= 0:
            return out
        L = self.geometry.length * 1e-3
        for r_mm, d_mm in self.geometry.gaps:
            r, d = r_mm * 1e-3, max(d_mm, 1e-3) * 1e-3
            re = np.maximum(AIR_RHO * w * r * d / AIR_MU, 1e-12)
            g = (d / r) ** 0.3
            cd = np.select([re < 64, re < 500, re < 1e4], [10 * g / re, 2 * g / re ** 0.6, 1.03 * g / re ** 0.5],
                           0.065 * g / re ** 0.2)
            out += 0.5 * self.k_windage * cd * math.pi * AIR_RHO * w ** 3 * r ** 4 * L
        return out

    def end_windage(self, n_rpm) -> np.ndarray:
        """Windage of the two rotor end faces [W] (rotating disc)."""
        w = np.abs(np.asarray(n_rpm, dtype=float)) * (2 * math.pi / 60.0)
        if self.geometry is None or self.k_windage <= 0:
            return np.zeros_like(w)
        r_i, r_o = (x * 1e-3 for x in self.geometry.end_faces)
        re = np.maximum(AIR_RHO * w * r_o ** 2 / AIR_MU, 1e-12)
        cm = np.maximum(3.87 / re ** 0.5, 0.146 / re ** 0.2)  # laminar or turbulent: the larger (continuous)
        return 2 * 0.5 * self.k_windage * cm * AIR_RHO * w ** 3 * (r_o ** 5 - r_i ** 5)

    def table_power(self, n_rpm) -> np.ndarray:
        n = np.abs(np.asarray(n_rpm, dtype=float))
        pts = sorted((float(a), float(b)) for a, b in self.table if float(a) >= 0)
        if not pts:
            return np.zeros_like(n)
        if pts[0][0] > 0:
            pts.insert(0, (0.0, 0.0))
        x, y = np.array(pts).T
        out = np.interp(n, x, y)
        if len(x) >= 2 and x[-1] > x[-2] > 0 and y[-1] > 0 and y[-2] > 0:
            k = float(np.clip(math.log(y[-1] / y[-2]) / math.log(x[-1] / x[-2]), 1.0, 3.0))
        else:
            k = 1.0
        above = n > x[-1]
        if above.any() and x[-1] > 0:
            out = np.where(above, y[-1] * (np.maximum(n, 1e-12) / x[-1]) ** k, out)
        return np.maximum(out, 0.0)

    def parts(self, n_rpm) -> dict[str, np.ndarray]:
        """The mechanical losses by source [W]: ``Bearings``, ``Windage (air gap)``, ``Windage (end faces)`` for the
        estimate, ``Friction and windage`` for a table; empty while off."""
        if not self.active:
            return {}
        if self.method == "table":
            return {"Friction and windage": self.table_power(n_rpm)}
        return {"Bearings": self.bearings(n_rpm), "Windage (air gap)": self.gap_windage(n_rpm),
                "Windage (end faces)": self.end_windage(n_rpm)}

    def power(self, n_rpm) -> np.ndarray:
        """All mechanical losses [W] at ``n_rpm`` (array or scalar); 0 while off."""
        parts = self.parts(n_rpm)
        if not parts:
            return np.zeros(np.shape(n_rpm))
        return sum(parts.values())

    def curve(self, n_max: float, points: int = 5) -> list[list[float]]:
        """``points`` rows (speed [rpm], loss [W]) from 0 to ``n_max`` – the start of a loss table."""
        n = np.linspace(0.0, float(n_max), points)
        return [[round(float(a), 1), round(float(b), 2)] for a, b in zip(n, self.power(n), strict=True)]

    def describe(self) -> str:
        if self.method == "off":
            return "off"
        if self.method == "table":
            return f"loss curve ({len(self.table)} points)"
        txt = (f"estimate: {self.n_bearings} bearings d = {self.bearing_d:g} mm (d_m = {self.bearing_dm:g} mm, "
               f"f_0 = {self.f0:g}, ν = {self.nu:g} mm²/s)")
        return txt + (f", windage k_r = {self.k_windage:g}" if self.k_windage > 0 else ", no windage")

    def note(self) -> str:
        """The note of the efficiency map ("" while off)."""
        if not self.active:
            return ""
        if self.method == "table":
            return ("Mechanical losses from the loss curve of the Loss Models tab (linear between its points, a power "
                    "law above the last); added to the total losses.")
        return ("Mechanical losses estimated (" + self.describe().removeprefix("estimate: ") + "): bearings after "
                "Palmgren (load-independent part), windage of the air gap (Bilgen & Boulos) and of the rotor end faces; "
                "seals, fans and oil drag not included. An estimate – a measured curve can be given as a table.")


def friction_model(values: dict, geometry: FrictionGeometry | None = None) -> FrictionModel:
    """The mechanical-loss model of the Loss Models tab (``values``: its inputs, ``geometry`` of the machine)."""
    table = tuple((float(r[0]), float(r[1])) for r in (values.get("fw_table") or ()) if len(r) >= 2)
    return FrictionModel(method=values.get("fw_model", "off"), geometry=geometry,
                         n_bearings=int(values.get("fw_bearings", 2)), bore=float(values.get("fw_bearing_d", 0.0)),
                         f0=float(values.get("fw_f0", DEFAULT_F0)), nu=float(values.get("fw_nu", DEFAULT_NU)),
                         k_windage=float(values.get("fw_windage_k", 1.0)), table=table)
