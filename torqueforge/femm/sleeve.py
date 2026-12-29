"""Rotor sleeve: materials and eddy-current losses (resistance limited, 2D + end correction).

**Materials.** Typical sleeve materials with the data the loss model (conductivity) and the mechanics (density,
Young's modulus, Poisson's ratio, strength) need. Composites are treated as isotropic with their hoop modulus.

**Losses.** The sleeve is one closed ring: its eddy currents flow along the stack and close over the ends, so the
whole ring carries no net current – one constraint for the full machine (not per pole):

    J = −σ·(∂A/∂t − C(t)),     C = mean of ∂A/∂t over the whole ring

In an antiperiodic sector the mean over the full ring is zero by symmetry (C = 0); in a periodic sector or the full
model it is the mean over the modelled ring. The 2D current of the ring is split into circumferential orders ν
(mechanical; the sector allows only some, e.g. ν = p·(2j+1) for antiperiodic sectors). In a sleeve of length l each
order closes its current over the ends and loses, relative to 2D,

    k_ν = 1 − (2r/π)·tanh(π/(2r)),     r = π·R/(ν·l)                   (:func:`magnet_losses.mode_factor`)

– long sleeves keep the 2D loss of short wavelengths, the fundamental (long wavelength) is reduced. The field reaction
of the eddy currents (shielding) is neglected: valid while μ₀·σ·ω·t/α ≪ 1 (t: thickness, α = ν/R) and t < δ –
otherwise the loss is overestimated (``SleeveLossResult.warnings``). P ∝ σ and ∝ f₁².
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .magnet_losses import mode_factor, rate_spectrum, rotor_period, rotor_periodic
from .model import MU0, SLEEVE_GROUP


@dataclass(frozen=True)
class SleeveMaterial:
    label: str
    conductivity_ms_m: float  # electrical conductivity along the stack [MS/m]
    density: float  # [kg/m³]
    E_gpa: float  # Young's modulus (hoop) [GPa]
    nu: float  # Poisson's ratio
    strength_mpa: float  # yield strength (metals) / hoop tensile strength (composites) [MPa]
    composite: bool = False  # strength check on the hoop stress (fibres) instead of von Mises


# Metals that are also slot-wedge materials (tools/matdb/wedges.py, torqueforge/materials/wedges/*.json) carry the
# same strength in both lists: the lower, guaranteed minimum –
#   Ti-6Al-4V: R_p0.2 ≥ 828 MPa (ASTM B348 grade 5, bars; 880 MPa is a typical, not a minimum value),
#   1.4301:    R_p0.2 ≥ 190 MPa (EN 10088-3, bars, solution annealed; 230 MPa is the minimum of cold-rolled strip,
#              EN 10088-2).
SLEEVE_MATERIALS: dict[str, SleeveMaterial] = {
    "cfrp": SleeveMaterial("CFRP – carbon fibre, hoop wound", 0.002, 1600.0, 140.0, 0.3, 1500.0, True),
    "gfrp": SleeveMaterial("GFRP – glass fibre, hoop wound", 0.0, 2000.0, 45.0, 0.3, 900.0, True),
    "titanium": SleeveMaterial("Titanium Ti-6Al-4V", 0.58, 4430.0, 114.0, 0.34, 828.0),
    "inconel": SleeveMaterial("Inconel 718", 0.80, 8190.0, 200.0, 0.29, 1030.0),
    "steel": SleeveMaterial("Stainless steel 1.4301 (non-magnetic)", 1.37, 7900.0, 200.0, 0.30, 190.0),
}
DEFAULT_SLEEVE = "cfrp"


def sleeve_material(values: dict) -> SleeveMaterial:
    """Material of the sleeve from the Materials values (preset or custom data)."""
    key = values.get("sleeve_material", DEFAULT_SLEEVE)
    if key in SLEEVE_MATERIALS:
        return SLEEVE_MATERIALS[key]
    return SleeveMaterial("Custom", float(values.get("sleeve_sigma", 0.5)), float(values.get("sleeve_rho", 4500.0)),
                          float(values.get("sleeve_E", 110.0)), float(values.get("sleeve_nu", 0.3)),
                          float(values.get("sleeve_strength", 800.0)), values.get("sleeve_kind") == "composite")


@dataclass(frozen=True)
class SleeveLossData:
    """Sleeve data of the loss model."""

    conductivity_ms_m: float = 0.0
    factor: float = 1.0  # calibration factor on the sleeve losses
    label: str = ""

    @property
    def sigma(self) -> float:
        return self.conductivity_ms_m * 1e6 * self.factor


N_ORDERS = 64  # circumferential orders with their own end correction (finer ones keep the 2D loss)


@dataclass
class SleeveLayout:
    elements: np.ndarray  # (M,) mesh indices of the sleeve elements
    theta: np.ndarray  # (M,) angle of the element centroids [rad]
    radius: float  # mean radius [m]
    thickness: float  # [m]
    orders: np.ndarray  # (K,) circumferential orders ν the section allows (mechanical)
    zero_mean: bool  # net current of the full ring zero by symmetry (antiperiodic sector)


def sleeve_layout(model, groups: np.ndarray, centroids: np.ndarray, areas_mm2: np.ndarray,
                  n_orders: int = N_ORDERS) -> SleeveLayout | None:
    idx = np.flatnonzero(groups == SLEEVE_GROUP)
    if not len(idx):
        return None
    c = centroids[idx].astype(float)
    r = np.hypot(c[:, 0], c[:, 1])
    a = areas_mm2[idx]
    r_mid = float((r * a).sum() / a.sum())
    sym = model.symmetry
    span = math.radians(sym.angle_deg)
    thickness = float(a.sum() / (r_mid * span))  # [mm]
    j = np.arange(n_orders, dtype=float)
    if sym.kind == "antiperiodic":
        orders = (2 * j + 1) * math.pi / span
    else:
        orders = (j + 1) * 2 * math.pi / span
    return SleeveLayout(elements=idx, theta=np.arctan2(c[:, 1], c[:, 0]), radius=r_mid * 1e-3,
                        thickness=thickness * 1e-3, orders=orders, zero_mean=sym.kind == "antiperiodic")


def _order_split(dev: np.ndarray, lay: SleeveLayout, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D loss ``Σ A_e·|dev|²`` per time harmonic (K_t,) and its part in every circumferential order (K_t, K_ν)."""
    tot = (np.abs(dev) ** 2 * area[None, :]).sum(axis=1)
    arg = np.outer(lay.theta, lay.orders)  # (M, K_ν)
    w = dev * area[None, :]
    pc, ps = np.abs(w @ np.cos(arg)) ** 2, np.abs(w @ np.sin(arg)) ** 2
    parts = 2.0 / area.sum() * (pc + ps)
    excess = parts.sum(axis=1) / np.where(tot > 0, tot, 1.0)
    return tot, parts / np.maximum(excess, 1.0)[:, None]


def _deviation(spec: np.ndarray, lay: SleeveLayout, area: np.ndarray) -> np.ndarray:
    if lay.zero_mean:
        return spec
    return spec - (spec @ area / area.sum())[:, None]


def order_factors(lay: SleeveLayout, length_m: float) -> np.ndarray:
    """End correction of every circumferential order for a sleeve of length ``length_m``."""
    alpha = lay.orders / lay.radius
    return mode_factor(math.pi / (alpha * length_m))


def sleeve_integral(a: np.ndarray, lay: SleeveLayout, area_m2: np.ndarray, model, periodic: bool = True) -> float:
    """Material-independent loss integral of the whole sleeve (whole machine, end correction included, 1 Hz
    fundamental, σ = 1 S/m): P = σ·f₁²·S [W]. ``a``: (N positions over one electrical period, M sleeve elements);
    ``periodic``: False if the rotor field does not repeat within the period (fractional Q/p)."""
    spec, wk = rate_spectrum(a, periodic)
    tot, parts = _order_split(_deviation(spec, lay, area_m2), lay, area_m2)
    depth = model.depth_mm * 1e-3
    k = order_factors(lay, depth)
    s3d = tot - ((1.0 - k)[None, :] * parts).sum(axis=1)
    return float(wk @ s3d * depth * model.symmetry.repeats)


@dataclass
class SleeveLossResult:
    speed_rpm: float
    frequency_hz: float
    total: float  # [W] whole machine
    total_2d: float  # [W] without the end correction
    harmonic_orders: np.ndarray  # time orders of f₁ (rotor frame)
    harmonic_losses: np.ndarray  # [W] per time order
    order_losses: np.ndarray  # [W] per circumferential order (2D, all time harmonics)
    orders: np.ndarray  # circumferential orders ν
    density: np.ndarray  # [W/m³] per mesh element (NaN outside the sleeve)
    volume_m3: float
    thickness_mm: float
    radius_mm: float
    data: SleeveLossData
    dominant_order: int = 0
    skin_depth_mm: float = math.nan
    shielding: float = math.nan  # μ₀·σ·ω·t/α of the dominant harmonic (≪ 1: field reaction negligible)
    warnings: list[str] = field(default_factory=list)
    # electrical periods after which the rotor-frame field repeats: > 1 (fractional Q/p) – the time orders are window
    # bins of one period (bin 0: the rate's mean), the dominant order the strongest bin
    rotor_period: int = 1

    @property
    def k_end(self) -> float:
        return self.total / self.total_2d if self.total_2d > 0 else 1.0


def sleeve_losses(sw, data: SleeveLossData) -> SleeveLossResult | None:
    """Eddy-current losses of the sleeve over a full-period rotation at its speed (None without sleeve)."""
    if sw.span_el < 359:
        raise ValueError("Sleeve losses need a rotation over a full electrical period.")
    m, base = sw.model, sw.base
    lay = sleeve_layout(m, base.element_groups, base.element_centroids, base.element_areas)
    if lay is None:
        return None
    if not sw.a_steps or any(a is None for a in sw.a_steps):
        raise ValueError("The vector potential A_z is missing in these results – run the rotation again.")
    a = np.stack([np.asarray(s)[lay.elements] for s in sw.a_steps]).astype(float)
    area = base.element_areas[lay.elements] * 1e-6
    f1 = sw.speed_rpm / 60.0 * m.pole_pairs
    spec, w_rate = rate_spectrum(a, rotor_periodic(m))
    dev = _deviation(spec, lay, area)
    tot, parts = _order_split(dev, lay, area)
    depth, reps = m.depth_mm * 1e-3, m.symmetry.repeats
    k = order_factors(lay, depth)
    tot3 = tot - ((1.0 - k)[None, :] * parts).sum(axis=1)
    ratio = np.divide(tot3, tot, out=np.ones_like(tot), where=tot > 0)
    wk = w_rate * f1**2 * data.sigma
    p_el = wk[:, None] * np.abs(dev) ** 2 * ratio[:, None]  # (K_t, M) [W/m³]
    density = np.full(len(base.element_groups), np.nan)
    density[lay.elements] = p_el.sum(axis=0)
    harm = (p_el * area[None, :]).sum(axis=1) * depth * reps
    res = SleeveLossResult(
        speed_rpm=sw.speed_rpm, frequency_hz=f1, total=float(harm.sum()),
        total_2d=float((wk * tot).sum() * depth * reps), harmonic_orders=np.arange(len(harm)), harmonic_losses=harm,
        order_losses=(wk[:, None] * parts).sum(axis=0) * depth * reps, orders=lay.orders, density=density,
        volume_m3=float(area.sum() * depth * reps), thickness_mm=lay.thickness * 1e3, radius_mm=lay.radius * 1e3,
        data=data, rotor_period=rotor_period(m))
    res.warnings = _warnings(res, lay, len(a), m)
    return res


def _warnings(res: SleeveLossResult, lay: SleeveLayout, positions: int, model) -> list[str]:
    out = []
    if res.total > 0:
        n = int(np.argmax(res.harmonic_losses))
        res.dominant_order = n
        f = n * res.frequency_hz
        res.skin_depth_mm = (1e3 * math.sqrt(1.0 / (math.pi * f * MU0 * res.data.conductivity_ms_m * 1e6))
                             if f > 0 and res.data.conductivity_ms_m > 0 else math.inf)
        nu = float(res.orders[int(np.argmax(res.order_losses))])
        res.shielding = MU0 * res.data.conductivity_ms_m * 1e6 * 2 * math.pi * f * lay.thickness / (nu / lay.radius)
        if res.shielding > 0.3 or res.thickness_mm > res.skin_depth_mm:
            out.append(f"Strong field reaction in the sleeve (μ₀σωt/α = {res.shielding:.2f}, thickness "
                       f"{res.thickness_mm:.2f} mm, skin depth {res.skin_depth_mm:.2f} mm at {f:.0f} Hz): the sleeve "
                       "shields the field, which this resistance-limited model neglects – the sleeve loss is "
                       "overestimated (and the magnet loss behind it too).")
    slots_per_pp = model.slots / max(model.pole_pairs, 1)
    if positions < 4 * slots_per_pp:
        out.append(f"{positions} positions per period resolve the slot harmonics only coarsely – the sleeve loss "
                   f"reacts strongly to them; ≥ {math.ceil(4 * slots_per_pp)} positions recommended.")
    return out
