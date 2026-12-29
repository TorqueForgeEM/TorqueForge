"""Heat-transfer correlations of the thermal network (all of them empirical: an approximation, labelled as such).

Every function returns a heat-transfer coefficient h [W/(m²·K)] or an effective conductivity [W/(m·K)]. Sources:

* air gap: Becker & Kaye, *Measurements of diabatic flow in an annulus with an inner rotating cylinder*, J. Heat
  Transfer 84 (1962); the modified Taylor number with the geometry factor F_g as in Gazley (1958) and Howey,
  Childs, Holmes, *Air-gap convection in rotating electrical machines*, IEEE Trans. IE 59(3), 2012 (review).
* end space: Schubert (1968) as given by Staton & Cavagnino, *Convection heat transfer and flow calculations
  suitable for electric machines thermal models*, IEEE Trans. IE 55(10), 2008: h = k1·(1 + k2·v^k3).
* ducts: Gnielinski (VDI-Wärmeatlas G1, 2013) with the laminar / transition blending of Gnielinski (1995);
  rectangular laminar ducts: Shah & London (1978).
* free convection: Churchill & Chu (1975), horizontal cylinder and vertical plate.
* forced convection over the housing: flat plate, laminar / turbulent mixed (Incropera, eq. 7.38).
* rotating cylinder in still air: Becker (1963), Nu = 0.133·Re^(2/3)·Pr^(1/3).
* fins: straight rectangular fins with an adiabatic tip, η = tanh(mL)/(mL).
"""

from __future__ import annotations

import math

from .props import G_ACC, KELVIN, SIGMA_SB, FluidState, air


# ------------------------------------------------------------------------------------------------- air gap
def taylor_modified(omega: float, r_rotor: float, gap: float, nu: float) -> float:
    """Modified Taylor number Ta_m = Ta / F_g of a rotating inner cylinder (Becker & Kaye): Ta = Ω²·r_m·δ³/ν²
    with the mean radius r_m, and the geometry factor F_g (Gazley) – Ta_m = 1700 is the onset of Taylor vortices."""
    if gap <= 0 or omega <= 0:
        return 0.0
    r_m = r_rotor + gap / 2
    ta = omega ** 2 * r_m * gap ** 3 / nu ** 2
    x = gap / r_m
    p = 0.0571 * (1 - 0.652 * x / (1 - x)) + 0.00056 / (1 - 0.652 * x / (1 - x))
    fg = math.pi ** 4 / (1697 * p) * (2 * r_m - 2.304 * gap) / (2 * r_m - gap)
    return ta / fg


def airgap_nusselt(ta_m: float) -> float:
    """Nusselt number (based on 2δ) of the air gap: 2 (laminar, pure conduction) below Ta_m = 1700, then the
    Becker–Kaye fits for the vortex (1700–10⁴) and turbulent (10⁴–10⁷) regimes; above 10⁷ the last fit is extended."""
    if ta_m < 1700:
        return 2.0
    if ta_m < 1e4:
        return max(2.0, 0.128 * ta_m ** 0.367)
    return 0.409 * ta_m ** 0.241


def airgap_k_eff(omega: float, r_rotor: float, gap: float, t_c: float, factor: float = 1.0) -> tuple[float, dict]:
    """Effective conductivity of the air gap [W/(m·K)] (k_eff = Nu·k/2: conduction across the gap at the
    convective rate) and the details. ``factor``: correction for slotted / salient surfaces (input, default 1)."""
    a = air(t_c)
    ta = taylor_modified(abs(omega), r_rotor, gap, a.nu)
    nu_ = airgap_nusselt(ta)
    regime = "laminar (conduction)" if ta < 1700 else "Taylor vortices" if ta < 1e4 else "turbulent"
    return factor * nu_ * a.k / 2.0, {"Ta_m": ta, "Nu": nu_, "regime": regime, "k_air": a.k}


# ------------------------------------------------------------------------------------------------- end space
END_SPACE_MODELS = {  # name -> (label, k1, k2, k3): h = k1·(1 + k2·v^k3)
    "schubert": ("Schubert: 15 + 6.75·v^0.65", 15.0, 0.45, 0.65),
    "mellor": ("Mellor et al. 1991", 15.5, 0.29, 1.0),
    "boglietti": ("Boglietti (TEFC end caps)", 41.4, 0.15, 1.0),
}


def end_space_h(v: float, k1: float, k2: float, k3: float) -> float:
    """h = k1·(1 + k2·v^k3) [W/(m²·K)] with the air velocity v [m/s] in the end space."""
    return k1 * (1.0 + k2 * max(v, 0.0) ** k3)


# ------------------------------------------------------------------------------------------------- ducts
def rect_laminar_nu(aspect: float) -> float:
    """Fully developed laminar Nu of a rectangular duct at constant wall temperature (Shah & London): 7.54 for
    parallel plates, 2.98 for a square; ``aspect`` = short / long side (circle: use 3.66)."""
    a = min(max(aspect, 0.0), 1.0)
    return 7.541 * (1 - 2.610 * a + 4.970 * a ** 2 - 5.119 * a ** 3 + 2.702 * a ** 4 - 0.548 * a ** 5)


def duct_nusselt(re: float, pr: float, d_h: float, length: float, nu_fd: float = 3.66) -> float:
    """Nusselt number of a duct (Gnielinski, VDI G1): laminar with the developing-flow term
    Nu = (Nu_fd³ + 0.7³ + (1.615·(Re·Pr·d/L)^(1/3) − 0.7)³)^(1/3) up to Re = 2300, turbulent (Gnielinski with the
    entry factor 1 + (d/L)^(2/3)) from Re = 10⁴, linear blending in between."""
    length = max(length, d_h)

    def lam(r):
        gz = 1.615 * (r * pr * d_h / length) ** (1 / 3)
        return (nu_fd ** 3 + 0.7 ** 3 + max(gz - 0.7, 0.0) ** 3) ** (1 / 3)

    def turb(r):
        f = (0.79 * math.log(r) - 1.64) ** -2
        return (f / 8) * (r - 1000) * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr ** (2 / 3) - 1)) * (
            1 + (d_h / length) ** (2 / 3))

    if re <= 2300:
        return lam(max(re, 1e-9))
    if re >= 1e4:
        return turb(re)
    g = (re - 2300) / (1e4 - 2300)
    return (1 - g) * lam(2300) + g * turb(1e4)


def channel_h(flow_m3s: float, area_m2: float, d_h: float, length: float, fl: FluidState,
              nu_fd: float = 3.66) -> tuple[float, dict]:
    """h of a coolant channel [W/(m²·K)] with the volume flow ``flow_m3s`` through the cross-section ``area_m2``."""
    v = flow_m3s / max(area_m2, 1e-12)
    re = v * d_h / fl.nu
    nu_ = duct_nusselt(re, fl.pr, d_h, length, nu_fd)
    return nu_ * fl.k / d_h, {"v": v, "Re": re, "Nu": nu_, "Pr": fl.pr}


# ------------------------------------------------------------------------------------------------- outer surfaces
def natural_cylinder_h(d: float, t_s: float, t_inf: float) -> float:
    """Free convection of a horizontal cylinder (Churchill & Chu), film properties."""
    a = air((t_s + t_inf) / 2)
    dt = abs(t_s - t_inf)
    if dt < 1e-6:
        dt = 1e-6
    beta = 1 / ((t_s + t_inf) / 2 + KELVIN)
    ra = G_ACC * beta * dt * d ** 3 / (a.nu * a.alpha)
    nu_ = (0.6 + 0.387 * ra ** (1 / 6) / (1 + (0.559 / a.pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return nu_ * a.k / d


def natural_plate_h(height: float, t_s: float, t_inf: float) -> float:
    """Free convection of a vertical plate (Churchill & Chu), film properties."""
    a = air((t_s + t_inf) / 2)
    dt = max(abs(t_s - t_inf), 1e-6)
    beta = 1 / ((t_s + t_inf) / 2 + KELVIN)
    ra = G_ACC * beta * dt * height ** 3 / (a.nu * a.alpha)
    nu_ = (0.825 + 0.387 * ra ** (1 / 6) / (1 + (0.492 / a.pr) ** (9 / 16)) ** (8 / 27)) ** 2
    return nu_ * a.k / height


def forced_plate_h(velocity: float, length: float, t_film: float) -> float:
    """Forced convection along a surface of length ``length`` (flat plate, mixed laminar / turbulent, Re_c = 5·10⁵)."""
    a = air(t_film)
    re = max(velocity, 1e-9) * length / a.nu
    if re < 5e5:
        nu_ = 0.664 * re ** 0.5 * a.pr ** (1 / 3)
    else:
        nu_ = (0.037 * re ** 0.8 - 871) * a.pr ** (1 / 3)
    return nu_ * a.k / length


def rotating_cylinder_h(omega: float, d: float, t_film: float) -> float:
    """A cylinder rotating in still air (Becker 1963): Nu_D = 0.133·Re^(2/3)·Pr^(1/3), Re = Ω·D²/ν; at least the
    free-convection value of a horizontal cylinder with 30 K (the fit holds for Re > 8000)."""
    a = air(t_film)
    re = abs(omega) * d ** 2 / a.nu
    return max(0.133 * re ** (2 / 3) * a.pr ** (1 / 3) * a.k / d, natural_cylinder_h(d, t_film + 15, t_film - 15))


def radiation_h(emissivity: float, t_s: float, t_inf: float) -> float:
    """Linearised radiation coefficient εσ(T_s² + T∞²)(T_s + T∞) [W/(m²·K)]."""
    ts, ti = t_s + KELVIN, t_inf + KELVIN
    return emissivity * SIGMA_SB * (ts ** 2 + ti ** 2) * (ts + ti)


def fin_efficiency(h: float, k: float, thickness: float, height: float) -> float:
    """Straight rectangular fin with an adiabatic tip: η = tanh(mL)/(mL), m = √(2h/(k·t))."""
    if height <= 0 or thickness <= 0:
        return 1.0
    m = math.sqrt(2 * h / (k * thickness))
    ml = m * height
    return math.tanh(ml) / ml if ml > 1e-9 else 1.0
