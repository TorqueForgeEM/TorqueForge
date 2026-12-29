"""Thermal properties of the solids and fluids of the thermal model.

All values are literature values at about 20–100 °C; every one a user can change is also an input of the Cooling tab
(:mod:`.params`), these are only its defaults. Sources:

* solids: VDI-Wärmeatlas (11th ed., Dd/Dea), Incropera et al., *Fundamentals of Heat and Mass Transfer* (7th ed.,
  tables A.1–A.3); laminations: typical values of non-oriented electrical steel
  (25–30 W/(m·K) in the sheet plane); magnets: typical values (NdFeB 7–9, SmCo 10–12, ferrite 3–5).
* insulation: aramid paper (0.10–0.17), epoxy / polyester varnishes 0.15–0.25, thermally conductive
  (filled) resins 0.6–1.2 W/(m·K); Staton, Boglietti, Cavagnino, *Solving the more difficult aspects of electric
  motor thermal analysis in small and medium size industrial induction motors*, IEEE Trans. EC 20(3), 2005.
* fluids: air from Sutherland's law and the ideal gas; water and 50 % ethylene glycol – water from the ASHRAE
  Handbook – Fundamentals (2017, ch. 31) tables; a typical automatic-transmission fluid (ATF) from data sheets.

Temperatures in °C unless the name says K.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIGMA_SB = 5.670374419e-8  # Stefan–Boltzmann constant [W/(m²·K⁴)]
G_ACC = 9.81  # [m/s²]
KELVIN = 273.15


@dataclass(frozen=True)
class Solid:
    k: float  # thermal conductivity [W/(m·K)]
    rho: float  # density [kg/m³]
    cp: float  # specific heat capacity [J/(kg·K)]

    @property
    def rho_cp(self) -> float:
        return self.rho * self.cp


# solids (defaults; the Cooling tab overrides k of the laminations, the housing, the impregnation and the liner)
COPPER = Solid(398.0, 8933.0, 385.0)
ALUMINIUM_CONDUCTOR = Solid(237.0, 2700.0, 897.0)
CONDUCTORS = {"copper": COPPER, "aluminium": ALUMINIUM_CONDUCTOR}
LAMINATION = Solid(28.0, 7650.0, 460.0)  # non-oriented Si steel, in the sheet plane
COBALT_IRON = Solid(30.0, 8120.0, 420.0)
SHAFT_STEEL = Solid(45.0, 7850.0, 470.0)  # C45 / 42CrMo4
STAINLESS = Solid(16.0, 7900.0, 500.0)
HOUSINGS = {"aluminium": Solid(150.0, 2700.0, 900.0),  # cast AlSi (A356 / AlSi10Mg); wrought alloys up to 200
            "cast_iron": Solid(50.0, 7200.0, 500.0), "steel": Solid(45.0, 7850.0, 470.0)}
HOUSING_LABELS = (("aluminium", "Aluminium (cast)"), ("cast_iron", "Cast iron"), ("steel", "Steel"))
MAGNETS = {"ndfeb": Solid(7.6, 7500.0, 440.0), "smco": Solid(11.0, 8400.0, 370.0),
           "ferrite": Solid(4.0, 4900.0, 800.0), "bonded": Solid(1.5, 6000.0, 500.0)}
RESIN = Solid(0.22, 1300.0, 1500.0)  # impregnation varnish / epoxy
LINER = Solid(0.15, 1100.0, 1200.0)  # aramid / polyester slot liner
WEDGE_GFK = Solid(0.3, 1900.0, 1000.0)  # glass-fibre wedge / separator
CARBON_SLEEVE = Solid(0.7, 1600.0, 900.0)  # CFRP, across the fibres
GLASS_SLEEVE = Solid(0.4, 2000.0, 900.0)
TITANIUM = Solid(7.0, 4430.0, 530.0)
INCONEL = Solid(11.0, 8190.0, 435.0)

# impregnation: (label, conductivity [W/(m·K)], goodness – share of the space between the wires the resin fills)
IMPREGNATIONS = {
    "dip": ("Dip varnish", 0.20, 0.6),
    "vpi": ("VPI (vacuum pressure impregnation)", 0.22, 0.85),
    "trickle": ("Trickle impregnation", 0.22, 0.8),
    "potting": ("Thermally conductive potting", 0.8, 0.95),
}


def lamination_axial_k(k_plane: float, stacking: float, k_interlam: float = 0.07) -> float:
    """Conductivity through the stack [W/(m·K)]: steel and the interlaminar layer (coating and air) in series –
    exact for parallel layers: 1/k = k_s/k_plane + (1 − k_s)/k_interlam. With k_interlam ≈ 0.07 W/(m·K) and
    k_s = 0.97 this gives about 2.2 W/(m·K), within the 1–5 W/(m·K) measured for stacks (Staton et al. 2005)."""
    ks = min(max(float(stacking), 0.5), 1.0)
    return 1.0 / (ks / k_plane + (1.0 - ks) / max(k_interlam, 1e-6)) if ks < 1.0 else k_plane


# ------------------------------------------------------------------------------------------------- fluids
@dataclass(frozen=True)
class FluidState:
    rho: float  # [kg/m³]
    cp: float  # [J/(kg·K)]
    k: float  # [W/(m·K)]
    mu: float  # dynamic viscosity [Pa·s]

    @property
    def nu(self) -> float:
        return self.mu / self.rho

    @property
    def pr(self) -> float:
        return self.mu * self.cp / self.k

    @property
    def alpha(self) -> float:
        return self.k / (self.rho * self.cp)


def air(t_c: float, p_pa: float = 101325.0) -> FluidState:
    """Dry air: Sutherland's law for μ, the ideal gas for ρ, k from k ∝ T^0.81 fitted to the VDI table
    (0.0244 W/(m·K) at 0 °C, 0.0314 at 100 °C, within 1 % from −20 to 200 °C)."""
    t = max(float(t_c), -100.0) + KELVIN
    mu = 1.716e-5 * (t / 273.15) ** 1.5 * (273.15 + 110.4) / (t + 110.4)
    k = 0.02436 * (t / 273.15) ** 0.81
    cp = 1006.0 + 0.0 * t
    return FluidState(p_pa / (287.05 * t), cp, k, mu)


# tables: T [°C] -> (ρ, c_p [J/(kg·K)], k, μ [Pa·s])
_T = np.array([0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0])
_TABLES = {
    "water": np.array([[999.8, 4217, 0.561, 1.792e-3], [998.2, 4182, 0.598, 1.002e-3], [992.2, 4179, 0.631, 0.653e-3],
                       [983.2, 4185, 0.654, 0.467e-3], [971.8, 4197, 0.670, 0.355e-3], [958.4, 4216, 0.679, 0.282e-3],
                       [943.1, 4245, 0.683, 0.232e-3]]),
    # 50 % (volume) ethylene glycol – water
    "wg50": np.array([[1082.0, 3260, 0.373, 7.5e-3], [1071.0, 3340, 0.388, 3.8e-3], [1060.0, 3420, 0.400, 2.3e-3],
                      [1048.0, 3500, 0.410, 1.5e-3], [1035.0, 3580, 0.418, 1.05e-3], [1021.0, 3660, 0.424, 0.80e-3],
                      [1007.0, 3740, 0.428, 0.63e-3]]),
    # automatic-transmission fluid (ν40 ≈ 30 mm²/s, ν100 ≈ 7 mm²/s)
    "oil": np.array([[872.0, 1810, 0.140, 0.180], [860.0, 1880, 0.138, 0.062], [847.0, 1960, 0.136, 0.0254],
                     [834.0, 2030, 0.134, 0.0128], [821.0, 2100, 0.132, 0.0078], [808.0, 2170, 0.130, 0.0055],
                     [795.0, 2240, 0.128, 0.0041]]),
}
FLUID_LABELS = (("wg50", "Water–glycol 50/50"), ("water", "Water"), ("oil", "Oil (ATF)"))


def liquid(name: str, t_c: float) -> FluidState:
    """A coolant at ``t_c`` (linear interpolation of the table, μ logarithmically)."""
    tab = _TABLES[name]
    t = float(np.clip(t_c, _T[0], _T[-1]))
    rho, cp, k = (float(np.interp(t, _T, tab[:, j])) for j in range(3))
    mu = float(np.exp(np.interp(t, _T, np.log(tab[:, 3]))))
    return FluidState(rho, cp, k, mu)


def fluid(name: str, t_c: float) -> FluidState:
    return air(t_c) if name == "air" else liquid(name, t_c)
