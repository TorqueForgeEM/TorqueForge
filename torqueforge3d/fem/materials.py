"""Materials of the 2D FEMM model for the 3D solver: one :class:`Material3D` per region (domain).

Taken over exactly as the 2D model sends them to FEMM (``FemmModel.materials``):

* database materials (``{"curve": name}``, TorqueForge material database): their typical B–H curve;
* library materials (``{"library": name}``): B–H curve (nonlinear) or μ_r / H_c from FEMM's matlib.dat;
  ``h_scale`` (B–H calibration, H × k_H) and ``lam_fill`` (stacking factor) as FEMM applies them;
* other materials (``{"mu", "Hc", "J"}``): linear μ_r, coercivity H_c [A/m] along ``magdir``, source current
  density J [MA/m² in FEMM] along +z;
* stacking factor k < 1 (lamination in the x-y plane, FEMM lamination type 0): in the plane
  B_eff(H) = k·B_Fe(H) + (1 − k)·μ0·H; along z (``anisotropic``) the sheets and the insulation are in series,
  ν_z = k·ν_Fe + (1 − k)·ν0 (with the initial ν_Fe).
* Regions outside the axial length of their part (end space, overhang) are air; coil sides and field coils continue
  there as air conductors with their current density (no end windings: the currents close at the end planes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from torqueforge.femm.materials import library
from torqueforge3d.layout import is_conductor

MU0 = 4e-7 * math.pi
NU0 = 1 / MU0


@dataclass
class Material3D:
    name: str  # FEMM material name
    nu: float  # linear reluctivity [m/A·T⁻¹ = A/(T·m)] (initial value for a B–H material)
    hc: float = 0.0  # coercivity [A/m], direction magdir
    magdir: float | str = 0.0  # degrees or FEMM formula in theta (degrees), x, y
    j: float = 0.0  # source current density along +z [A/m²]
    b: np.ndarray | None = None  # B–H curve of the homogenised material (B [T], H [A/m]), None: linear
    h: np.ndarray | None = None
    lam_fill: float = 1.0

    @property
    def nonlinear(self) -> bool:
        return self.b is not None

    @property
    def nu_z(self) -> float:
        """Reluctivity along the stack (sheets and insulation in series)."""
        return self.lam_fill * self.nu + (1.0 - self.lam_fill) * NU0


AIR = Material3D("Air", NU0)


def homogenised_bh(b: np.ndarray, h: np.ndarray, fill: float) -> tuple[np.ndarray, np.ndarray]:
    """B–H curve of a laminated stack in the plane of the sheets: B = k·B_Fe(H) + (1 − k)·μ0·H."""
    b, h = np.asarray(b, float), np.asarray(h, float)
    if b[0] > 0 or h[0] > 0:
        b, h = np.r_[0.0, b], np.r_[0.0, h]
    return fill * b + (1.0 - fill) * MU0 * h, h


def initial_nu(b: np.ndarray, h: np.ndarray) -> float:
    """Reluctivity of the first segment of a B–H curve."""
    i = next((k for k in range(1, len(b)) if b[k] > 0), 1)
    return float(h[i] / b[i])


def material(spec: dict) -> Material3D:
    """Material3D of one entry of ``FemmModel.materials`` (without magdir, which belongs to the region)."""
    fill = float(spec.get("lam_fill", 1.0))
    if "curve" in spec:  # a material of the TorqueForge database with its own B–H curve
        from torqueforge.femm.materials import spec_curve

        curve = spec_curve(spec)
        if curve is None:
            raise ValueError(f"Material '{spec['curve']}' has no B–H curve.")
        b, h = homogenised_bh(curve[1], curve[0], fill)
        return Material3D(spec["curve"], initial_nu(b, h), b=b, h=h, lam_fill=fill)
    if "library" in spec:
        lib = library().get(spec["library"])
        if lib is None:
            if spec["library"] == "Air":
                return Material3D("Air", NU0)
            raise ValueError(f"Material '{spec['library']}' is not in the FEMM library (matlib.dat).")
        fill = float(spec.get("lam_fill", lib.lam_fill))
        if lib.nonlinear:
            k_h = float(spec.get("h_scale", 1.0))
            if k_h != 1.0:  # calibration k_H: only the polarisation J needs k_H times the field (as the 2D model)
                from torqueforge.femm.materials import calibrated_curve

                h_lib, b_lib = calibrated_curve(lib.h, lib.b, k_h)
            else:
                h_lib, b_lib = lib.h, lib.b
            b, h = homogenised_bh(np.asarray(b_lib, dtype=float), np.asarray(h_lib, dtype=float), fill)
            return Material3D(lib.name, initial_nu(b, h), b=b, h=h, lam_fill=fill)
        mu = fill * lib.mu_r + (1.0 - fill)
        return Material3D(lib.name, NU0 / mu, hc=lib.hc, lam_fill=fill)
    mu = fill * float(spec["mu"]) + (1.0 - fill)
    return Material3D("", NU0 / mu, hc=float(spec.get("Hc", 0.0)), j=float(spec.get("J", 0.0)) * 1e6, lam_fill=fill)


def region_materials(model3d) -> dict[str, Material3D]:
    """Material of every region (domain name) of a 3D model."""
    mats = model3d.model2d.materials
    out = {}
    for r in model3d.regions:
        if not r.active and is_conductor(r.material) and r.material in mats:
            # conductor continued through the end region: air with the current density of the coil side
            out[r.name] = Material3D(r.material, NU0, j=float(mats[r.material].get("J", 0.0)) * 1e6)
            continue
        if not r.active or r.material == "Air":
            out[r.name] = AIR
            continue
        spec = mats.get(r.material)
        if spec is None:
            raise ValueError(f"Region {r.name}: material '{r.material}' is not defined in the 2D model.")
        m = material(spec)
        m.name = r.material
        m.magdir = r.magdir
        out[r.name] = m
    return out
