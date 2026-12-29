"""Materials of the AFM models (shared by the 2.5D FEMM slices and the 3D NGSolve model).

The inputs are those of the TorqueForge Materials tab (:data:`torqueforge.femm.settings.MATERIAL_GROUPS`):

* cores: ``stator_steel`` / ``rotor_steel`` – a lamination of the material database (its typical B–H curve), a
  linear μr, or a custom lamination with the B–H curve of any database material (solid materials too); the stacking
  factor; the calibration factor k_H of the Calibration tab scales the field of the polarisation, B = J(H/k_H) + μ0·H
  (as the radial-flux model; a linear μr: μr/k_H);
* magnets: ``magnet`` (database grade or custom), linear (μr, H_c) at the magnet temperature and with the remanence
  factor k_Br (:func:`torqueforge.femm.materials.magnet_properties`).

A custom lamination may also name a FEMM library steel or the approximate SMC curve below.

Lamination direction: a wound tape core has its sheets parallel to the axial and circumferential directions, i.e. in
the plane of the 2.5D slices – FEMM gets the stacking factor as in-plane lamination; the 3D model uses the same
homogenised curve in every direction (isotropic approximation).
"""

from __future__ import annotations

import numpy as np

from torqueforge.femm.materials import (
    DEFAULT_LAMINATION,
    calibrated_curve,
    grade_key,
    laminations,
    library,
    magnet_properties,
)
from torqueforge.femm.materials import bh_curve as tf_bh_curve
from torqueforge.materials import soft_materials

from .params import SMC

# typical SMC (e.g. a 700 MPa grade at 800 MPa compaction), approximate: H [A/m] -> B [T]
SMC_H = np.array([0, 250, 500, 1000, 2000, 4000, 6000, 10000, 20000, 40000, 100000, 300000], float)
SMC_B = np.array([0, 0.14, 0.30, 0.58, 0.92, 1.20, 1.33, 1.47, 1.63, 1.77, 1.98, 2.25], float)


def core_source(p: dict, part: str) -> tuple[str | None, float | None]:
    """``(B–H curve name, None)`` or ``(None, linear μr)`` of the ``part`` ("stator" / "rotor") core."""
    grade = grade_key(p.get(f"{part}_steel", DEFAULT_LAMINATION))
    if grade == "linear":
        return None, float(p.get(f"{part}_mu_r", 4000.0))
    if grade == "custom":
        name = p.get(f"{part}_bh") or DEFAULT_LAMINATION
        if name in soft_materials() or name in library() or name == SMC:
            return name, None
        return DEFAULT_LAMINATION, None
    return laminations()[grade].bh, None


def core_spec(p: dict, part: str) -> dict:
    """Material spec of a core: ``{"bh": (B, H), "lam_fill"}`` (nonlinear) or ``{"mu", "Hc": 0, "lam_fill"}``."""
    name, mu_r = core_source(p, part)
    fill = float(p.get(f"{part}_stacking", 0.97))
    k_h = float(p.get(f"cal_bh_{part}", 1.0))
    if name is None:
        return {"mu": mu_r / k_h, "Hc": 0.0, "lam_fill": fill}
    if name == SMC:
        h, b = SMC_H, SMC_B
    else:
        h, b = tf_bh_curve(name)
        keep = h > 0
        h, b = np.r_[0.0, h[keep]], np.r_[0.0, b[keep]]
    if len(h) < 2:
        raise ValueError(f"No B–H curve for the {part} core '{name}'.")
    # k_H scales the field of the polarisation only, B = J(H/k_H) + μ0·H (as the radial-flux model, see
    # torqueforge.femm.materials.calibrated_curve): the slope in deep saturation stays μ0
    h, b = calibrated_curve(h, b, k_h)
    return {"bh": (np.asarray(b, float), np.asarray(h, float)), "lam_fill": fill, "name": name}


def magnet_spec(p: dict) -> dict:
    m = magnet_properties(p)
    return {"mu": float(m["mu_r"]), "Hc": float(m["hc"]), "br": float(m["br"])}


def material_specs(p: dict) -> dict[str, dict]:
    """Specs of the material classes: air, rotor iron, stator iron, magnet."""
    return {"Air": {"mu": 1.0, "Hc": 0.0}, "Rotor iron": core_spec(p, "rotor"), "Stator iron": core_spec(p, "stator"),
            "Magnet": magnet_spec(p)}


def material_text(p: dict) -> str:
    """Short description of the materials (reports): magnet, stator and rotor core."""
    from torqueforge.femm.materials import magnet_name

    def core(part: str) -> str:
        name, mu_r = core_source(p, part)
        if name is None:
            return f"linear μr = {mu_r:g}"
        db = soft_materials()
        return db[name].name if name in db else name

    return f"{magnet_name(p.get('magnet'))}, stator {core('stator')}, rotor {core('rotor')}"


def bh_curve(spec: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """B–H curve of a spec as given (without stacking), None for a linear material."""
    return spec.get("bh")
