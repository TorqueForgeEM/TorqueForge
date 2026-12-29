"""Generic soft magnetic materials and NdFeB grades: calculated typical values, no measured series.

    python -m tools.matdb.generic   # writes the JSON files, then run tools.matdb.build (loss models, data sheets)

Electrical steel: every grade is one row of ``STEEL`` with rounded typical single values (loss, polarisation at 2.5, 5
and 10 kA/m, coercivity, resistivity). The curves in between are calculated:

* B–H: an assumed knee shape between H(1.0 T) ≈ 55 A/m + 1.5·H_c and H(1.5 T) from the permeability, then the three
  polarisation values and J = J_s − c/H up to 40 kA/m, J_s from the density (alloy content).
* losses: P = k_h·f·B^α + classical eddy-current loss with skin effect + k_e·(f·B)^1.5, set by P(1.5 T, 50 Hz),
  P(1.0 T, 50 Hz) and, where given, P(1.0 T, 400 Hz).

Cobalt-iron: the B–H curves are entries of an open material library under the MIT License (see
packaging/THIRD_PARTY_NOTICES.txt) and stay as they are in the JSON files; the losses are calculated.
NdFeB: energy product from the grade number, coercivity and temperature coefficients from the temperature class."""

from __future__ import annotations

import json
import math
import os

from torqueforge.materials import MAGNET_DIR, SOFT_DIR

from .build import save

MU0 = 4e-7 * math.pi
KIND = "generic, calculated typical values"
NOTE = ("Generic grade: typical values without guarantee, calculated and not taken from a test series. Not a manufacturer's "
        "data sheet – the delivered material can differ; use its certificate for the final design.")

# id: d [mm], density, resistivity [µΩm], P1.5/50, P1.0/50, P1.0/400 (None: estimated), J2500, J5000, J10000 [T],
#     H_c [A/m], μr at 1.5 T / 50 Hz, thermal conductivity [W/(m·K)], yield strength [MPa] (None: not given)
STEEL = {
    "m235-35a": (0.35, 7600, 0.59, 2.18, 0.90, 16.9, 1.55, 1.65, 1.76, 35, 610, 21, None),
    "m250-35a": (0.35, 7600, 0.55, 2.29, 0.97, 17.1, 1.55, 1.65, 1.76, 40, 660, 22, None),
    "m270-35a": (0.35, 7650, 0.52, 2.44, 1.02, 17.3, 1.56, 1.66, 1.77, 40, 700, 23, None),
    "m330-35a": (0.35, 7650, 0.45, 2.77, 1.17, 22.3, 1.58, 1.68, 1.78, 45, 860, 26, None),
    "m250-50a": (0.50, 7600, 0.59, 2.41, 1.03, 23.4, 1.56, 1.66, 1.77, 30, 740, 21, None),
    "m270-50a": (0.50, 7600, 0.57, 2.51, 1.07, 24.1, 1.56, 1.66, 1.77, 30, 770, 21, None),
    "m290-50a": (0.50, 7600, 0.55, 2.61, 1.11, 24.9, 1.57, 1.66, 1.78, 35, 800, 22, None),
    "m400-50a": (0.50, 7700, 0.45, 3.30, 1.44, 32.2, 1.60, 1.69, 1.79, 50, 1070, 26, None),
    "m530-50a": (0.50, 7700, 0.38, 4.42, 2.01, None, 1.59, 1.68, 1.80, 70, 1100, 30, None),
    "m600-50a": (0.50, 7750, 0.33, 4.79, 2.17, None, 1.63, 1.72, 1.83, 85, 1660, 33, None),
    "m800-50a": (0.50, 7800, 0.21, 6.33, 2.89, None, 1.66, 1.74, 1.85, 100, 1810, 45, None),
    "m940-50a": (0.50, 7850, 0.18, 7.55, 3.57, None, 1.65, 1.74, 1.85, 110, 1850, 50, None),
    "no20": (0.20, 7650, 0.50, 2.44, 1.01, 12.6, 1.57, 1.66, 1.78, 45, 750, 24, 390),
    "no25": (0.25, 7600, 0.58, 2.13, 0.89, 12.8, 1.56, 1.65, 1.77, 38, 700, 21, 430),
    "no27": (0.27, 7600, 0.58, 2.14, 0.91, 13.2, 1.56, 1.65, 1.77, 38, 700, 21, 430),
    "no30": (0.30, 7600, 0.59, 2.16, 0.93, 14.4, 1.57, 1.66, 1.78, 36, 700, 21, 430),
    "no32": (0.32, 7650, 0.52, 2.35, 1.02, 16.0, 1.57, 1.66, 1.78, 40, 750, 23, 400),
    "no35": (0.35, 7600, 0.59, 2.19, 0.97, 16.5, 1.57, 1.66, 1.78, 36, 700, 21, 420),
    "no50-hp1": (0.50, 7650, 0.41, 2.69, 1.21, None, 1.64, 1.72, 1.83, 40, 1900, 28, None),
    "no50-hp2": (0.50, 7650, 0.38, 2.87, 1.32, None, 1.65, 1.74, 1.84, 45, 1950, 30, None),
    "no50-hp3": (0.50, 7700, 0.34, 3.05, 1.43, None, 1.66, 1.75, 1.85, 50, 2000, 33, None),
    "no50-hp4": (0.50, 7800, 0.30, 4.45, 2.05, None, 1.66, 1.74, 1.84, 75, 2010, 36, None),
}
LOW = ((0.1, 0.32), (0.3, 0.47), (0.5, 0.58), (0.7, 0.73), (0.9, 0.90))  # J [T], H / H(1.0 T)
KNEE = ((1.0, 0.0), (1.1, 0.075), (1.2, 0.17), (1.3, 0.325), (1.4, 0.59), (1.5, 1.0))  # J, share of log H(1.0 → 1.5 T)
STACKING = ((0.10, 0.92), (0.25, 0.95), (0.32, 0.96), (0.35, 0.97), (0.65, 0.98))  # up to this thickness

# strength class: P1.5/50, P2.0/50 at 0.35 mm, description, thicknesses
COFE = {"240": (1.6, 2.5, "soft, low loss", (0.10, 0.20, 0.35, 0.50)), "400": (3.0, 5.0, "medium strength", (0.20, 0.35)),
        "750": (11.5, 22.0, "high strength", (0.20, 0.35))}
COFE_RES, COFE_DENSITY = 0.42, 8120.0

# temperature class: H_cJ [kA/m], T_w,max [°C], α(H_cJ) [%/K]
CLASSES = {"": (955, 80, -0.62), "m": (1114, 100, -0.60), "h": (1353, 120, -0.57), "sh": (1592, 150, -0.55),
           "uh": (1990, 180, -0.51), "eh": (2388, 200, -0.47), "ah": (2786, 220, -0.45)}
ALPHA_BR = {"": -0.12, "x": -0.11, "z": -0.10}
MAGNETS = """n35 n38 n40 n42 n45 n48 n50 n52 n55 n35x n33m n35m n38m n40m n42m n45m n48m n35mx n45mx
n30h n33h n35h n38h n40h n42h n45h n48h n50h n38hx n40hx n45hx n30sh n33sh n35sh n38sh n40sh n42sh n45sh n48sh
n33shx n35shx n38shx n42shx n30shz n33shz n35shz n38shz n45shz n28uh n30uh n33uh n35uh n38uh n40uh n42uh n45uh
n30uhz n33uhz n38uhz n40uhz n28eh n30eh n33eh n35eh n38eh n40eh n30ehz n38ehz n28ah n30ah n35ah n30ahz""".split()
MAGNET_MU_R = 1.05


def _sig(x: float) -> float:
    return float(f"{x:.4g}")


def _stacking(d: float) -> float:
    return next(k for t, k in STACKING if d <= t + 1e-9)


def _kc(d: float, res: float, rho: float, f: float, mu: float) -> float:
    """Classical eddy-current coefficient [W/kg/(Hz·T)²] with the skin effect at the amplitude permeability ``mu``."""
    k = math.pi**2 * (d * 1e-3) ** 2 / (6 * res * 1e-6 * rho)
    x = d * 1e-3 * math.sqrt(math.pi * f * mu / (res * 1e-6))
    return k if x < 0.1 else k * 3 / x * (math.sinh(x) - math.sin(x)) / (math.cosh(x) - math.cos(x))


def _losses(freqs, b_max: float, p) -> list[dict]:
    out = []
    for f in freqs:
        top = b_max if f <= 100 else b_max - 0.2
        b = [round(0.1 * i, 1) for i in range(1, round(10 * top) + 1)]
        out.append({"f": f, "B": b, "P": [_sig(p(f, x)) for x in b]})
    return out


def steel(key: str) -> dict:
    d, rho, res, p15, p10, p400, j25, j50, j100, hc, mu15, lam, rp = STEEL[key]
    h1, h15 = 55 + 1.5 * hc, 1.5 / (MU0 * mu15)
    pts = [(j, h1 * k) for j, k in LOW] + [(j, h1 * (h15 / h1) ** t) for j, t in KNEE]
    pts += [(j25, 2500.0), (j50, 5000.0), (j100, 10000.0)]
    js = 2.158 - 0.048 * (7865 - rho) / 65
    pts += [(js - (js - j100) * 1e4 / h, h) for h in (15e3, 20e3, 30e3, 40e3)]
    h = [0.0] + [_sig(x) for _, x in pts]
    b = [0.0] + [_sig(j + MU0 * x) for j, x in pts]

    def eddy(f, x):
        i = next((i for i in range(1, len(b)) if b[i] >= x), len(b) - 1)
        hx = h[i - 1] + (h[i] - h[i - 1]) * (x - b[i - 1]) / (b[i] - b[i - 1])
        return _kc(d, res, rho, f, x / hx) * (f * x) ** 2

    rest = p10 - eddy(50, 1.0)  # hysteresis and excess loss at 1.0 T / 50 Hz
    ke = 8.6e-4 * math.sqrt(0.45 / res) if p400 is None else max(
        (p400 - eddy(400, 1.0) - 8 * rest) / (400**1.5 - 8 * 50**1.5), 0.0)
    kh = (rest - ke * 50**1.5) / 50
    alpha = math.log((p15 - eddy(50, 1.5) - ke * 75**1.5) / (50 * kh)) / math.log(1.5)
    cls = "M" if key.startswith("m") else "HP" if "-hp" in key else "NO"
    family = {"M": "Non-oriented electrical steel (EN 10106)", "NO": "Thin non-oriented electrical steel (EN 10303)",
              "HP": "Non-oriented electrical steel, high permeability"}[cls]
    freqs = (50, 100, 200, 400, 700, 1000) if d > 0.4 else (50, 100, 200, 400, 700, 1000, 2000)
    rec = {"schema": 1, "id": key, "name": key.upper(), "trade_name": key.upper(), "manufacturer": "Generic electrical steel",
           "family": family, "grade_class": cls, "category": "lamination", "temperature_c": 20, "thickness_mm": d,
           "density": rho, "resistivity_uohm_m": res, "conductivity_ms_m": 1 / res, "stacking": _stacking(d),
           "thermal_conductivity": lam, "youngs_modulus_gpa": 200, "youngs_modulus_typical": True, "fit_b_max": 1.5,
           "bh": {"H": h, "B": b, "note": "calculated"},
           "loss_data": _losses(freqs, 1.8, lambda f, x: kh * f * x**alpha + eddy(f, x) + ke * (f * x) ** 1.5),
           "source": {"kind": KIND, "notes": [NOTE, "B–H curve and losses: calculated from rounded typical single values "
                                              "of the grade (loss, polarisation, coercivity, resistivity)."]}}
    if rp:
        rec["yield_strength_mpa"] = rp
    return rec


def cobalt_iron(cls: str, d: float, bh: dict) -> dict:
    p15, p20, text, _ = COFE[cls]
    kc = lambda t: _kc(t, COFE_RES, COFE_DENSITY, 1.0, 0.0)
    w15, w20 = ((p - kc(0.35) * (50 * b) ** 2) / 50 for p, b in ((p15, 1.5), (p20, 2.0)))  # hysteresis per cycle
    alpha = math.log(w20 / w15) / math.log(2.0 / 1.5)
    kh = w15 / 1.5**alpha
    return {"schema": 1, "id": f"cofe50-{cls}-{d:.2f}mm", "name": f"CoFe50-{cls} {d:.2f} mm",
            "trade_name": f"CoFe50-{cls} {d:.2f} mm", "manufacturer": "Generic cobalt-iron", "family": "Cobalt-iron alloy",
            "grade_class": "CoFe", "category": "lamination", "temperature_c": 20, "thickness_mm": d,
            "density": COFE_DENSITY, "resistivity_uohm_m": COFE_RES, "conductivity_ms_m": 1 / COFE_RES,
            "stacking": _stacking(d), "thermal_conductivity": 32, "yield_strength_mpa": int(cls),
            "youngs_modulus_gpa": 210, "youngs_modulus_typical": True, "fit_b_max": 2.0,
            "bh": {"H": bh["H"], "B": bh["B"], "note": "49Co-2V of an open material library (MIT License)"},
            "loss_data": _losses((50, 100, 200, 400, 600, 1000), 2.0,
                                 lambda f, x: kh * f * x**alpha + kc(d) * (f * x) ** 2),
            "source": {"kind": KIND, "notes": [
                NOTE, f"Strength class {cls} ({text}): the number is the approximate yield strength in MPa, set by the "
                "final annealing.",
                "B–H curve: 49Co-2V of an open material library, MIT License, Copyright (c) 2026 David Meeker and "
                "contributors (third-party notices).",
                "Losses: calculated from two typical values at 50 Hz and the classical eddy-current loss of the sheet."]}}


def magnet(key: str) -> dict:
    grade, suffix = int(key[1:3]), key[3:]
    variant = suffix[-1:] if suffix[-1:] in ("x", "z") else ""
    cls = suffix[: len(suffix) - len(variant)]
    hcj, tw, alpha_hcj = CLASSES[cls]
    if not cls and grade >= 50:
        hcj, tw = 876, 60
    elif cls == "h" and grade >= 48:
        hcj = 1274
    bhmax = grade * 7.9577  # [kJ/m³], the number is in MGOe
    br = 2 * math.sqrt(MAGNET_MU_R * MU0 * bhmax * 1e3)
    hcb = min(0.95 * br / (MAGNET_MU_R * MU0) / 1e3, 0.9 * hcj)
    notes = [NOTE, "B_r and (BH)max from the grade number, H_cJ, H_cB and the temperature coefficients typical of the "
             "temperature class."]
    if variant:
        notes.append(f"Variant {variant.upper()}: α(B_r) reduced to {ALPHA_BR[variant]:g} %/K.")
    return {"schema": 1, "id": key, "name": key.upper(), "manufacturer": "Generic sintered NdFeB", "material": "NdFeB",
            "family": "Sintered NdFeB", "temperature_class": cls.upper() or "N", "variant": variant.upper(),
            "br_t": round(br, 2), "bhmax_kj_m3": round(bhmax), "hcj_ka_m": hcj, "hcb_ka_m": round(hcb, -1),
            "mu_r": MAGNET_MU_R, "alpha_br": ALPHA_BR[variant], "alpha_hcj": alpha_hcj, "tw_max_c": tw, "density": 7550,
            "resistivity_perp_uohm_m": 1.5, "resistivity_par_uohm_m": 1.3, "conductivity_ms_m": 0.6667, "curie_c": 310,
            "flexural_strength_mpa": 250, "hardness_hv": 600, "source": {"kind": KIND, "notes": notes}}


def main() -> None:
    for key in STEEL:
        save(steel(key), SOFT_DIR)
    for cls, (*_, thicknesses) in COFE.items():
        for d in thicknesses:
            with open(os.path.join(SOFT_DIR, f"cofe50-{cls}-{d:.2f}mm.json"), encoding="utf-8") as fh:
                save(cobalt_iron(cls, d, json.load(fh)["bh"]), SOFT_DIR)
    for key in MAGNETS:
        save(magnet(key), MAGNET_DIR)
    print(f"{len(STEEL)} electrical steels, {sum(len(c[3]) for c in COFE.values())} cobalt-iron grades, "
          f"{len(MAGNETS)} NdFeB grades")


if __name__ == "__main__":
    main()
