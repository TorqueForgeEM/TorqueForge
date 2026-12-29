"""Anisotropic sintered hard ferrites, Chinese grade designation (SJ/T 10410, "Y" grades).

The ranges of ``Y_GRADES`` are the standard grade table, the physical properties typical values of the material. The tool uses the typical B_r and (BH)max (middle of the range) and the minimum
H_cB and H_cJ (conservative for the demagnetisation check), like the values of the NdFeB grades.

Ferrite differs from NdFeB in the temperature behaviour: H_cJ *rises* with the temperature (α(H_cJ) > 0), so the
magnets are most at risk when cold. The isotropic grades (Y8T, Y10T) are left out (too weak for motors)."""

from __future__ import annotations

import math

MU0 = 4e-7 * math.pi
ALPHA_BR, ALPHA_HCJ = -0.20, 0.27  # reversible temperature coefficients [%/K]
DENSITY, RESISTIVITY = 5000.0, 1e8  # [kg/m³] (4.9 … 5.1 g/cm³), [µΩm] (10¹⁰ µΩcm: an insulator)
CURIE, TW_MAX = 450.0, 250.0  # [°C]
FLEXURAL, TENSILE, COMPRESSIVE = 62.0, 34.0, 895.0  # [MPa]

# grade: (B_r [mT] min, max), (H_cB [kA/m] min, max), (H_cJ [kA/m] min, max), ((BH)max [kJ/m³] min, max)
Y_GRADES = {
    "Y20": ((320, 380), (135, 190), (140, 195), (18.0, 22.0)),
    "Y22H": ((310, 360), (220, 250), (280, 320), (20.0, 24.0)),
    "Y23": ((320, 370), (170, 190), (190, 230), (20.0, 25.5)),
    "Y25": ((360, 400), (135, 170), (140, 200), (22.5, 28.0)),
    "Y26H": ((360, 390), (220, 250), (225, 255), (23.0, 28.0)),
    "Y26H-1": ((360, 390), (200, 250), (225, 255), (23.0, 28.0)),
    "Y26H-2": ((360, 380), (263, 288), (318, 350), (24.0, 28.0)),
    "Y27H": ((370, 400), (205, 250), (210, 255), (25.0, 29.0)),
    "Y28": ((370, 400), (175, 210), (180, 220), (26.0, 30.0)),
    "Y28H-1": ((380, 400), (240, 260), (250, 280), (27.0, 30.0)),
    "Y28H-2": ((360, 380), (271, 295), (382, 405), (26.0, 30.0)),
    "Y30": ((370, 400), (175, 210), (180, 220), (26.0, 30.0)),
    "Y30BH": ((380, 390), (223, 235), (231, 245), (27.0, 30.0)),
    "Y30H-1": ((380, 400), (230, 275), (235, 290), (27.0, 32.0)),
    "Y30H-2": ((395, 415), (275, 300), (310, 335), (27.0, 32.5)),
    "Y32": ((400, 420), (160, 190), (165, 195), (30.0, 33.5)),
    "Y32H-1": ((400, 420), (190, 230), (230, 250), (31.5, 35.0)),
    "Y32H-2": ((400, 440), (224, 240), (230, 250), (31.0, 34.0)),
    "Y33": ((410, 430), (220, 250), (225, 255), (31.5, 35.0)),
    "Y33H": ((410, 430), (250, 270), (250, 275), (31.5, 35.0)),
    "Y34": ((420, 440), (200, 230), (205, 235), (32.5, 36.0)),
    "Y35": ((430, 450), (215, 239), (217, 241), (33.1, 38.2)),
    "Y36": ((430, 450), (247, 271), (250, 274), (35.1, 38.3)),
    "Y38": ((440, 460), (285, 305), (294, 310), (36.6, 40.6)),
    "Y40": ((440, 460), (330, 354), (340, 360), (37.5, 41.8)),
}


def ferrite_class(grade: str) -> str:
    """List group: "H" for the grades with an H (or BH) suffix – raised coercivity –, else "std"."""
    return "H" if "H" in grade[1:] else "std"


def import_all(folder: str | None = None) -> list[dict]:
    out = []
    for g, ((br0, br1), (hcb0, _), (hcj0, _), (bh0, bh1)) in Y_GRADES.items():
        br, bh = (br0 + br1) / 2e3, (bh0 + bh1) / 2
        mu_r = min(max(br**2 / (4 * MU0 * bh * 1e3), 1.0), 1.2)
        notes = [("SJ/T 10410 grade table (ranges); the tool uses the middle of the B_r "
                 "and (BH)max ranges and the minimum H_cB and H_cJ."),
                 (f"Reversible temperature coefficients α(B_r) = {ALPHA_BR:g} %/K, α(H_cJ) = +{ALPHA_HCJ:g} %/K (typical "
                 "for hard ferrite): H_cJ rises with the temperature – the magnets are most at risk when cold."),
                 "Recoil permeability from the linear demagnetisation line: μr = B_r²/(4·μ0·(BH)max).",
                 ("Physical properties: typical values of sintered hard ferrite; electrically "
                 "an insulator – no eddy-current losses.")]
        out.append({
            "schema": 1, "id": "ferrite-" + g.lower(), "name": g, "manufacturer": "Standard grade (SJ/T 10410)",
            "material": "Ferrite", "family": "Sintered hard ferrite (anisotropic)",
            "temperature_class": ferrite_class(g), "variant": "",
            "br_t": round(br, 4), "br_min_t": br0 * 1e-3, "br_max_t": br1 * 1e-3,
            "hcb_ka_m": float(hcb0), "hcj_ka_m": float(hcj0), "bhmax_kj_m3": round(bh, 2),
            "alpha_br": ALPHA_BR, "alpha_hcj": ALPHA_HCJ, "tw_max_c": TW_MAX, "mu_r": round(mu_r, 4),
            "density": DENSITY, "resistivity_perp_uohm_m": RESISTIVITY, "resistivity_par_uohm_m": RESISTIVITY,
            "conductivity_ms_m": 0.0, "curie_c": CURIE, "flexural_strength_mpa": FLEXURAL,
            "tensile_strength_mpa": TENSILE, "compressive_strength_mpa": COMPRESSIVE, "hardness_hv": None,
            "source": {"document": "SJ/T 10410",
                       "kind": "standard grade table (ranges), typical physical properties", "notes": notes}})
    return out
