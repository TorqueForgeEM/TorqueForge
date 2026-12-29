"""Slot-wedge materials: typical values of the materials wedges and pole separators of electrical machines are made of.

Every material is one row of ``WEDGES`` with the values of the
standard named in its ``source``. Composites are taken as isotropic in the 2D mechanics (in-plane
values of the laminate); the strength is the value the tool checks the peak von Mises stress against
(``strength_kind``: ``yield`` R_p0.2 of metals, ``tensile`` or ``flexural`` strength of plastics and laminates)."""

from __future__ import annotations

CATEGORIES = {"insulating": "Insulating, non-magnetic", "magnetic": "Magnetic (iron-powder filled)",
              "metal": "Metallic, conductive"}

# id, name, trade name / designation, category, family,
# density [kg/m³], E [GPa], ν, strength [MPa], strength kind, μr, resistivity [µΩm] (None: insulator),
# thermal conductivity [W/(m·K)], max. temperature [°C], source document, url, notes
WEDGES = (
    ("epgc-203", "EP GC 203", "Glass-cloth epoxy laminate EP GC 203 (HGW 2372.4, G11)", "insulating",
     "Glass-epoxy laminate", 1900.0, 24.0, 0.2, 300.0, "tensile", 1.0, None, 0.3, 155.0,
     "EN 60893-3-2 EP GC 203", "",
     [("Tensile strength 300 MPa (ISO 527), flexural strength 400 MPa (ISO 178), flexural modulus 24 GPa (in-plane, "
      "taken as the isotropic modulus)."),
      "Density 1.85 … 2.0 g/cm³ depending on the supplier; thermal class F (155 °C), some suppliers H.",
      "Poisson's ratio: typical in-plane value of glass-cloth laminates."]),
    ("epgc-202", "EP GC 202", "Glass-cloth epoxy laminate EP GC 202 (HGW 2372.1, FR4)", "insulating",
     "Glass-epoxy laminate", 1900.0, 22.0, 0.2, 300.0, "tensile", 1.0, None, 0.3, 130.0,
     "EN 60893-3-2 EP GC 202", "",
     ["Flame-retardant glass-epoxy laminate, thermal class B (130 °C).",
      ("Typical values of EN 60893-3-2 grades: tensile strength ≈ 300 MPa, flexural strength ≈ 400 MPa, flexural "
      "modulus ≈ 22 GPa.")]),
    ("upgm-203", "UP GM 203", "Glass-mat polyester laminate UP GM 203 (HM 2471)", "insulating",
     "Glass-polyester laminate", 1900.0, 14.0, 0.25, 120.0, "tensile", 1.0, None, 0.25, 155.0,
     "EN 60893-3-5 UP GM 203", "",
     ["Glass-mat polyester, the classic low-cost wedge material; thermal class F (155 °C).",
      "Typical values: tensile strength ≈ 120 MPa, flexural strength ≈ 200 MPa, flexural modulus ≈ 14 GPa."]),
    ("peek-gf30", "PEEK GF30", "Polyether ether ketone, 30 % glass fibre", "insulating",
     "High-performance thermoplastic", 1510.0, 11.0, 0.4, 155.0, "tensile", 1.0, None, 0.43, 260.0,
     "Typical data sheet values of PEEK GF30 (ISO 527, 23 °C)", "",
     ["Injection moulded: the modulus and strength depend on the fibre orientation (values along the flow).",
      "Continuous use temperature about 240 … 260 °C."]),
    ("pai-gf30", "PAI GF30", "Polyamide-imide, 30 % glass fibre", "insulating",
     "High-performance thermoplastic", 1610.0, 14.6, 0.4, 205.0, "tensile", 1.0, None, 0.37, 260.0,
     "Typical data sheet values of PAI GF30 (ASTM D638)", "",
     ["Highest strength of the moulded wedge plastics; continuous use temperature about 250 … 260 °C."]),
    ("pps-gf40", "PPS GF40", "Polyphenylene sulfide, 40 % glass fibre", "insulating",
     "High-performance thermoplastic", 1650.0, 14.7, 0.37, 190.0, "tensile", 1.0, None, 0.3, 220.0,
     "Typical data sheet values of PPS GF40 (ISO 527, 23 °C)", "",
     ["Injection moulded, values along the flow; continuous use temperature about 200 … 240 °C."]),
    ("magnetic-epoxy", "Magnetic wedge", "Iron-powder filled glass-epoxy", "magnetic",
     "Magnetic slot wedge", 3500.0, 14.5, 0.3, 150.0, "flexural", 3.4, None, 0.6, 155.0,
     "", "",
     [("About 75 % iron powder in glass cloth and epoxy resin: magnetic (μr ≈ 3.4 at 0.3 T, lower at higher flux "
      "density – the model uses a constant μr), electrically insulating (no eddy currents)."),
      ("Density 3.5 g/cm³, flexural strength ≥ 150 MPa at 23 °C (120 MPa at 150 °C), modulus ≈ 14.5 GPa; no "
      "tensile value available: the flexural strength is the strength of the check."),
      "Temperature index 155 °C (IEC 60216)."]),
    ("al-6082-t6", "EN AW-6082 T6", "Aluminium alloy EN AW-6082 (AlSi1MgMn), T6", "metal", "Aluminium alloy",
     2700.0, 70.0, 0.33, 260.0, "yield", 1.0, 0.040, 170.0, 150.0,
     "EN 755-2 (extruded bars, minimum R_p0.2); EN 573 / alloy data sheets (physical properties)", "",
     ["R_p0.2 ≥ 260 MPa (extruded bar T6, EN 755-2); conductivity ≈ 25 MS/m (≈ 43 % IACS).",
      "Above about 150 °C the T6 temper loses strength over time."]),
    ("al-7075-t6", "EN AW-7075 T6", "Aluminium alloy EN AW-7075 (AlZn5.5MgCu), T6", "metal", "Aluminium alloy",
     2810.0, 72.0, 0.33, 480.0, "yield", 1.0, 0.0515, 130.0, 120.0,
     "EN 755-2 (extruded bars, minimum R_p0.2); alloy data sheets (physical properties)", "",
     ["High-strength aluminium for wedges of high-speed rotors: R_p0.2 ≥ 480 MPa (extruded bar T6, EN 755-2).",
      "Conductivity ≈ 19.4 MS/m (≈ 33 % IACS)."]),
    ("cube2", "CuBe2 (CW101C)", "Copper-beryllium CuBe2, age hardened (C17200)", "metal", "Copper alloy",
     8260.0, 131.0, 0.3, 1000.0, "yield", 1.0, 0.078, 105.0, 200.0,
     "EN 12163 / 12167 CW101C, age-hardened; alloy data sheets (physical properties)", "",
     [("Wedge and damper-bar material of high-speed generators: high strength and still a good conductor "
      "(≈ 12.8 MS/m, 22 % IACS)."),
      "R_p0.2 ≈ 1000 MPa after age hardening (temper dependent)."]),
    ("cucrzr", "CuCrZr (CW106C)", "Copper-chromium-zirconium CuCr1Zr, precipitation hardened", "metal",
     "Copper alloy", 8900.0, 125.0, 0.3, 300.0, "yield", 1.0, 0.0233, 320.0, 300.0,
     "EN 12163 / 12167 CW106C (R420); alloy data sheets (physical properties)", "",
     ["High conductivity (≈ 43 MS/m, 75 % IACS) with moderate strength: wedges that also act as damper bars.",
      "R_p0.2 ≈ 300 MPa (precipitation hardened, temper dependent)."]),
    ("ss-1.4301", "1.4301 (X5CrNi18-10)", "Austenitic stainless steel 1.4301 / AISI 304, solution annealed", "metal",
     "Stainless steel", 7900.0, 200.0, 0.3, 190.0, "yield", 1.0, 0.73, 15.0, 400.0,
     "EN 10088-3 (bars, minimum R_p0.2); EN 10088-1 (physical properties)", "",
     ["Non-magnetic in the annealed state (μr ≈ 1.01; cold working makes it slightly magnetic).",
      "R_p0.2 ≥ 190 MPa (bars, EN 10088-3); conductivity ≈ 1.37 MS/m."]),
    ("ti-6al-4v", "Ti-6Al-4V", "Titanium alloy Ti-6Al-4V (grade 5), annealed", "metal", "Titanium alloy",
     4430.0, 114.0, 0.34, 828.0, "yield", 1.0, 1.71, 6.7, 350.0,
     "ASTM B348 grade 5 (bars, minimum yield strength); alloy data sheets (physical properties)", "",
     ["High strength at low density and low conductivity (≈ 0.58 MS/m).",
      "Yield strength ≥ 828 MPa (ASTM B348 grade 5)."]),
)


def import_all(folder: str | None = None) -> list[dict]:
    out = []
    for (id_, name, trade, cat, family, rho, e, nu, strength, kind, mu_r, res, lam, t_max, doc, url,
         notes) in WEDGES:
        out.append({
            "schema": 1, "id": id_, "name": name, "trade_name": trade, "manufacturer": "Typical values",
            "category": cat, "family": family, "density": rho, "youngs_modulus_gpa": e, "poisson": nu,
            "strength_mpa": strength, "strength_kind": kind, "mu_r": mu_r,
            "resistivity_uohm_m": res, "conductivity_ms_m": round(1.0 / res, 3) if res else 0.0,
            "thermal_conductivity": lam, "max_temperature_c": t_max,
            "source": {"document": doc, "kind": "typical values", "url": url, "notes": notes}})
    return out
