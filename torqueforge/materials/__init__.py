"""Material database of TorqueForge: soft magnetic materials (laminations and solid steels) with their
B–H curve, specific losses P(B, f), fitted loss models and a uniform data sheet (PDF).

Every material is one JSON file in ``soft/`` (format: README.md in this folder) and one data sheet in
``datasheets/``. The JSON files are written by ``tools/matdb/build.py`` or by
hand; the build step fits the loss models (``lossfit``) and renders the data sheets.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .lossfit import MODEL_LABELS, evaluate

MU0 = 4e-7 * math.pi
ROOT = os.path.dirname(os.path.abspath(__file__))
SOFT_DIR = os.path.join(ROOT, "soft")
SHEET_DIR = os.path.join(ROOT, "datasheets")
MAGNET_DIR = os.path.join(ROOT, "magnets")
WEDGE_DIR = os.path.join(ROOT, "wedges")
WEDGE_CATEGORIES = {  # groups of the slot-wedge list, in this order
    "insulating": "Insulating, non-magnetic",
    "magnetic": "Magnetic (iron-powder filled)",
    "metal": "Metallic, conductive",
}
MAGNET_CLASSES = {  # temperature classes of sintered NdFeB (suffix of the grade name), in list order
    "N": "N – up to 60 … 80 °C", "M": "M – up to 100 °C", "H": "H – up to 120 … 140 °C", "SH": "SH – up to 150 °C",
    "UH": "UH – up to 180 °C", "EH": "EH – up to 200 °C", "AH": "AH – up to 220 °C",
}
MAGNET_VARIANTS = {"": "Standard", "X": "X – lower α(B_r)", "Z": "Z – lowest α(B_r)"}
MAGNET_FAMILIES = {"NdFeB": "NdFeB – sintered neodymium (generic)", "Ferrite": "Ferrite – sintered hard ferrite (Y grades)"}
FERRITE_CLASSES = {"std": "Standard", "H": "H / BH – raised coercivity"}  # list groups of the ferrites
SCHEMA = 1
CLASS_LABELS = {  # groups of the material lists, in this order
    "M": "M…-A – non-oriented, EN 10106 (generic)",
    "HP": "NO…-HP – non-oriented, high permeability (generic)",
    "NO": "NO – thin, high strength, EN 10303 (generic)",
    "CoFe": "CoFe – cobalt-iron (generic)",
    "other": "Other laminations",
    "solid": "Solid materials",
}
H_MAX = 5.0e5  # [A/m] the B–H curve for FEMM reaches this far (saturation extrapolated)
POINTS_PER_DECADE = 40  # of the resampled B–H curve for FEMM


@dataclass(frozen=True)
class SoftMaterial:
    """One soft magnetic material of the database (fields as in the JSON file, see README.md)."""

    id: str
    name: str
    manufacturer: str
    category: str  # "lamination" | "solid"
    family: str
    grade_class: str  # group of the lamination list (CLASS_LABELS)
    thickness_mm: float  # 0 for solid material
    density: float  # [kg/m³]
    conductivity_ms_m: float  # [MS/m]
    stacking: float
    bh_h: np.ndarray  # measured initial curve H [A/m]
    bh_b: np.ndarray  # B [T]
    loss_data: tuple = ()  # ({"f": Hz, "B": [T], "P": [W/kg]}, …)
    loss_models: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        """Short list entry: grade, thickness, P at 1.5 T / 50 Hz (no manufacturer: the list groups the grades)."""
        parts = [self.name]
        if self.thickness_mm > 0 and f"{self.thickness_mm:.2f} mm" not in self.name:
            parts.append(f"{self.thickness_mm:g} mm")
        p = self.p_at(1.5, 50.0) if self.loss_data else None
        if p:
            parts.append(f"{p:.2f} W/kg")
        return " · ".join(parts)

    @property
    def datasheet(self) -> str:
        """Path of the data sheet PDF (may be missing until ``tools/matdb/build.py`` ran)."""
        return os.path.join(SHEET_DIR, f"{self.id}.pdf")

    def p_at(self, b: float, f: float) -> float | None:
        """Specific loss [W/kg] at (B, f) from the measured data (log-log interpolation over B at that frequency),
        else from the fitted model (coefficients over B, else constant Bertotti); None without loss data."""
        for c in self.loss_data:
            if abs(c["f"] - f) < 1e-6:
                bb, pp = np.asarray(c["B"], float), np.asarray(c["P"], float)
                if len(bb) > 1 and bb.min() <= b <= bb.max():
                    o = np.argsort(bb)
                    return float(np.exp(np.interp(math.log(b), np.log(bb[o]), np.log(pp[o]))))
        for model in ("bertotti_b", "bertotti"):
            m = self.loss_models.get(model)
            if m:
                return float(evaluate(model, m, b, f))
        return None

    def bh_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """(H, B) for FEMM: the measured curve from (0, 0), strictly increasing, extended into saturation."""
        return femm_curve(self.bh_h, self.bh_b)


def femm_curve(h, b, h_max: float = H_MAX) -> tuple[np.ndarray, np.ndarray]:
    """Clean B–H curve for FEMM: sorted, starting at (0, 0), B and H strictly increasing; beyond the last measured
    point the polarisation approaches saturation as J = J_s − c/H (fitted to the last two points, J_s at most
    0.3 T above the last point) and B = J + μ0·H, up to ``h_max``; then resampled densely (``POINTS_PER_DECADE``,
    monotone PCHIP over log H, the measured points kept) so that FEMM's spline and a linear lookup agree."""
    h, b = np.asarray(h, float), np.asarray(b, float)
    keep = (h > 0) & (b > 0) & np.isfinite(h) & np.isfinite(b)
    h, b = h[keep], b[keep]
    o = np.argsort(h)
    h, b = h[o], b[o]
    hh, bb = [0.0], [0.0]
    for hi, bi in zip(h, b, strict=True):  # strictly increasing in both
        if hi > hh[-1] * (1 + 1e-9) and bi > bb[-1] + 1e-6:
            hh.append(float(hi))
            bb.append(float(bi))
    h, b = np.array(hh), np.array(bb)
    if len(h) >= 3 and h[-1] < h_max:
        j = b - MU0 * h
        (h1, j1), (h2, j2) = (h[-2], j[-2]), (h[-1], j[-1])
        c = max((j2 - j1) / (1 / h1 - 1 / h2), 0.0) if j2 > j1 else 0.0
        j_s = min(j2 + c / h2, j2 + 0.3)
        c = (j_s - j2) * h2
        n = max(int(np.ceil(np.log(h_max / h2) / np.log(1.25))), 1)  # steps of ≤ 25 % (FEMM interpolates)
        ext = h2 * np.geomspace(1.25, h_max / h2, n) if h_max / h2 > 1.25 else np.array([h_max])
        b_ext = j_s - c / ext + MU0 * ext
        h, b = np.concatenate([h, ext]), np.concatenate([b, b_ext])
    if len(h) >= 4:  # dense and monotone (PCHIP over log H): FEMM's spline and a linear lookup agree
        from scipy.interpolate import PchipInterpolator

        grid = np.geomspace(h[1], h[-1], int(np.ceil(np.log10(h[-1] / h[1]) * POINTS_PER_DECADE)) + 1)
        near = np.abs(np.log(grid[:, None] / h[None, 1:])).min(axis=1) < 1e-6  # the measured point is there already: two
        grid = np.unique(np.concatenate([h[1:], grid[~near]]))  # points a rounding error apart have no usable slope
        b = PchipInterpolator(np.log(h[1:]), b[1:])(np.log(grid))
        start = np.linspace(0.0, 1.0, 6)[:-1]  # below the first point: constant initial permeability
        h, b = np.concatenate([start * grid[0], grid]), np.concatenate([start * b[0], b])
    return h, b


def from_dict(d: dict) -> SoftMaterial:
    bh = d.get("bh", {})
    return SoftMaterial(
        id=d["id"], name=d["name"], manufacturer=d.get("manufacturer", ""), category=d.get("category", "lamination"),
        family=d.get("family", ""), grade_class=d.get("grade_class", "other"), thickness_mm=float(d.get("thickness_mm", 0.0)), density=float(d["density"]),
        conductivity_ms_m=float(d.get("conductivity_ms_m", 0.0)), stacking=float(d.get("stacking", 1.0)),
        bh_h=np.asarray(bh.get("H", []), float), bh_b=np.asarray(bh.get("B", []), float),
        loss_data=tuple(d.get("loss_data", [])), loss_models=dict(d.get("loss_models", {})),
        source=dict(d.get("source", {})), raw=d)


@lru_cache(maxsize=1)
def soft_materials() -> dict[str, SoftMaterial]:
    """All soft magnetic materials of the database by id (sorted: laminations by group, thickness and name)."""
    out = []
    if os.path.isdir(SOFT_DIR):
        for fn in os.listdir(SOFT_DIR):
            if fn.endswith(".json"):
                with open(os.path.join(SOFT_DIR, fn), encoding="utf-8") as fh:
                    out.append(from_dict(json.load(fh)))
    order = list(CLASS_LABELS)
    natural = lambda name: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]  # M940 before M1000
    out.sort(key=lambda m: (order.index(m.grade_class) if m.grade_class in order else len(order), m.thickness_mm,
                            natural(m.name)))
    return {m.id: m for m in out}


def laminations() -> dict[str, SoftMaterial]:
    return {k: m for k, m in soft_materials().items() if m.category == "lamination"}


def solids() -> dict[str, SoftMaterial]:
    return {k: m for k, m in soft_materials().items() if m.category == "solid"}


@dataclass(frozen=True)
class MagnetMaterial:
    """A permanent-magnet grade of the database (linear demagnetisation line; fields as in the JSON file)."""

    id: str
    name: str
    temperature_class: str
    variant: str
    br: float  # typical remanence at 20 °C [T]
    hcb: float  # [A/m]
    hcj: float  # minimum intrinsic coercivity at 20 °C [A/m]
    bhmax: float  # [J/m³]
    alpha_br: float  # [%/K]
    alpha_hcj: float  # [%/K]
    tw_max: float  # maximum working temperature [°C]
    mu_r: float
    density: float  # [kg/m³]
    conductivity_ms_m: float  # [MS/m] (perpendicular to the magnetisation: the eddy currents of the 2D model)
    material: str = "NdFeB"  # MAGNET_FAMILIES
    source: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        br = f"{self.br:.3f}" if self.material == "Ferrite" else f"{self.br:.2f}"  # ferrites differ by a few mT
        return f"{self.name} · B_r {br} T · H_cJ ≥ {self.hcj / 1e3:.0f} kA/m"

    @property
    def datasheet(self) -> str:
        return os.path.join(SHEET_DIR, f"{self.id}.pdf")

    def grade_dict(self) -> dict:
        """The catalogue values in SI units (as the demagnetisation check and the model use them)."""
        return {"br": self.br, "hcb": self.hcb, "hcj": self.hcj, "bhmax": self.bhmax, "alpha_br": self.alpha_br,
                "alpha_hcj": self.alpha_hcj, "tw_max": self.tw_max, "mu_r": self.mu_r}


def magnet_from_dict(d: dict) -> MagnetMaterial:
    return MagnetMaterial(
        id=d["id"], name=d["name"], temperature_class=d.get("temperature_class", "N"), variant=d.get("variant", ""),
        br=float(d["br_t"]), hcb=float(d["hcb_ka_m"]) * 1e3, hcj=float(d["hcj_ka_m"]) * 1e3,
        bhmax=float(d["bhmax_kj_m3"]) * 1e3, alpha_br=float(d["alpha_br"]), alpha_hcj=float(d["alpha_hcj"]),
        tw_max=float(d.get("tw_max_c", float("nan"))), mu_r=float(d["mu_r"]), density=float(d.get("density", 7500.0)),
        conductivity_ms_m=float(d.get("conductivity_ms_m", 0.0)), material=d.get("material", "NdFeB"),
        source=dict(d.get("source", {})), raw=d)


@lru_cache(maxsize=1)
def magnets() -> dict[str, MagnetMaterial]:
    """All magnet grades by id: by material (NdFeB, ferrite), temperature class / ferrite group, variant, B_r."""
    out = []
    if os.path.isdir(MAGNET_DIR):
        for fn in os.listdir(MAGNET_DIR):
            if fn.endswith(".json"):
                with open(os.path.join(MAGNET_DIR, fn), encoding="utf-8") as fh:
                    out.append(magnet_from_dict(json.load(fh)))
    fam, cls, var = list(MAGNET_FAMILIES), [*MAGNET_CLASSES, *FERRITE_CLASSES], list(MAGNET_VARIANTS)
    out.sort(key=lambda m: (fam.index(m.material) if m.material in fam else len(fam),
                            cls.index(m.temperature_class) if m.temperature_class in cls else len(cls),
                            var.index(m.variant) if m.variant in var else len(var), m.br, m.name))
    return {m.id: m for m in out}


@dataclass(frozen=True)
class WedgeMaterial:
    """A slot-wedge material of the database (typical values; fields as in the JSON file)."""

    id: str
    name: str
    category: str  # WEDGE_CATEGORIES
    family: str
    density: float  # [kg/m³]
    E_gpa: float  # Young's modulus (composites: in-plane, taken as isotropic)
    nu: float
    strength_mpa: float  # checked against the peak von Mises stress
    strength_kind: str  # "yield" (R_p0.2) | "tensile" | "flexural"
    mu_r: float  # relative permeability (constant)
    conductivity_ms_m: float  # [MS/m], 0: insulator
    max_temperature_c: float = float("nan")
    source: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        """List entry: name and what sets it apart (conductivity / permeability / strength)."""
        parts = [self.name]
        if self.conductivity_ms_m > 0:
            parts.append(f"σ {self.conductivity_ms_m:.3g} MS/m")
        if self.mu_r != 1.0:
            parts.append(f"μr {self.mu_r:g}")
        parts.append(f"{self.strength_mpa:g} MPa")
        return " · ".join(parts)

    @property
    def datasheet(self) -> str:
        return os.path.join(SHEET_DIR, f"wedge-{self.id}.pdf")


def wedge_from_dict(d: dict) -> WedgeMaterial:
    return WedgeMaterial(
        id=d["id"], name=d["name"], category=d.get("category", "insulating"), family=d.get("family", ""),
        density=float(d["density"]), E_gpa=float(d["youngs_modulus_gpa"]), nu=float(d.get("poisson", 0.3)),
        strength_mpa=float(d["strength_mpa"]), strength_kind=d.get("strength_kind", "yield"),
        mu_r=float(d.get("mu_r", 1.0)), conductivity_ms_m=float(d.get("conductivity_ms_m", 0.0)),
        max_temperature_c=float(d.get("max_temperature_c", float("nan"))), source=dict(d.get("source", {})), raw=d)


@lru_cache(maxsize=1)
def wedges() -> dict[str, WedgeMaterial]:
    """All slot-wedge materials by id: by category, then density."""
    out = []
    if os.path.isdir(WEDGE_DIR):
        for fn in os.listdir(WEDGE_DIR):
            if fn.endswith(".json"):
                with open(os.path.join(WEDGE_DIR, fn), encoding="utf-8") as fh:
                    out.append(wedge_from_dict(json.load(fh)))
    cats = list(WEDGE_CATEGORIES)
    out.sort(key=lambda m: (cats.index(m.category) if m.category in cats else len(cats), m.density, m.name))
    return {m.id: m for m in out}


__all__ = ["MAGNET_CLASSES", "MODEL_LABELS", "MagnetMaterial", "SoftMaterial", "WedgeMaterial", "femm_curve", "from_dict",
           "laminations", "magnets", "soft_materials", "solids", "wedges"]
