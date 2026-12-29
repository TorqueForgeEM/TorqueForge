"""Rotor slot wedges and pole separators (field-wound rotors): material, eddy-current losses.

**Material.** One material of the database (``torqueforge/materials/wedges``, typical values) or own data for all
wedges and pole separators of the rotor. It sets

* the FEMM model: a constant relative permeability (magnetic wedges μr ≈ 3 … 5, all others 1);
* the losses: the conductivity of the eddy-current model below (insulators: none);
* the mechanics: density, Young's modulus, Poisson's ratio and the strength the peak von Mises stress of the wedges is
  checked against.

**Losses.** Every wedge is a bar along the stack, insulated from its neighbours (no end rings): its eddy currents
flow along the stack and close over its ends, so its net current is zero – the model of a magnet piece without
segmentation (:mod:`magnet_losses`, ``J = −σ·(∂A/∂t − C_k)`` per wedge, end correction over the stack length). The
two halves of a pole separator cut by the sector edges are one wedge. Resistance limited (the field reaction of
the eddy currents is neglected): the loss of thick wedges of good conductors at high frequency is overestimated
(``warnings``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import materials as matdb
from .magnet_losses import MagnetLayout, MagnetLossData, MagnetLossResult, magnet_layout, piece_losses
from .model import WEDGE_GROUP

DEFAULT_WEDGE = "epgc-203"
STRENGTH_LABELS = {"yield": "R_p0.2", "tensile": "tensile strength", "flexural": "flexural strength"}


def wedge_choices() -> tuple[tuple[str, str], ...]:
    return (*((k, m.label) for k, m in matdb.wedges().items()), ("custom", "Custom (own data)"))


def wedge_groups() -> tuple:
    """Groups of the wedge list: insulating / magnetic / metallic."""
    out = []
    for cat, label in matdb.WEDGE_CATEGORIES.items():
        keys = tuple(k for k, m in matdb.wedges().items() if m.category == cat)
        if keys:
            out.append((label, keys))
    return (*out, ("Own data", ("custom",)))


def wedge_material(values: dict) -> matdb.WedgeMaterial:
    """Material of the rotor wedges from the Materials values (database or custom data)."""
    key = values.get("wedge_material", DEFAULT_WEDGE)
    db = matdb.wedges()
    if key in db:
        return db[key]
    if key != "custom" and DEFAULT_WEDGE in db:  # unknown id
        return db[DEFAULT_WEDGE]
    return matdb.WedgeMaterial(
        id="custom", name="Custom", category="custom", family="", density=float(values.get("wedge_rho", 1900.0)),
        E_gpa=float(values.get("wedge_E", 20.0)), nu=float(values.get("wedge_nu", 0.3)),
        strength_mpa=float(values.get("wedge_strength", 200.0)), strength_kind="yield",
        mu_r=float(values.get("wedge_mu_r", 1.0)), conductivity_ms_m=float(values.get("wedge_sigma", 0.0)))


@dataclass(frozen=True)
class WedgeLossData(MagnetLossData):
    """Wedge data of the loss model: one piece per wedge (no segmentation), its own length the stack length."""

    label: str = ""


def wedge_loss_data(values: dict) -> WedgeLossData:
    mat = wedge_material(values)
    return WedgeLossData(conductivity_ms_m=mat.conductivity_ms_m, mu_r=mat.mu_r,
                         factor=float(values.get("cal_wd", 1.0)), label=mat.name)


@dataclass
class WedgeLossResult(MagnetLossResult):
    """Eddy-current losses of the rotor wedges (fields as for the magnets: ``per_magnet`` = per wedge of the modelled
    section, ``magnets`` = wedges of the whole machine)."""

    @property
    def wedges(self) -> int:
        return self.magnets

    @property
    def per_wedge(self) -> np.ndarray:
        return self.per_magnet


def wedge_layout(model, groups: np.ndarray, centroids: np.ndarray) -> MagnetLayout | None:
    """Wedges of the modelled section (None without wedges)."""
    return magnet_layout(model, groups, centroids, group=WEDGE_GROUP, pieces=model.wedge_pieces)


def wedge_losses(sw, data: WedgeLossData) -> WedgeLossResult | None:
    """Eddy-current losses of the rotor wedges over a full-period rotation (None without wedges or for an
    insulator)."""
    if data.conductivity_ms_m <= 0:
        return None
    if sw.span_el < 359:
        raise ValueError("Wedge losses need a rotation over a full electrical period.")
    base = sw.base
    lay = wedge_layout(sw.model, base.element_groups, base.element_centroids)
    if lay is None:
        return None
    return piece_losses(sw, data, lay, WedgeLossResult, "wedge")


def has_wedges(model) -> bool:
    return any(lb.group == WEDGE_GROUP for lb in model.sketch.labels)


def wedge_note(data: WedgeLossData, model) -> str:
    return (f"Wedge eddy-current losses ∝ n² ({data.label}, σ = {data.conductivity_ms_m:g} MS/m; every wedge "
            f"insulated, currents closing over its {model.depth_mm:g} mm length; resistance limited).")


def strength_label(mat) -> str:
    return STRENGTH_LABELS.get(mat.strength_kind, "strength")


__all__ = ["DEFAULT_WEDGE", "WedgeLossData", "WedgeLossResult", "has_wedges", "wedge_choices",
           "wedge_groups", "wedge_loss_data", "wedge_losses", "wedge_material"]
