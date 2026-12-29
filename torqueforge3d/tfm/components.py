"""The components of a transverse-flux machine that the 3D views can hide (no Qt here) – as for the axial-flux
machines (:mod:`torqueforge3d.afm.components`, the same :class:`~torqueforge3d.afm.components.Component` and kinds,
so the *Components* button of the AFM views serves the TFM views too).

Components of one phase (they apply to every phase ring of the three-phase view):

* UI / U: the U-cores, the I-cores, the hoop coil, the magnet rows at +z and −z, the rotor back iron;
* claw pole: the stator half at +z (its claws and side wall), the half at −z, the yoke, the hoop coil, the magnets, the
  rotor back iron; toothed discs: the disc at +z (with its teeth), the disc at −z, and the rest as the claw pole.

The 3D field view works on the domains of the 3D mesh (``"siron/L5/2"``: face kind / layer / face number):
:func:`domain_visibility` maps them to the components – for a half model (axial mirror symmetry) also for the
mirrored half, where +z and −z exchange.
"""

from __future__ import annotations

import numpy as np

from torqueforge3d.afm.components import Component

from .geometry import COIL, MAGNET, RIRON, SIRON, TfmModel

LABELS = {"u_cores": ("Stator – U-cores", "stator_iron"), "i_cores": ("Stator – I-cores", "stator_iron"),
          "z_cores": ("Stator – Z-cores", "stator_iron"), "e_cores": ("Stator – E-cores", "stator_iron"),
          "magnets_mid": ("Rotor – magnets, middle row", "magnets"), "pole_pieces": ("Rotor – pole pieces (FC)", "rotor_iron"),
          "half_pz": ("Stator – claws and wall, +z half", "stator_iron"),
          "half_mz": ("Stator – claws and wall, −z half", "stator_iron"), "yoke": ("Stator – yoke", "stator_iron"),
          "coil": ("Stator – hoop coil", "coils"), "magnets_pz": ("Rotor – magnets, row +z", "magnets"),
          "magnets_mz": ("Rotor – magnets, row −z", "magnets"), "magnets": ("Rotor – magnets", "magnets"),
          "rotor_iron": ("Rotor – back iron", "rotor_iron")}
TD_LABELS = {"half_pz": ("Stator – toothed disc +z", "stator_iron"),
             "half_mz": ("Stator – toothed disc −z", "stator_iron")}
ORDER = ("u_cores", "i_cores", "z_cores", "e_cores", "half_pz", "half_mz", "yoke", "coil", "magnets_pz", "magnets_mz", "magnets_mid",
         "magnets", "pole_pieces", "rotor_iron")
_FLIP = {"half_pz": "half_mz", "half_mz": "half_pz", "magnets_pz": "magnets_mz", "magnets_mz": "magnets_pz"}


def component_of(m: TfmModel, face) -> str | None:
    """Key of the component of a face (None: air)."""
    if face.kind == COIL:
        return "coil"
    if face.kind == RIRON:
        return "pole_pieces" if face.name == "pole piece" else "rotor_iron"
    if face.kind == MAGNET:
        if m.params["core"] in ("cp", "td", "z"):
            return "magnets"
        if m.params["core"] == "e" and face.poly.bounds[1] < 0 < face.poly.bounds[3]:
            return "magnets_mid"
        if m.params["core"] == "e" and abs(face.poly.bounds[1]) < 1e-9 and m.half:
            return "magnets_mid"
        return "magnets_pz" if face.poly.centroid.y > 0 else "magnets_mz"
    if face.kind == SIRON:
        name = face.name or ""
        if name == "U-core":
            return "u_cores"
        if name == "I-core":
            return "i_cores"
        if name == "yoke":
            return "yoke"
        if name == "Z-core":
            return "z_cores"
        if name == "E-core":
            return "e_cores"
        if name.endswith("+z"):
            return "half_pz"
        if name.endswith(("−z", "-z")):
            return "half_mz"
        return "u_cores" if m.params["core"] in ("ui", "u") else "yoke"
    return None


def components(m: TfmModel) -> list[Component]:
    """The components of ``m`` (a whole model), in the order of :data:`ORDER`."""
    keys = {component_of(m, f) for la in m.layers for f in la.faces} - {None}
    if m.params["core"] in ("ui", "u") and keys & {"magnets_pz", "magnets_mz"}:
        keys |= {"magnets_pz", "magnets_mz"}  # both rows (a half model has only one)
    labels = LABELS | (TD_LABELS if m.params["core"] == "td" else {})
    return [Component(k, *labels[k]) for k in ORDER if k in keys]


def domain_component(m: TfmModel, name: str, mirrored: bool = False) -> str | None:
    """Component of a domain of the 3D mesh of the solved model ``m`` – of its mirror image with ``mirrored``."""
    parts = name.split("/")
    if len(parts) < 3 or not parts[1].startswith("L"):
        return None
    try:
        li = int(parts[1][1:])
        e = int("".join(ch for ch in parts[2] if ch.isdigit()) or "-1")
    except ValueError:
        return None
    if not 0 <= li < len(m.layers) or not 0 <= e < len(m.layers[li].faces):
        return None
    key = component_of(m, m.layers[li].faces[e])
    return _FLIP.get(key, key) if mirrored else key


def domain_visibility(m: TfmModel, domains: list[str], hidden) -> tuple[np.ndarray, np.ndarray]:
    """(solved part, mirrored half): visible[d] for the domain numbers d = 0 … len(domains) (1-based, 0: none)."""
    hidden = set(hidden or ())
    out = []
    for mirrored in (False, True):
        vis = np.ones(len(domains) + 1, dtype=bool)
        if hidden:
            for d, name in enumerate(domains, start=1):
                vis[d] = domain_component(m, name, mirrored) not in hidden
        out.append(vis)
    return out[0], out[1]
