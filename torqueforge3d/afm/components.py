"""The components of an axial-flux machine that the 3D views can hide (no Qt here).

A component is one part of one disc of the stack: the back iron (or core) and the magnets of a rotor, the iron (teeth,
shoes, yoke) and the coils of a stator – e.g. "Stator 1 – coils". Its key is ``"<disc label>/<part>"`` (the label of
:class:`.geometry.Element`, bottom to top: "Rotor 1", "Stator 1", …), stable for a topology and readable in a project
file. The kinds group the components of all discs (all coils, all magnets …).

The 3D field view works on the domains of the 3D mesh (``"coil/L5/c3"``: face kind / layer / …): :func:`domain_visibility`
maps them to the components – for a model with an axial mirror symmetry also for the mirrored half (layer n − 1 − i).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import COIL, MAGNET, RIRON, SIRON, TOOTH, AfmModel

PART_OF = {RIRON: "iron", SIRON: "iron", TOOTH: "iron", MAGNET: "magnets", COIL: "coils"}  # face kind -> part
PARTS = ("iron", "magnets", "coils")
KINDS = (("rotor_iron", "Rotor iron"), ("magnets", "Magnets"), ("stator_iron", "Stator iron"), ("coils", "Coils"))
PART_LABEL = {("rotor", "iron"): "back iron", ("rotor", "magnets"): "magnets", ("stator", "iron"): "iron",
              ("stator", "coils"): "coils"}


@dataclass(frozen=True)
class Component:
    key: str  # "<disc label>/<part>"
    label: str  # "Stator 1 – coils"
    kind: str  # one of KINDS


def _kind(element_kind: str, part: str) -> str:
    return part if part != "iron" else f"{element_kind}_iron"


def components(m: AfmModel) -> list[Component]:
    """The components of ``m``, disc by disc from the bottom, parts in the order iron, magnets, coils."""
    out = []
    for el in m.elements:
        parts = {PART_OF[f.kind] for li in el.layers for f in m.layers[li].faces if f.kind in PART_OF}
        for part in (q for q in PARTS if q in parts):
            label = PART_LABEL.get((el.kind, part), part)
            if el.kind == "rotor" and part == "iron" and not any(m.layers[li].kind == "rotor_yoke" for li in el.layers):
                label = "core"  # an inner rotor between two stators
            out.append(Component(f"{el.label}/{part}", f"{el.label} – {label}", _kind(el.kind, part)))
    return out


def component_of(m: AfmModel, layer: int, face_kind: str) -> str | None:
    """Key of the component that a face of kind ``face_kind`` in ``layer`` belongs to (None: air)."""
    part = PART_OF.get(face_kind)
    if part is None or not 0 <= layer < len(m.layers) or m.layers[layer].element < 0:
        return None
    return f"{m.elements[m.layers[layer].element].label}/{part}"


def domain_component(m: AfmModel, name: str, mirrored: bool = False) -> str | None:
    """Component of a domain of the 3D mesh (``"magnet/L2/0u"``) – of its mirror image with ``mirrored``."""
    parts = name.split("/")
    if len(parts) < 2 or not parts[1].startswith("L"):
        return None
    try:
        li = int(parts[1][1:])
    except ValueError:
        return None
    if mirrored:
        li = len(m.layers) - 1 - li
    return component_of(m, li, parts[0])


def domain_visibility(m: AfmModel, domains: list[str], hidden) -> tuple[np.ndarray, np.ndarray]:
    """(solved part, mirrored half): visible[d] for the domain numbers d = 0 … len(domains) (1-based, 0: none) – False
    for a domain of a hidden component, True otherwise (air, gaps, shown components)."""
    hidden = set(hidden or ())
    out = []
    for mirrored in (False, True):
        vis = np.ones(len(domains) + 1, dtype=bool)
        if hidden:
            for d, name in enumerate(domains, start=1):
                vis[d] = domain_component(m, name, mirrored) not in hidden
        out.append(vis)
    return out[0], out[1]
