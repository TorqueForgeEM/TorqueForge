"""Axial-flux machines (AFM): layered geometry, 2.5D multi-slice FEMM and 3D NGSolve models, views.

Quick start::

    from torqueforge3d.afm import default_params, build_afm
    p = default_params("double_rotor")
    m = build_afm(p)            # layers, coils, symmetry
    from torqueforge3d.afm.slices import solve_slices
    res = solve_slices(m)       # 2.5D FEMM: torque, flux linkage
"""

from .geometry import AfmModel, build_afm
from .params import TOPOLOGIES, default_params

__all__ = ["TOPOLOGIES", "AfmModel", "build_afm", "default_params"]
