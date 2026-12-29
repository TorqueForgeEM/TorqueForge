"""Demagnetisation of the TFM magnets in the 3D field view – as for the AFM (:mod:`torqueforge3d.afm.demag_field`):
the sample points of the check (:mod:`.points`, the magnets of phase A at θ = 0 in the rotor frame) drawn on the
prism mesh of the 3D model at θ = 0 (:func:`geometry_field`: the mesh of a 3D solution, without a solve), every prism
of a magnet with the value of its nearest sample point, the other bodies without a value (grey).
"""

from __future__ import annotations

import numpy as np


def geometry_field(p: dict, theta_el: float = 0.0) -> dict:
    """The prism mesh of the TFM model of ``p`` at ``theta_el`` [° el.] as the field dict of a 3D solution
    (:meth:`.fem3d.TfmSolution.element_field`) with B = 0. The values carried as B_z are the same in the mirrored half
    and in every pole pair (mirror +1)."""
    from .fem3d import model_and_mesh

    m, mesh = model_and_mesh(p, float(theta_el))
    nl, nt = len(mesh.levels) - 1, len(mesh.overlay.tris)
    u = mesh.u_levels if mesh.u_levels is not None else np.tile(mesh.overlay.pts[:, 0], (nl + 1, 1))
    zl = mesh.z_levels if mesh.z_levels is not None else np.broadcast_to(mesh.overlay.pts[:, 1], u.shape)
    th = u / m.r_g
    r = np.asarray(mesh.levels)[:, None]
    nodes = np.stack([r * np.cos(th), r * np.sin(th), zl], axis=-1)
    return {"pts": mesh.overlay.pts.astype(np.float32), "tris": mesh.overlay.tris.astype(np.int32),
            "levels": np.asarray(mesh.levels, dtype=np.float32), "owner": np.asarray(mesh.owner, dtype=np.int16),
            "dom": np.asarray(mesh.dom_of, dtype=np.int16), "domains": list(mesh.domains),
            "B": np.zeros((nl, nt, 3), dtype=np.float32), "theta_el": float(m.theta_el), "r_g": float(m.r_g),
            "half": bool(m.half), "pole_pairs": m.pole_pairs, "nodes": nodes.astype(np.float32),
            "rotor_angle": float(m.theta_el) / m.pole_pairs, "mirror": 1 if m.half else 0,
            "glide_deg": 180.0 / m.pole_pairs if m.glide else 0.0,
            "sector_deg": 360.0 / m.pole_pairs, "repeats": m.pole_pairs, "u_range": (float(m.u0), float(m.u1))}
