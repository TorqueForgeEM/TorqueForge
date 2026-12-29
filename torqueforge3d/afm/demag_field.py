"""Demagnetisation of the AFM magnets in the 3D field view – the counterpart of the radial-flux field views
*Demagnetisation – <case>* (utilisation H_d/H_k and the field in the magnets).

The demagnetisation check (:mod:`torqueforge3d.analyses3d`, 2.5D slices or 3D model) evaluates H along the
magnetisation at fixed sample points of the magnets in the rotor frame. Here they are drawn on the prism mesh of the
3D model (:func:`geometry_field`: the mesh of a 3D solution, without a solve): every prism of a magnet takes the value
of its nearest sample point (the sample cells), the other bodies have none (grey). The values are carried as B_z of a
field dict of :meth:`.fem3d.AfmSolution.element_field`, so the 3D field view draws them with its surfaces, cuts,
hidden components and the whole machine: the copies around the axis and the mirrored half keep the value (the
magnetisation turns and flips with the field – H along it is the same in every copy).
"""

from __future__ import annotations

import numpy as np

QUANTITIES = (("demag_ratio", "Utilisation H_d/H_k"), ("demag_field", "Field against the magnetisation H_d [kA/m]"))
OVER_COLOR = "#DC2626"  # utilisation above the upper limit (red, as the radial-flux view)


def geometry_field(m) -> dict:
    """The prism mesh of the AFM model ``m`` as the field dict of a 3D solution (:mod:`.field3d`) with B = 0: the
    mesh settings of its parameters (:func:`.fem3d.mesh_settings`), the axial mirror symmetry as the solver uses it."""
    from .fem3d import domain_name, layer_levels, mesh_settings, mirror_symmetry, overlay_mesh

    ms = mesh_settings(m.params)
    ov = overlay_mesh(m, ms["h"])
    sym = mirror_symmetry(m) if bool(m.params.get("axial_symmetry", True)) else 0
    levels, owner = layer_levels(m, ms["dz_max"], ms["gap_layers"], half=sym != 0)
    names: dict[str, int] = {}
    dom_of = np.zeros((len(m.layers), ov.entity.shape[1]), dtype=np.int32)
    for li in range(len(m.layers)):
        for e in np.unique(ov.entity[li]):
            d = names.setdefault(domain_name(ov.model or m, li, int(e)), len(names) + 1)
            dom_of[li, ov.entity[li] == e] = d
    nl, nt = len(levels) - 1, len(ov.tris)
    return {"pts": ov.pts.astype(np.float32), "tris": ov.tris.astype(np.int32), "levels": levels.astype(np.float32),
            "owner": owner.astype(np.int16), "dom": dom_of.astype(np.int16), "domains": list(names),
            "B": np.zeros((nl, nt, 3), dtype=np.float32), "rotor_angle": float(m.rotor_angle),
            # the values are the same in every copy: mirrored unchanged (+1), copies around the axis unchanged
            "mirror": 1 if sym else 0, "sector_deg": 360.0 if m.full else float(m.sector_deg), "antiperiodic": False,
            "repeats": int(m.symmetry.repeats)}


def sample_values(res, ev, case_name: str, key: str) -> np.ndarray:
    """The values of the sample points (M,) of one load case: the utilisation H_d/H_k or H_d [kA/m]."""
    case = next((c for c in ev.cases if c.name == case_name), ev.cases[0])
    h_d = ev.hk - np.asarray(case.margin, dtype=float)  # = −min H_∥ over the rotor positions [A/m]
    return h_d / ev.hk if key == "demag_ratio" else h_d / 1e3


def prism_values(geom: dict, sample_xyz: np.ndarray, values: np.ndarray, field_class=None) -> np.ndarray:
    """Per prism (nl·nt,) of ``geom`` the value of the nearest sample point with a value – in the magnets only (NaN
    elsewhere and where no sample has a value). ``field_class``: the field of the mesh (default the AFM's
    :class:`.field3d.Field3d`; the TFM: :class:`torqueforge3d.tfm.field3d.TfmField3d`)."""
    from scipy.spatial import cKDTree

    if field_class is None:
        from .field3d import Field3d as field_class

    f = field_class(geom)
    magnet = np.array([False] + [n.startswith("magnet/") for n in f.domains])[np.asarray(f.groups)].ravel()
    out = np.full(f.nl * f.nt, np.nan)
    ok = np.isfinite(values)
    if not ok.any() or not magnet.any():
        return out
    xyz = np.asarray(sample_xyz, dtype=float)
    if xyz.shape[1] == 2:
        xyz = np.column_stack([xyz, np.zeros(len(xyz))])
    _d, idx = cKDTree(xyz[ok]).query(f.prism_centres()[magnet])
    out[magnet] = np.asarray(values, dtype=float)[ok][idx]
    return out


def demag_field(geom: dict, values: np.ndarray) -> dict:
    """``geom`` with the per-prism ``values`` as B_z (NaN – no value – elsewhere)."""
    b = np.full((len(values), 3), np.nan, dtype=np.float32)
    has = np.isfinite(values)
    b[has] = 0.0
    b[has, 2] = values[has]
    return dict(geom) | {"B": b.reshape(np.asarray(geom["B"]).shape)}
