"""Field pictures of the map analyses (flux maps, current angle sweep, loss maps, demagnetisation).

These analyses keep only integral values of their FEMM solutions (torque, flux linkages, loss integrals). While they
run, a few characteristic solutions also keep their field – no solution is added, the field of a solved point is
read before FEMM moves on (see ``runner._FieldKeeper``):

* no load (I = 0),
* the largest torque up to the drive limit Î_max (MTPA at Î_max),
* the largest torque of the whole map (if it reaches beyond Î_max),
* the strongest field weakening (most negative i_d, then the smallest |i_q|),

an EESM at its highest field current level; the demagnetisation check keeps every load case. Loss map points are
rotations over a full electrical period: they add |B| averaged over the period and its largest value per element.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FieldSnapshot:
    """The field of one solution on the mesh of :attr:`FieldSnapshots.base` (values per element)."""

    label: str
    rotor_angle_mech: float  # rotor position of the solution [deg mech.]
    torque: float  # [Nm] (a rotation: mean over the period)
    i_d: float  # current vector of the solution (current unit of the set)
    i_q: float
    b_vec: np.ndarray  # (M, 2) (B_x, B_y) [T]
    a: np.ndarray | None = None  # (M,) A_z [Wb/m] (flux lines)
    j: np.ndarray | None = None  # (M,) J_z [A/mm²]
    b_mean: np.ndarray | None = None  # (M,) |B| averaged over one electrical period [T] (loss map points)
    b_max: np.ndarray | None = None  # (M,) largest |B| over the period [T]
    field_current: float | None = None  # EESM: field current of the solution

    @property
    def b(self) -> np.ndarray:
        return np.hypot(self.b_vec[:, 0], self.b_vec[:, 1])


@dataclass
class FieldSnapshots:
    """Field pictures kept by one analysis: the mesh (a full FEMM result) and the solutions on it."""

    base: object  # FemmResult: nodes, elements, groups, areas of the mesh (identical for every solution)
    snapshots: list  # [FieldSnapshot]
    current_unit: str = "A"
    positions: int = 1  # rotor positions of every point (loss map: per electrical period)
    # a skewed rotor: the fields every slice kept ([FieldSnapshots], slice by slice; None: unskewed –
    # the snapshots above are those of the middle slice, the demagnetisation's of the first)
    slices: list | None = None

    @property
    def labels(self) -> list[str]:
        return [s.label for s in self.snapshots]

    @property
    def has_period(self) -> bool:
        return any(s.b_mean is not None for s in self.snapshots)

    def h_vectors(self, snap: FieldSnapshot) -> np.ndarray | None:
        """(H_x, H_y) per element [A/m] of ``snap``, from its B with the materials of the mesh's solution (not stored:
        it follows from B exactly like the further positions of a rotation)."""
        from .runner import _HFromB

        return _HFromB(self.base.model, self.base)(snap.b_vec)
