"""TorqueForge's own 2D field solver – an alternative to FEMM with the same results.

* ``native``  – the compiled library: mesher (*tangle*, MIT licence: the mesh is the one FEMM 5 makes) and the Newton /
  multifrontal Cholesky solver written for TorqueForge (``native/solver.cpp`` in the repository)
* ``session`` – :class:`OwnSession`: takes the drawing, solving and read-out commands of a pyfemm session, so every
  analysis of the program runs unchanged on either solver

Nothing of FEMM's GPL-licensed solvers is contained or needed.
"""

from .native import available
from .session import OwnSession

__all__ = ["OwnSession", "available"]
