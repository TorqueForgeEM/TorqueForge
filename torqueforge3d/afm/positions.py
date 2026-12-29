"""Rotor positions that the winding symmetry makes redundant (exact, no approximation).

Turning the whole machine by k slot pitches β = k·360°/Q maps the stator onto itself. For a symmetric three-phase
winding the coils then carry other phases: the coil of tooth j + k has the phase π(a) and the sign s·σ_j of the coil
of tooth j (phase a, sign σ_j) – a permutation π of the phases with a common sign s. The rotor turns by β as well;
if the operating currents at the rotor position θ + β are exactly the permuted currents of θ,

    i_π(a)(θ + β) = s · i_a(θ)   (the phase axes differ by the electrical angle p·β, + 180° for s = −1),

the machine at θ + β is the machine at θ turned by β – the same field, turned. Hence, exactly,

    T(θ + β) = T(θ),     ψ_π(a)(θ + β) = s · ψ_a(θ).

Together with the anti-periodicity (θ + 180° el.: currents and magnets reversed, T(θ) unchanged, ψ → −ψ) the rotor
positions of a rotation over half an electrical period fall into groups of equal solutions: for a typical tooth-coil
winding only the positions in 60° el. need a field solution (a third). The others follow by the permutation – the
same values the field solution there would give up to the mesh (every position is meshed on its own).

The positions of a study are θ_i = θ_0 + i·Δ (i < n, Δ = 180° el. / n): a symmetry applies if p·β is a multiple of Δ.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERMUTATIONS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2))


@dataclass(frozen=True)
class Map:
    """The values of a position from those of another: ψ[perm[a]] = sign · ψ_source[a], T = T_source; the field is
    the field of the source turned by ``turn_deg`` [deg mech.] about the axis and multiplied by ``field_sign``."""

    source: int
    perm: tuple[int, int, int] = (0, 1, 2)
    sign: int = 1
    turn_deg: float = 0.0
    field_sign: int = 1


    def psi(self, psi_source) -> np.ndarray:
        out = np.zeros(3)
        for a in range(3):
            out[self.perm[a]] = self.sign * psi_source[a]
        return out


def _compose(m1: tuple, m2: tuple) -> tuple:
    """Apply (perm, sign, turn, field sign) m1, then m2."""
    p1, s1, t1, f1 = m1
    p2, s2, t2, f2 = m2
    return tuple(p2[p1[a]] for a in range(3)), s1 * s2, t1 + t2, f1 * f2


def winding_symmetries(p: dict) -> list[tuple[float, tuple, int, float]]:
    """(p·β [deg el., mod 360], permutation, sign, β [deg mech.]) of every slot-pitch rotation that maps the winding
    onto itself and the operating currents onto the permuted currents (see the module docstring)."""
    from .geometry import phase_axes
    from .shapes import tooth_coils

    q, zp = int(p["N_slot"]), int(p["Zp"])
    top = tooth_coils(p)  # (phase, sign) per tooth, None: unwound (single layer: only even k map teeth onto teeth)
    axes = phase_axes(top, zp)

    def maps(k: int, perm: tuple, s: int) -> bool:
        for j in range(q):
            a, b = top[j], top[(j + k) % q]
            if (a is None) != (b is None):
                return False
            if a is not None and (b[0] != perm[a[0]] or b[1] != s * a[1]):
                return False
        return True

    out = []
    for k in range(1, q):
        found = None
        for perm in PERMUTATIONS:
            for s in (1, -1):
                if maps(k, perm, s):
                    found = (perm, s)
                    break
            if found:
                break
        if not found:
            continue
        perm, s = found
        phi = (zp * k * 360.0 / q) % 360.0
        ok = all(_angle_close(axes[perm[a]] - axes[a], phi + (180.0 if s < 0 else 0.0)) for a in range(3))
        if ok:
            out.append((phi, perm, s, k * 360.0 / q))
    return out


def _angle_close(a: float, b: float, tol: float = 1e-6) -> bool:
    d = (a - b) % 360.0
    return min(d, 360.0 - d) < tol


def position_maps(p: dict, n: int) -> list[Map]:
    """For the n positions of a rotation (Δ = 180° el. / n): how each one follows from a solved one (``source`` = its
    own index for the positions that are solved). Without a usable symmetry every position is solved."""
    if n < 2:
        return [Map(i) for i in range(n)]
    step = 180.0 / n
    gens = []  # (shift in positions on the full period of 2n, (perm, sign, turn, field sign))
    for phi, perm, s, beta in winding_symmetries(p):
        m = phi / step
        if abs(m - round(m)) < 1e-6:
            gens.append((round(m) % (2 * n), (perm, s, beta, 1)))
    gens.append((n, ((0, 1, 2), -1, 0.0, -1)))  # anti-periodicity: half a period on, ψ and the field reversed
    # the solved positions: representatives of the orbits under the generators (breadth first from i = 0, 1, …)
    known: dict[int, tuple[int, tuple]] = {}  # index on the full period -> (source, (perm, sign))
    for i in range(n):
        if i in known:
            continue
        known[i] = (i, ((0, 1, 2), 1, 0.0, 1))
        todo = [i]
        while todo:
            j = todo.pop()
            src, tr = known[j]
            for shift, g in gens:
                k = (j + shift) % (2 * n)
                if k not in known:
                    known[k] = (src, _compose(tr, g))
                    todo.append(k)
    return [Map(known[i][0], *known[i][1]) for i in range(n)]


def solved_positions(maps: list[Map]) -> list[int]:
    """The positions that need a field solution."""
    return sorted({m.source for m in maps})

