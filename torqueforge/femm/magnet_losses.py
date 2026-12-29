"""Eddy-current losses in the permanent magnets from a full-period rotation (resistance limited, 2D + end correction).

**2D part.** In the 2D model the eddy currents flow along the stack (z). Inside a magnet segment k the electric
field is E_z = −∂A/∂t − ∂V/∂z, and the segment is insulated from its neighbours, so the potential gradient ∂V/∂z
(constant over the segment) makes its net current zero:

    J = −σ·(∂A/∂t − C_k(t)),        C_k(t) = (1/S_k)·∫_Sk ∂A/∂t dS       (area-weighted mean over the segment)

A_z of every magnet element over one electrical period (rotor frame: the rotor mesh turns with the rotor, the air-gap
element couples it to the stator) is Fourier-decomposed; harmonic n (ω_n = n·ω_1) contributes σ·ω_n²·|Â_n − ⟨Â_n⟩|²/2
to the time-averaged loss density. With a fractional number of slots per pole pair the rotor field does not repeat
within one period; then the rate ∂A/∂t inside the period is decomposed instead (:func:`window_rate_spectrum`).
The reaction of the eddy currents on the field is neglected (resistance
limited): valid while the segments are narrow compared with the skin depth δ = √(2/(ω_n·μ·σ)) – otherwise the loss
is overestimated (``MagnetLossResult.warnings``). The loss is ∝ σ and ∝ f_1², so one sweep serves every speed.

**Segmentation across the width** is applied in post-processing: the field does not depend on σ in this model, so
splitting a magnet into N_c equal strips only changes the segments the mean C_k is taken over. Each magnet piece of
the drawing (several pieces of one pole stay separate) is split along its width – the long side of a straight
magnet, the arc of a magnet on a circle.

**Axial segmentation and finite length.** In 2D the currents return only at infinity. In a segment of length
l = L/N_ax they close over its ends. The 2D current of every segment is split into width modes cos(mπ·x/b) (b: segment
width); in a thin plate with the field normal to it each mode loses, relative to 2D (l → ∞),

    k_m = 1 − (2r/π)·tanh(π/(2r)),        r = b/(m·l)                                  (:func:`mode_factor`)

A field that changes uniformly over the width (mode 1 dominates) is corrected with the full width, while slot
harmonics that alternate within the magnet (high modes) close their currents locally and keep nearly their 2D loss.
For a uniform field the modes add up to the torsion function of the rectangle (:func:`axial_factor`). The rest of
the current (variation across the thickness) keeps its 2D loss. The local loss density keeps its 2D distribution,
scaled per segment and harmonic (averaged along z).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .model import MAGNET_GROUP, MU0

NC_MAX = 16  # segment counts across the width evaluated per run (the choice stays live)


@dataclass(frozen=True)
class MagnetLossData:
    """Magnet data of the loss model (Materials and Calibration tabs)."""

    conductivity_ms_m: float = 0.67  # electrical conductivity [MS/m] (sintered NdFeB ≈ 0.6 … 0.8)
    segments_width: int = 1  # equal segments across the width of every magnet piece
    segments_axial: int = 1  # equal segments along the stack
    mu_r: float = 1.05  # recoil permeability (skin depth)
    factor: float = 1.0  # calibration factor on the magnet losses

    @property
    def sigma(self) -> float:
        """Conductivity [S/m] times the calibration factor (the loss is ∝ σ)."""
        return self.conductivity_ms_m * 1e6 * self.factor

    @property
    def nc(self) -> int:
        return int(min(max(self.segments_width, 1), NC_MAX))


def axial_factor(b: float, l: float, terms: int = 40) -> float:
    """Loss of a segment b × l (b across the width, l along the stack) relative to the 2D value (l → ∞), for a
    uniform field change: the torsion function of the rectangle."""
    if not (b > 0) or not math.isfinite(l):
        return 1.0
    if l <= 0:
        return 0.0
    short, long_ = min(b, l), max(b, l)
    r = short / long_
    n = np.arange(1, 2 * terms, 2, dtype=float)
    k = 1.0 - 192.0 / math.pi**5 * r * float(np.sum(np.tanh(n * math.pi / (2.0 * r)) / n**5))
    return k * (short / b) ** 2


# ---------------------------------------------------------------------------------------------- magnet pieces
@dataclass
class MagnetLayout:
    """Magnet elements of the mesh grouped into magnet pieces, with their position across the width."""

    elements: np.ndarray  # (M,) mesh indices of the magnet elements
    piece: np.ndarray  # (M,) piece index of every element
    s: np.ndarray  # (M,) position across the piece width, 0 … 1
    sign: np.ndarray  # (M,) +1, or −1 for the half of a cut magnet taken from the other sector edge (antiperiodic)
    width_mm: np.ndarray  # (P,) width of every piece (the dimension the currents return over)
    n_pieces: int

    def segments(self, nc: int) -> np.ndarray:
        """Segment index of every element for ``nc`` segments per piece (piece·nc + strip)."""
        strip = np.minimum((self.s * nc).astype(int), nc - 1)
        return self.piece * nc + strip

    def local(self, nc: int) -> np.ndarray:
        """Position of every element across its segment (0 … 1) for ``nc`` segments per piece."""
        strip = np.minimum((self.s * nc).astype(int), nc - 1)
        return np.clip(self.s * nc - strip, 0.0, 1.0)


def _width_coordinate(poly, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Normalised coordinate across the width of a magnet piece (0 … 1) and the width [mm]. Pieces that fill an
    annular sector (magnets on circles) are split by angle, the others along the long side of their minimum
    rotated rectangle."""
    from shapely.geometry import Point

    xy = np.asarray(poly.exterior.coords)
    phi0 = math.atan2(poly.centroid.y, poly.centroid.x)
    wrap = lambda a: (a - phi0 + math.pi) % (2 * math.pi) - math.pi  # relative to the piece centre
    phi_v = wrap(np.arctan2(xy[:, 1], xy[:, 0]))
    r_min, r_max = Point(0.0, 0.0).distance(poly), float(np.hypot(xy[:, 0], xy[:, 1]).max())
    span = float(phi_v.max() - phi_v.min())
    sector = 0.5 * (r_max**2 - r_min**2) * span
    if r_min > 1e-9 and sector > 0 and poly.area / sector > 0.97:  # on circles: split by angle
        phi = wrap(np.arctan2(y, x))
        return np.clip((phi - phi_v.min()) / span, 0.0, 1.0), 0.5 * (r_min + r_max) * span
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    u = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    length = float(np.hypot(*u))
    u = u / length
    proj = x * u[0] + y * u[1]
    p_rect = rect @ u
    return np.clip((proj - p_rect.min()) / length, 0.0, 1.0), length


def _long_side(poly) -> float:
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:3]
    return float(max(np.hypot(*(rect[1] - rect[0])), np.hypot(*(rect[2] - rect[1]))))


def join_stacked(polys: list, piece: np.ndarray) -> tuple[list, np.ndarray]:
    """Join pieces that share (nearly) their whole long side: one magnet drawn in layers across its thickness (e.g.
    the north and south halves of the rotor drawings). Segments of a magnet share only their short sides and stay
    apart."""
    import shapely

    parent = list(range(len(polys)))
    find = lambda i: i if parent[i] == i else find(parent[i])
    long_sides = [_long_side(p) for p in polys]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            shared = polys[i].buffer(1e-6).intersection(polys[j].boundary).length
            if shared > 0.9 * min(long_sides[i], long_sides[j]):
                parent[find(j)] = find(i)
    roots = sorted({find(i) for i in range(len(polys))})
    if len(roots) == len(polys):
        return polys, piece
    renum = {r: k for k, r in enumerate(roots)}
    joined = [shapely.union_all([p for i, p in enumerate(polys) if find(i) == r], grid_size=1e-7).buffer(0)
              for r in roots]
    joined = [g if g.geom_type == "Polygon" else g.convex_hull for g in joined]
    return joined, np.array([renum[find(int(p))] for p in piece], dtype=int)


def piece_directions(model, polys: list) -> list[float | None]:
    """Magnetisation direction [°] of every magnet piece from the magnet labels of the model's sketch (None: no label
    inside, or a direction that varies in the magnet – the ideal Halbach law)."""
    import shapely

    labels = [lb for lb in getattr(getattr(model, "sketch", None), "labels", ()) or ()
              if getattr(lb, "group", None) == MAGNET_GROUP]
    out = []
    for poly in polys:
        dirs = {float(lb.magdir) % 360.0 for lb in labels
                if isinstance(lb.magdir, int | float) and shapely.contains_xy(poly.buffer(1e-6), lb.x, lb.y)}
        out.append(dirs.pop() if len(dirs) == 1 else None)
    return out


def across_edge(model, polys: list, i: int, j: int, dirs: list | None = None) -> bool:
    """Whether piece ``j`` on the start edge of the sector, turned by the sector angle, continues piece ``i`` on its end
    edge as the same magnet (the two halves of a magnet cut by the sector edge) – touching alone is not enough: the
    segments of a Halbach array or of a segmented pole touch along their sides and stay separate magnets.

    * Known magnetisation of both (``dirs``, :func:`piece_directions`): the same magnet has the same direction – that
      of piece ``j`` turned by the sector angle (and reversed for an antiperiodic sector).
    * Otherwise (a law varying in the magnet; pieces without magnetisation, e.g. wedges): by size – the halves of a
      cut magnet are each narrower than the widest piece away from the edges in the same ring; two whole pieces are
      not. Without such a piece (the sector holds cut halves only) they are joined."""
    sym = model.symmetry
    if dirs is not None and dirs[i] is not None and dirs[j] is not None:
        turned = dirs[j] + sym.angle_deg + (180.0 if sym.kind == "antiperiodic" else 0.0)
        return abs((dirs[i] - turned + 180.0) % 360.0 - 180.0) < 5.0  # neighbouring segments: ≥ 10° apart
    from shapely.geometry import Point

    width = lambda p: _width_coordinate(p, np.zeros(0), np.zeros(0))[1]
    radii = lambda p: (Point(0.0, 0.0).distance(p), float(np.hypot(*np.asarray(p.exterior.coords).T).max()))
    (lo, hi) = radii(polys[i])
    # the pieces away from the edges in the same ring (a double rotor: the magnets of the same rotor)
    inner = [p for p in polys if not _on_sector_edge(p, sym.angle_deg) and radii(p)[0] < hi and radii(p)[1] > lo]
    if not inner:
        return True
    widest = max(width(p) for p in inner)
    return width(polys[i]) < widest * (1 - 1e-3) and width(polys[j]) < widest * (1 - 1e-3)


def _on_sector_edge(poly, theta_deg: float) -> bool:
    """The piece touches one of the sector edges (the rays at 0° and θ)."""
    from shapely.geometry import LineString

    r = 2.0 * float(np.hypot(*np.asarray(poly.exterior.coords).T).max()) + 1.0
    t = math.radians(theta_deg)
    edges = (LineString([(0.0, 0.0), (r, 0.0)]), LineString([(0.0, 0.0), (r * math.cos(t), r * math.sin(t))]))
    near = poly.boundary.buffer(1e-6)
    return any(near.intersection(e).length > 1e-4 for e in edges)


def magnet_layout(model, groups: np.ndarray, centroids: np.ndarray, group: int = MAGNET_GROUP,
                  pieces: tuple | None = None) -> MagnetLayout | None:
    """Magnet pieces of the modelled section and the position of every magnet element across its piece (rotor at its
    drawn position, i.e. the unrotated mesh). Halves of a magnet cut by the sector edges are joined (the half at the
    start edge, turned by the sector angle, continues the one at the end edge – :func:`across_edge`; whole segments that
    only touch at the edge stay apart). None without magnets. ``group`` and
    ``pieces`` (outlines; default the model's magnet pieces): the same for other insulated conductors of the rotor
    (slot wedges)."""
    import shapely
    from shapely import affinity
    from shapely.geometry import Polygon

    idx = np.flatnonzero(groups == group)
    pieces = model.magnet_pieces if pieces is None else pieces
    if not len(idx) or not pieces:
        return None
    x, y = centroids[idx, 0].astype(float), centroids[idx, 1].astype(float)
    polys = [Polygon(p) for p in pieces]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    sign = np.ones(len(idx))
    inside = np.stack([shapely.contains_xy(p, x, y) for p in polys])  # (P, M)
    dist = np.stack([shapely.distance(p, shapely.points(x, y)) for p in polys])
    piece = np.where(inside.any(axis=0), inside.argmax(axis=0), dist.argmin(axis=0))

    polys, piece = join_stacked(polys, piece)

    # cut magnets: a piece on the end edge (θ) continues with a piece on the start edge (0) turned by θ
    sym = model.symmetry
    theta = sym.angle_deg
    xs, ys = x.copy(), y.copy()
    merged = list(range(len(polys)))
    shapes = list(polys)
    if sym.kind != "full":
        sgn = -1.0 if sym.kind == "antiperiodic" else 1.0
        c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
        dirs = piece_directions(model, polys) if group == MAGNET_GROUP else None
        for j, pj in enumerate(polys):
            turned = affinity.rotate(pj, theta, origin=(0, 0))
            for i, pi in enumerate(polys):
                if i == j or merged[i] != i or merged[j] != j:
                    continue
                if (pi.boundary.intersection(turned.boundary).length > 1e-3 * max(pi.length, 1e-9)
                        and across_edge(model, polys, i, j, dirs)):
                    merged[j] = i
                    shapes[i] = shapely.union_all([pi, turned]).buffer(0)
                    sel = piece == j
                    xs[sel], ys[sel] = c * x[sel] - s * y[sel], s * x[sel] + c * y[sel]
                    sign[sel] = sgn
                    break
    piece = np.asarray(merged)[piece]
    keep = sorted(set(merged))
    renum = {p: k for k, p in enumerate(keep)}
    piece = np.array([renum[p] for p in piece], dtype=int)
    s_coord, widths = np.zeros(len(idx)), np.zeros(len(keep))
    for k, p in enumerate(keep):
        sel = piece == k
        shape = shapes[p]
        if shape.geom_type != "Polygon":  # numerically split union: take the hull
            shape = shape.convex_hull
        s_coord[sel], widths[k] = _width_coordinate(shape, xs[sel], ys[sel])
    return MagnetLayout(elements=idx, piece=piece, s=s_coord, sign=sign, width_mm=widths, n_pieces=len(keep))


# ---------------------------------------------------------------------------------------------- loss integrals
def rotor_periodic(model) -> bool:
    """True if the field in the rotor frame repeats every electrical period: after one period the rotor has turned
    one pole pair, which is a symmetry of the rotor, but it is back in the same place relative to the slots only if
    the slots per pole pair Q/p are a whole number (12 slots / 10 poles: Q/p = 2.4, the rotor field repeats only
    after 5 periods)."""
    q, p = int(getattr(model, "slots", 0) or 0), max(int(model.pole_pairs), 1)
    return q <= 0 or q % p == 0


def rotor_period(model) -> int:
    """Electrical periods after which the field in the rotor frame repeats: P = p / gcd(Q, p) (1 for a whole number of
    slots per pole pair; 12 slots / 10 poles: 5). Its harmonics are the multiples of f_1/P."""
    q, p = int(getattr(model, "slots", 0) or 0), max(int(model.pole_pairs), 1)
    return 1 if q <= 0 else p // math.gcd(q, p)


def dominant_window_order(x: np.ndarray, seg: np.ndarray, area: np.ndarray, n_seg: int, period: int) -> float:
    """Order (multiple of 1/``period``) of the strongest line in the rate of a rotor-frame signal that repeats only
    every ``period`` electrical periods, from one period ``x`` (N positions, M elements): the rate inside the period
    (as :func:`window_rate_spectrum`) zero-padded to ``period`` periods, its net-current-free part (segment mean
    removed) summed over the elements per frequency; the peak of this periodogram lies at the frequency of an isolated
    line (12 slots / 10 poles: 2.4·f_1, which the bins of one period split between orders 2 and 3)."""
    n = x.shape[0]
    d = np.diff(np.asarray(x, dtype=float), axis=0)
    spec = np.fft.rfft(d, n=period * n, axis=0)
    p = (np.abs(_deviation(spec, seg, area, n_seg)) ** 2 * area[None, :]).sum(axis=1)
    p[0] = 0.0  # the mean (drift) is no line
    return float(np.argmax(p)) / period


def window_rate_spectrum(x: np.ndarray, k_out: int | None = None) -> np.ndarray:
    """Spectrum of the rate dx/dt of a rotor-frame signal that does not repeat within the computed period, ``x`` =
    (N positions over one electrical period, …), for a 1 Hz fundamental.

    The field of the whole machine repeats every period (one pole pair on, the rotor looks the same), so a rotor
    point continues after one period with the history of the point one pole pair further on: over a full
    revolution every element runs through the periods of its counterparts. Losses quadratic in the rate (eddy
    currents) summed over all elements therefore follow from the rate inside the computed period alone – without
    the jump between its end and its start, which a Fourier series of x itself would turn into spurious high
    harmonics. The rate (forward differences over the N − 1 steps inside the period) is Fourier-decomposed: row 0
    holds its mean (the drift, content below the fundamental), rows k ≥ 1 its peak amplitudes; ``k_out`` rows
    (zero padded). mean(rate²) = Σ_k w_k·|R_k|² with :func:`rate_weights`."""
    n = x.shape[0]
    d = np.diff(np.asarray(x, dtype=float), axis=0) * n  # Δt = 1/n s at 1 Hz
    nd = d.shape[0]
    spec = np.fft.rfft(d, axis=0) * (2.0 / nd)
    spec[0] *= 0.5  # the mean is not doubled
    if nd % 2 == 0:
        spec[-1] *= 0.5  # nor the Nyquist bin
    k_out = len(spec) if k_out is None else k_out
    out = np.zeros((k_out,) + spec.shape[1:], dtype=complex)
    out[:min(k_out, len(spec))] = spec[:k_out]
    return out


def rate_weights(n_harm: int) -> np.ndarray:
    """Weights of the :func:`window_rate_spectrum` rows: 1 for the mean, ½ for the peak amplitudes."""
    w = np.full(n_harm, 0.5)
    w[0] = 1.0
    return w


def rate_spectrum(a: np.ndarray, periodic: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(spectrum, weights)`` of A_z (N positions × M elements): Σ_k w_k·|spectrum_k|² is the time average of
    (∂A/∂t)² at a 1 Hz fundamental, and the spectrum is linear in A (segment means and width modes are taken per
    row). Periodic: the Fourier coefficients Â_n of A with w_n = (2πn)²/2. Not periodic (rotor field of a machine
    with fractional Q/p): the rate spectrum of :func:`window_rate_spectrum`."""
    if periodic:
        spec = potential_spectrum(a)
        return spec, harmonic_weight(len(spec))
    spec = window_rate_spectrum(a)
    return spec, rate_weights(len(spec))


def potential_spectrum(a: np.ndarray) -> np.ndarray:
    """Peak amplitudes Â_n (complex) per harmonic and element from ``a`` = (N positions over one electrical period,
    M elements); row n = harmonic order n (row 0, the mean, is 0)."""
    n = a.shape[0]
    spec = np.fft.rfft(np.asarray(a, dtype=float), axis=0) * (2.0 / n)
    spec[0] = 0.0
    if n % 2 == 0:
        spec[-1] *= 0.5  # Nyquist bin is not doubled
    return spec


def _deviation(spec: np.ndarray, seg: np.ndarray, area: np.ndarray, n_seg: int) -> np.ndarray:
    """Â_n minus its area-weighted mean over the element's segment (the net-current-free part)."""
    w = np.bincount(seg, weights=area, minlength=n_seg)
    mean = np.stack([np.bincount(seg, weights=area * spec[k].real, minlength=n_seg)
                     + 1j * np.bincount(seg, weights=area * spec[k].imag, minlength=n_seg) for k in range(len(spec))])
    mean = mean / np.where(w > 0, w, 1.0)[None, :]
    return spec - mean[:, seg]


def harmonic_weight(n_harm: int) -> np.ndarray:
    """(2π·n)²/2 for n = 0 … n_harm−1: time average of (∂A/∂t)² per |Â_n|² at a 1 Hz fundamental."""
    k = np.arange(n_harm, dtype=float)
    return 0.5 * (2 * math.pi * k) ** 2


def mode_factor(r) -> np.ndarray:
    """End correction of the width mode cos(mπ·x/b) of the 2D current in a segment b × l, ``r`` = b/(m·l): ratio of
    the 3D loss (currents closing over the segment ends, thin plate in a field normal to it) to the 2D loss (l → ∞)::

        k_m = (8/π²)·Σ_{n odd} 1/(n²·(1 + n²r²)) = 1 − (2r/π)·tanh(π/(2r))
    """
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 1.0 - 2.0 * r / math.pi * np.tanh(math.pi / (2.0 * r))
    return np.where(r > 0, k, 1.0)


def _mode_split(dev: np.ndarray, seg: np.ndarray, s_loc: np.ndarray, area: np.ndarray, n_seg: int,
                n_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """2D loss of the deviation ``dev`` (K harmonics, M elements) per harmonic and segment, ``Σ A_e·|dev|²``
    (K, n_seg), and its part in the width modes cos(mπ·s), m = 1 … n_modes (K, n_seg, n_modes), from the
    projection on the modes (``s_loc``: position across the segment, 0 … 1). The rest (variation across the
    thickness, finer modes) keeps the 2D value."""
    p2 = np.abs(dev) ** 2 * area[None, :]
    tot = np.stack([np.bincount(seg, weights=row, minlength=n_seg) for row in p2])
    modes = np.zeros((len(dev), n_seg, n_modes))
    cos = np.cos(math.pi * np.outer(s_loc, np.arange(1, n_modes + 1)))  # (M, n_modes)
    order = np.argsort(seg, kind="stable")
    bounds = np.searchsorted(seg[order], np.arange(n_seg + 1))
    for j in range(n_seg):
        sel = order[bounds[j]:bounds[j + 1]]
        if not len(sel):
            continue
        proj = (dev[:, sel] * area[sel]) @ cos[sel]  # (K, n_modes)
        modes[:, j] = 2.0 / area[sel].sum() * np.abs(proj) ** 2
    excess = modes.sum(axis=-1) / np.where(tot > 0, tot, 1.0)  # non-orthogonal sampling: never more than the total
    modes /= np.maximum(excess, 1.0)[..., None]
    return tot, modes


N_MODES = 24  # width modes with their own end correction (finer ones keep the 2D loss)


def magnet_integrals(a: np.ndarray, layout: MagnetLayout, area_m2: np.ndarray, nc_max: int = NC_MAX,
                     n_modes: int = N_MODES, periodic: bool = True) -> np.ndarray:
    """Material-independent 2D loss integrals per piece, segment count and width mode (modelled section, per metre
    of stack, 1 Hz fundamental, σ = 1 S/m)::

        S[p, nc − 1, m] = Σ_n (2πn)²/2 · Σ_{e ∈ p} A_e·|Â_n,e − ⟨Â_n⟩_seg(e)|²  in width mode m      [W/m per (S/m·Hz²)]

    m = 1 … n_modes; m = 0 holds the rest. The sum over m is the 2D loss; the axial segmentation weights each mode
    with its own end correction (:func:`effective_integral`). ``a``: (N positions over one electrical period,
    M magnet elements of ``layout``), ``area_m2``: (M,). ``periodic``: False if the rotor field does not repeat
    within the period (:func:`rotor_periodic`)."""
    spec, wk = rate_spectrum(a * layout.sign[None, :], periodic)
    out = np.zeros((layout.n_pieces, nc_max, n_modes + 1))
    for nc in range(1, nc_max + 1):
        seg, s_loc = layout.segments(nc), layout.local(nc)
        n_seg = layout.n_pieces * nc
        tot, modes = _mode_split(_deviation(spec, seg, area_m2, n_seg), seg, s_loc, area_m2, n_seg, n_modes)
        tot, modes = wk @ tot, np.einsum("k,ksm->sm", wk, modes)  # (n_seg,), (n_seg, n_modes)
        piece = np.arange(n_seg) // nc
        out[:, nc - 1, 0] = np.bincount(piece, weights=tot - modes.sum(axis=1), minlength=layout.n_pieces)
        for m in range(n_modes):
            out[:, nc - 1, m + 1] = np.bincount(piece, weights=modes[:, m], minlength=layout.n_pieces)
    return out


def segment_length_mm(model, data: MagnetLossData) -> float:
    return model.depth_mm / max(int(data.segments_axial), 1)


def mode_factors(widths_mm: np.ndarray, model, data: MagnetLossData, n_modes: int = N_MODES) -> np.ndarray:
    """(P, n_modes + 1) end corrections of every piece: 1 for the rest, k_m(b/(m·l)) for the width modes, with the
    segment width b = width/N_c and length l = L/N_ax."""
    l = segment_length_mm(model, data)
    m = np.arange(1, n_modes + 1, dtype=float)
    b = np.asarray(widths_mm, dtype=float)[:, None] / data.nc
    return np.concatenate([np.ones((len(b), 1)), mode_factor(b / (m[None, :] * l))], axis=1)


def effective_integral(s: np.ndarray, widths_mm: np.ndarray, model, data: MagnetLossData) -> np.ndarray:
    """Loss integral of the whole machine for the chosen segmentation: P = σ·f_1²·S_eff [W]. ``s``: (…, P, NC_MAX,
    modes) from :func:`magnet_integrals` (modelled section, per metre)."""
    k = mode_factors(widths_mm, model, data, s.shape[-1] - 1)
    depth = model.depth_mm * 1e-3
    return (s[..., data.nc - 1, :] * k).sum(axis=(-1, -2)) * depth * model.symmetry.repeats


# ---------------------------------------------------------------------------------------------- result
@dataclass
class MagnetLossResult:
    speed_rpm: float
    frequency_hz: float  # electrical fundamental
    total: float  # [W] whole machine
    total_2d: float  # [W] without the end correction (infinitely long segments)
    per_magnet: np.ndarray  # (P,) [W] one magnet piece of the drawing, whole stack length
    width_mm: np.ndarray  # (P,) piece width
    k_axial: np.ndarray  # (P,) resulting end correction per piece (3D / 2D loss)
    harmonic_orders: np.ndarray  # orders of the electrical fundamental (in the rotor frame); bins, see rotor_period
    harmonic_losses: np.ndarray  # [W] whole machine per order
    density: np.ndarray  # [W/m³] per mesh element (NaN outside the magnets), modelled section
    volume_m3: float  # magnet volume of the whole machine
    magnets: int  # magnet pieces in the whole machine
    data: MagnetLossData
    segment_length_mm: float
    dominant_order: float = 0  # order of the strongest harmonic (× f₁; a fraction if Q/p is not whole)
    skin_depth_mm: float = math.nan  # at the dominant harmonic
    # width of the eddy-current loops of the dominant harmonic: segment width / mean width mode [mm]
    current_scale_mm: float = math.nan
    warnings: list[str] = field(default_factory=list)
    # electrical periods after which the rotor-frame field repeats (:func:`rotor_period`): 1 – the spectrum holds the
    # harmonic orders; > 1 (fractional Q/p) – window bins of one period (bin 0: the rate's mean), the lines lie
    # between them
    rotor_period: int = 1

    @property
    def segment_width_mm(self) -> np.ndarray:
        return self.width_mm / self.data.nc

    @property
    def mean_density(self) -> float:
        """Loss per magnet volume [W/m³]."""
        return self.total / self.volume_m3 if self.volume_m3 > 0 else math.nan


def magnet_losses(sw, data: MagnetLossData) -> MagnetLossResult | None:
    """Magnet eddy-current losses of a full-period rotation at its speed (None without magnets)."""
    if sw.span_el < 359:
        raise ValueError("Magnet losses need a rotation over a full electrical period.")
    base = sw.base
    layout = magnet_layout(sw.model, base.element_groups, base.element_centroids)
    if layout is None:
        return None
    return piece_losses(sw, data, layout, MagnetLossResult)


def piece_losses(sw, data: MagnetLossData, layout: MagnetLayout, result=MagnetLossResult, noun: str = "magnet"):
    """Eddy-current losses of the insulated pieces of ``layout`` (magnets, slot wedges) over a full-period rotation:
    ``result`` (a :class:`MagnetLossResult` class)."""
    m, base = sw.model, sw.base
    if not sw.a_steps or any(a is None for a in sw.a_steps):
        raise ValueError("The vector potential A_z is missing in these results (FEMM without mo_getalla) "
                         "– run the rotation again.")
    a = np.stack([np.asarray(s)[layout.elements] for s in sw.a_steps]).astype(float)  # (N, M)
    area = base.element_areas[layout.elements] * 1e-6  # [m²]
    f1 = sw.speed_rpm / 60.0 * m.pole_pairs
    nc = data.nc
    n_seg = layout.n_pieces * nc
    periodic = rotor_periodic(m)
    spec, w_rate = rate_spectrum(a * layout.sign[None, :], periodic)
    seg = layout.segments(nc)
    dev = _deviation(spec, seg, area, n_seg)
    tot, modes = _mode_split(dev, seg, layout.local(nc), area, n_seg, N_MODES)  # (K, n_seg), (K, n_seg, modes)
    k = mode_factors(layout.width_mm, m, data)[np.arange(n_seg) // nc, 1:]  # (n_seg, modes)
    tot_3d = tot - ((1.0 - k)[None] * modes).sum(axis=-1)
    ratio = np.divide(tot_3d, tot, out=np.ones_like(tot), where=tot > 0)  # (K, n_seg): 3D / 2D
    wk = w_rate * f1**2 * data.sigma  # W/m³ per |Â|²
    p_harm_el = wk[:, None] * np.abs(dev) ** 2 * ratio[:, seg]  # (K, M) [W/m³], 2D distribution scaled per segment
    dens_el = p_harm_el.sum(axis=0)
    depth, reps = m.depth_mm * 1e-3, m.symmetry.repeats
    per_piece = np.bincount(layout.piece, weights=dens_el * area, minlength=layout.n_pieces) * depth  # [W]
    per_piece_2d = np.bincount(np.arange(n_seg) // nc, weights=wk @ tot, minlength=layout.n_pieces) * depth
    harm = (p_harm_el * area[None, :]).sum(axis=1) * depth * reps
    density = np.full(len(base.element_groups), np.nan)
    density[layout.elements] = dens_el
    res = result(
        speed_rpm=sw.speed_rpm, frequency_hz=f1, total=float(per_piece.sum() * reps),
        total_2d=float(per_piece_2d.sum() * reps), per_magnet=per_piece, width_mm=layout.width_mm,
        k_axial=np.divide(per_piece, per_piece_2d, out=np.ones_like(per_piece), where=per_piece_2d > 0),
        harmonic_orders=np.arange(len(harm)), harmonic_losses=harm, density=density,
        volume_m3=float(area.sum() * depth * reps), magnets=layout.n_pieces * reps, data=data,
        segment_length_mm=segment_length_mm(m, data), rotor_period=rotor_period(m))
    if harm.sum() > 0:  # loop width of the dominant harmonic: the segment width over its mean width mode
        p_m = modes[int(np.argmax(harm))].sum(axis=0)
        m_mean = (np.arange(1, len(p_m) + 1) * p_m).sum() / p_m.sum() if p_m.sum() > 0 else 1.0
        res.current_scale_mm = float(res.segment_width_mm.max() / max(m_mean, 1.0))
    dominant = None if periodic else dominant_window_order(a * layout.sign[None, :], seg, area, n_seg, rotor_period(m))
    res.warnings = magnet_warnings(res, len(a), m, noun, dominant)
    return res


def skin_depth_mm(f_hz: float, data: MagnetLossData) -> float:
    if f_hz <= 0 or data.conductivity_ms_m <= 0:
        return math.inf
    return 1e3 * math.sqrt(1.0 / (math.pi * f_hz * MU0 * data.mu_r * data.conductivity_ms_m * 1e6))


def magnet_warnings(res: MagnetLossResult, positions: int, model, noun: str = "magnet",
                    dominant: float | None = None) -> list[str]:
    """Notes on the result; sets ``dominant_order`` (``dominant``: the order of the strongest line if the rotor field
    does not repeat within the period – :func:`dominant_window_order` – else the strongest bin) and the skin depth
    there."""
    out = []
    if res.total > 0 and len(res.harmonic_losses) > 1:
        k = int(np.argmax(res.harmonic_losses))
        res.dominant_order = k if dominant is None or dominant <= 0 else round(float(dominant), 6)
        res.skin_depth_mm = skin_depth_mm(res.dominant_order * res.frequency_hz, res.data)
        k = res.dominant_order
        b = res.current_scale_mm
        if b > res.skin_depth_mm:
            out.append(f"The eddy-current loops ({b:.1f} mm wide) exceed the skin depth δ = {res.skin_depth_mm:.1f} mm "
                       f"of the dominant harmonic (order {k:g}, {k * res.frequency_hz:.0f} Hz): the eddy currents weaken "
                       "the field there, which this resistance-limited model neglects – the magnet loss is "
                       "overestimated." + (" More segments across the width reduce the error." if noun == "magnet"
                                           else ""))
        top = len(res.harmonic_losses) - 1
        if res.harmonic_losses[-3:].sum() > 0.1 * res.total:
            out.append(f"More than 10 % of the magnet loss lies in the highest resolved harmonics (up to order {top}):"
                       " more rotor positions per period are needed.")
    slots_per_pp = model.slots / max(model.pole_pairs, 1)
    period = rotor_period(model)
    if period > 1 and res.total > 0:
        out.append(f"Q/p = {slots_per_pp:g} is not a whole number: the field in the rotor frame repeats only every "
                   f"{period} periods, its harmonics are multiples of f₁/{period}. One computed period resolves them "
                   "in bins of f₁ only: a line between two orders (e.g. the slot harmonic at "
                   f"{slots_per_pp:g}·f₁) is split over the neighbouring bins, bin 0 holds the content below ½·f₁ and "
                   f"the leakage. The total {noun} loss is exact; the dominant order "
                   f"({res.dominant_order:g}, {res.dominant_order * res.frequency_hz:.0f} Hz) is the peak of the "
                   "spectrum zero-padded to the full repetition.")
    if positions < 4 * slots_per_pp:
        out.append(f"{positions} positions per period resolve the slot harmonics (order ≈ {slots_per_pp:g}·k in the "
                   "rotor frame) only coarsely – the magnet loss reacts strongly to them; ≥ "
                   f"{math.ceil(4 * slots_per_pp)} positions recommended.")
    if noun != "magnet":
        out = [w.replace("magnet loss", f"{noun} loss") for w in out]
    return out
