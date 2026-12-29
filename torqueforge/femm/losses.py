"""Iron losses from a full-period rotation sweep (Bertotti model, evaluated per harmonic).

For every iron element, B_x(t) and B_y(t) over one electrical period are Fourier-decomposed. Each
harmonic k (frequency f_k = k·f_el, peak amplitude B_k = sqrt(|B_x,k|² + |B_y,k|²)) contributes

    p = k_h·f_k·B_k^α + k_c·(f_k·B_k)² + k_e·(f_k·B_k)^1.5        [W/kg]

* k_c follows from the classical eddy-current formula for a sheet of thickness d and conductivity σ:
  k_c = π²·σ·d² / (6·ρ).
* k_h is fitted so that the model reproduces the specific loss P_ref at B_ref / f_ref (for EN 10106
  grades the grade name gives P_1.5/50: M270-35A = 2.70 W/kg, 0.35 mm).
* k_e (excess losses) is optional; with k_e = 0 the excess part is absorbed in k_h at the reference
  point.
* Database grades with the loss model "coefficients over B" (``bertotti_b``) carry tables k_x(B) fitted to all
  measured points: each term is multiplied by φ_x(B) = k_x(B)/k_x, k_x the coefficient at 1.5 T (``LossMaterial.kb``),
  evaluated at the peak flux density of each harmonic in the steel.

Stator elements see a field that repeats every electrical period. Rotor elements only do so if Q/p
is an integer; otherwise their harmonics follow from the rate dB/dt inside the period
(``magnet_losses.window_rate_spectrum``): exact for the eddy-current part summed over the rotor; the rate
below the fundamental counts as fundamental for the hysteresis and excess parts.

**Time domain** (``IronLossModel``, choice of the Loss Models tab). The same three terms from B(t) itself instead of
its harmonics, for a fundamental of 1 Hz (the field over the electrical angle does not depend on the speed, so the
terms scale with f_1, f_1², f_1^1.5 as above and one sweep still serves every speed):

* eddy current: p_c = k_c·⟨|dB/dt|²⟩/(2π²) – by Parseval the same as the harmonic sum (dB/dt spectral);
* excess: p_e = k_e·⟨|dB/dt|^1.5⟩/C_e, C_e = (2π)^1.5·Γ(1.25)/(√π·Γ(1.75)) ≈ 8.76 (sinusoidal B: k_e·(f·B̂)^1.5);
* hysteresis, per principal axis of the B locus of the element (the field components along the major and minor
  axis of its covariance – independent of the coordinate system; an alternating field has one, a circular rotating
  field two equal ones):

  - ``rainflow``: the reversal points of B(t) are counted into closed loops (rainflow, the period started at its
    maximum); each loop of range ΔB_i costs k_h·(ΔB_i/2)^α: p_h = k_h·f·Σ_i (ΔB_i/2)^α;
  - ``lavers``: the major loop with the minor-loop correction of Lavers et al. (1978),
    p_h = k_h·f·B̂^α·(1 + k_L/B̂·Σ ΔB_i), B̂ half the peak-to-peak range, ΔB_i the peak-to-peak ranges of the minor
    loops (Σ ΔB_i = (total variation − 2·(B_max − B_min))/2 over the period), k_L ≈ 0.6 … 0.7.

  For a sinusoidal B both give k_h·f·B̂^α, so the fits of the laminations apply unchanged. The coefficients over B
  (``bertotti_b``) are taken at the loop amplitude (hysteresis: ΔB_i/2 resp. B̂) and at the peak |B| of the element
  (eddy current, excess). A DC bias of the loops (rotor) is not corrected. Rotor elements of a fractional Q/p: the
  rate from the steps inside the period, the loops of the window with the open ends counted as half loops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .magnet_losses import rotor_periodic, window_rate_spectrum
from .model import ROTOR_IRON_GROUP, STATOR_IRON_GROUP
from .runner import SweepResult

IRON_LOSS_METHODS = (("harmonic", "Harmonic superposition (Bertotti per harmonic)"),
                     ("rainflow", "Time domain – minor loops by rainflow"),
                     ("lavers", "Time domain – Lavers minor-loop correction"))
LAVERS_K = 0.65  # Lavers' factor k_L (0.6 … 0.7)
# ⟨|dB/dt|^1.5⟩ of a 1 Hz sinusoid of unit peak: (2π)^1.5·⟨|cos|^1.5⟩
C_E = (2 * math.pi) ** 1.5 * math.gamma(1.25) / (math.sqrt(math.pi) * math.gamma(1.75))


@dataclass(frozen=True)
class IronLossModel:
    """How the iron losses are evaluated from B(t): ``method`` one of :data:`IRON_LOSS_METHODS`, ``lavers_k`` the
    factor k_L of the Lavers correction."""

    method: str = "harmonic"
    lavers_k: float = LAVERS_K

    def __post_init__(self):
        if self.method not in dict(IRON_LOSS_METHODS):
            raise ValueError(f"Unknown iron-loss method {self.method!r}: one of {', '.join(dict(IRON_LOSS_METHODS))}.")

    @property
    def time_domain(self) -> bool:
        return self.method != "harmonic"

    def describe(self) -> str:
        text = dict(IRON_LOSS_METHODS)[self.method]
        return text + (f", k_L = {self.lavers_k:g}" if self.method == "lavers" else "")


class LossShape(float):
    """Hysteresis exponent α (the float value) of a lamination with coefficients over B, plus what the loss-map
    integrals need besides α: the factors φ_h, φ_c, φ_e over the steel flux density (nodes ``b``) and the stacking
    factor (FEMM's B is the stack average, the steel carries B/k_s), and the iron-loss method (time domain:
    ``method``, ``lavers_k``). A float, so that it travels and prints like α (the loss-map run stores it as its α)."""

    def __new__(cls, alpha: float, b=(), phi_h=(), phi_c=(), phi_e=(), stacking: float = 1.0,
                method: str = "harmonic", lavers_k: float = LAVERS_K):
        obj = super().__new__(cls, alpha)
        obj.b, obj.phi_h, obj.phi_c, obj.phi_e = (tuple(map(float, x)) for x in (b, phi_h, phi_c, phi_e))
        obj.stacking = float(stacking)
        obj.method, obj.lavers_k = str(method), float(lavers_k)
        return obj

    def __reduce__(self):
        return (LossShape, (float(self), self.b, self.phi_h, self.phi_c, self.phi_e, self.stacking,
                            getattr(self, "method", "harmonic"), getattr(self, "lavers_k", LAVERS_K)))

    @property
    def model(self) -> IronLossModel:
        return IronLossModel(getattr(self, "method", "harmonic"), getattr(self, "lavers_k", LAVERS_K))

    def factors(self, b_stack: np.ndarray) -> tuple:
        """(φ_h, φ_c, φ_e) at the stack-average flux density ``b_stack`` (1 without coefficients over B)."""
        if not self.b:
            return (1.0, 1.0, 1.0)
        bs = np.asarray(b_stack, float) / self.stacking
        return tuple(np.interp(bs, self.b, t) for t in (self.phi_h, self.phi_c, self.phi_e))


@dataclass(frozen=True)
class LossMaterial:
    name: str
    thickness_mm: float
    conductivity_ms_m: float  # electrical conductivity [MS/m]
    density: float  # [kg/m³]
    p_ref: float  # specific loss at b_ref / f_ref [W/kg]
    b_ref: float = 1.5  # [T]
    f_ref: float = 50.0  # [Hz]
    alpha: float = 2.0
    k_e: float = 0.0  # excess loss coefficient [W/kg / (T·Hz)^1.5]
    stacking: float = 0.97  # stacking (lamination fill) factor: iron share of the stack
    factor: float = 1.0  # calibration: build factor on all iron losses
    kh_fit: float | None = None  # k_h, k_c fitted to measured P(B, f) (material database); None: from P_ref / σ, d
    kc_fit: float | None = None
    # coefficients over B (material database, loss model bertotti_b): (B nodes [T], φ_h, φ_c, φ_e) – each term is
    # multiplied by φ_x(B) (linear between the nodes, constant outside); None: constant coefficients
    kb: tuple | None = None

    def phi(self, b) -> tuple:
        """(φ_h, φ_c, φ_e) at the flux density ``b`` in the steel (1 without coefficients over B)."""
        if not self.kb:
            return (1.0, 1.0, 1.0)
        grid = np.asarray(self.kb[0], float)
        return tuple(np.interp(b, grid, np.asarray(t, float)) for t in self.kb[1:])

    def components(self, b, f) -> tuple:
        """(hysteresis, eddy current, excess) loss [W/kg] at the peak flux density ``b`` in the steel and the
        frequency ``f`` (arrays broadcast), with the calibration factor."""
        b, f = np.asarray(b, float), np.asarray(f, float)
        ph, pc, pe = self.phi(b)
        return (self.factor * self.k_h * ph * f * b**self.alpha, self.factor * self.k_c * pc * (f * b) ** 2,
                self.factor * self.k_e * pe * (f * b) ** 1.5)

    @property
    def shape(self):
        """What the loss-map integrals need of this lamination: α, or – with coefficients over B – a
        :class:`LossShape` (α plus φ_x(B) and the stacking factor)."""
        return LossShape(self.alpha, *self.kb, self.stacking) if self.kb else self.alpha

    @property
    def k_c(self) -> float:
        """Eddy-current coefficient [W/kg / (T·Hz)²]: fitted, else the classical one from σ and d."""
        if self.kc_fit is not None:
            return self.kc_fit
        d = self.thickness_mm * 1e-3
        return math.pi**2 * self.conductivity_ms_m * 1e6 * d**2 / (6 * self.density)

    @property
    def k_h(self) -> float:
        """Hysteresis coefficient [W/kg / (Hz·T^α)]: fitted, else from the reference loss."""
        if self.kh_fit is not None:
            return self.kh_fit
        return max(self._hysteresis_ref, 0.0) / (self.f_ref * self.b_ref**self.alpha)

    @property
    def _hysteresis_ref(self) -> float:
        """P_ref minus the eddy-current and excess parts at the reference point [W/kg] (own loss data)."""
        fb = self.f_ref * self.b_ref
        return self.p_ref - self.k_c * fb**2 - self.k_e * fb**1.5

    @property
    def reference_missed(self) -> float | None:
        """Own loss data whose P_ref lies below the eddy-current + excess loss alone at B_ref / f_ref (k_h is then 0):
        the loss the model gives there [W/kg]; None if the model reproduces P_ref."""
        if self.kh_fit is not None or self._hysteresis_ref >= 0.0:
            return None
        fb = self.f_ref * self.b_ref
        return self.k_c * fb**2 + self.k_e * fb**1.5

    def specific_loss(self, b: float, f: float) -> float:
        """Loss [W/kg] for a sinusoidal flux density of peak ``b`` at frequency ``f``."""
        p = sum(self.components(b, f))
        return float(p) if np.ndim(p) == 0 else p

    @property
    def scale(self) -> np.ndarray:
        """ρ·k_s·(k_h·k_s^-α, k_c·k_s^-2, k_e·k_s^-1.5): turns the 1-Hz loss integrals of the stack-averaged flux
        density (FEMM) into W (times f₁, f₁², f₁^1.5). The steel carries B/k_s, the iron mass is k_s·ρ·V."""
        k = self.stacking
        return self.factor * self.density * k * np.array([self.k_h * k ** -self.alpha, self.k_c * k ** -2.0,
                                                          self.k_e * k ** -1.5])


@dataclass(frozen=True)
class CoreLoss:
    """Iron-loss data of the stator and the rotor lamination (each from its own steel grade)."""

    stator: LossMaterial
    rotor: LossMaterial
    model: IronLossModel = IronLossModel()  # how the losses are evaluated from B(t)

    @classmethod
    def uniform(cls, mat: LossMaterial, model: IronLossModel | None = None) -> CoreLoss:
        return cls(mat, mat, model or IronLossModel())

    def material(self, region: int) -> LossMaterial:
        """Material of a loss region: 0 stator teeth, 1 stator yoke, 2 rotor."""
        return self.rotor if region == 2 else self.stator

    @property
    def scale(self) -> np.ndarray:
        """(3 regions, 3 components) factors ρ·k_s·(k_h·k_s^-α, k_c·k_s^-2, k_e·k_s^-1.5)."""
        return np.stack([self.material(r).scale for r in range(3)])

    @property
    def alpha(self) -> tuple[float, float]:
        """Hysteresis exponents (stator, rotor) – fixed by the loss-map run; with coefficients over B a
        :class:`LossShape` (α with the B-dependence of the coefficients, also fixed by the run); a time-domain
        method travels with it (a LossShape with ``method``)."""
        model = getattr(self, "model", None) or IronLossModel()
        out = []
        for mat in (self.stator, self.rotor):
            s = mat.shape
            if model.time_domain:
                kb = (s.b, s.phi_h, s.phi_c, s.phi_e) if isinstance(s, LossShape) else ((), (), (), ())
                s = LossShape(float(s), *kb, mat.stacking if isinstance(s, LossShape) else 1.0,
                              model.method, model.lavers_k)
            out.append(s)
        return tuple(out)


# Typical non-oriented electrical steels (EN 10106). P_1.5/50 from the grade name; resistivity and
# density are typical catalogue values.
LOSS_PRESETS: dict[str, LossMaterial] = {
    m.name: m
    for m in (
        LossMaterial("M235-35A", 0.35, 1 / 0.59, 7600, 2.35),
        LossMaterial("M270-35A", 0.35, 1 / 0.52, 7600, 2.70),
        LossMaterial("M330-35A", 0.35, 1 / 0.44, 7650, 3.30),
        LossMaterial("M270-50A", 0.50, 1 / 0.52, 7600, 2.70),
        LossMaterial("M330-50A", 0.50, 1 / 0.44, 7650, 3.30),
        LossMaterial("M400-50A", 0.50, 1 / 0.42, 7700, 4.00),
        LossMaterial("M800-50A", 0.50, 1 / 0.24, 7800, 8.00),
    )
}


@dataclass
class IronLossResult:
    frequency_hz: float  # electrical fundamental
    speed_rpm: float
    regions: dict[str, float]  # stator teeth / stator yoke / rotor [W], full machine
    components: dict[str, float]  # hysteresis / eddy / excess [W], full machine
    masses: dict[str, float]  # [kg], full machine
    density: np.ndarray  # W/kg per mesh element (NaN outside iron), modelled section
    harmonics: int
    warnings: list[str] = field(default_factory=list)
    magnets: object | None = None  # MagnetLossResult (magnet eddy-current losses), None without magnets
    sleeve: object | None = None  # SleeveLossResult (sleeve eddy-current losses), None without sleeve
    wedges: object | None = None  # WedgeLossResult (rotor wedge eddy-current losses), None without / insulating
    copper_stator: float | None = None  # copper losses of the stator winding [W] (None: resistance unknown): DC, plus
    # the AC excess ``copper_ac`` where the AC winding losses ran
    copper_rotor: float | None = None  # DC copper losses of the rotor field winding [W] (None: no field winding)
    copper_ac: float | None = None  # AC excess P_AC − P_DC of the stator winding's active part [W] (None: not computed)
    copper_ac_method: str = ""  # its method (torqueforge_transient.ac_losses.METHODS)
    # the part of ``copper_ac`` from circulating currents (strands of a bundle, parallel paths) [W]; the rest is the
    # eddy current inside the conductors (skin, proximity). None: not split (method C)
    copper_ac_circulating: float | None = None
    method: str = "harmonic"  # the iron-loss method (IRON_LOSS_METHODS)
    # mechanical losses (friction, windage) at the speed [W] (None: off), by source, and their model (femm.friction)
    mechanical: float | None = None
    mechanical_parts: dict[str, float] = field(default_factory=dict)
    mechanical_model: str = ""

    @property
    def total(self) -> float:
        """Iron losses [W] (without the magnets)."""
        return sum(self.regions.values())

    @property
    def magnet_total(self) -> float:
        return 0.0 if getattr(self, "magnets", None) is None else self.magnets.total

    @property
    def sleeve_total(self) -> float:
        return 0.0 if getattr(self, "sleeve", None) is None else self.sleeve.total

    @property
    def wedge_total(self) -> float:
        return 0.0 if getattr(self, "wedges", None) is None else self.wedges.total

    @property
    def copper_total(self) -> float:
        """Stator plus rotor (field winding) copper losses [W]."""
        return sum(getattr(self, k, None) or 0.0 for k in ("copper_stator", "copper_rotor"))


LOSS_REGIONS = ("Stator teeth", "Stator yoke", "Rotor")
LOSS_COMPONENTS = ("Hysteresis", "Eddy current", "Excess")


def harmonic_amplitudes(b: np.ndarray, periodic: bool = True) -> np.ndarray:
    """Peak amplitude per harmonic and element, sqrt(|B_x,k|² + |B_y,k|²), from ``b`` = (N positions
    over one electrical period, M elements, 2). Row k = harmonic order k (row 0, the DC part, is 0).
    ``periodic`` False (rotor field of a machine with fractional Q/p): from the rate dB/dt inside the period,
    B_k = |Ḃ_k|/(2πk); its mean (the drift) is added to the fundamental with the same mean square rate."""
    n = b.shape[0]
    if not periodic:
        k_out = n // 2 + 1
        rate = window_rate_spectrum(b, k_out)  # (K, M, 2)
        mag2 = np.abs(rate[..., 0]) ** 2 + np.abs(rate[..., 1]) ** 2
        k = np.arange(k_out, dtype=float).reshape((-1,) + (1,) * (mag2.ndim - 1))
        out2 = np.divide(mag2, (2 * math.pi * k) ** 2, out=np.zeros_like(mag2), where=k > 0)
        out2[1] += 2.0 * mag2[0] / (2 * math.pi) ** 2  # mean rate² = (2π)²·B_1²/2
        return np.sqrt(out2)
    spec = np.fft.rfft(b, axis=0) * (2.0 / n)  # peak amplitudes
    spec[0] = 0.0  # DC: no loss
    if n % 2 == 0:
        spec[-1] *= 0.5  # Nyquist bin is not doubled
    return np.sqrt(np.abs(spec[..., 0]) ** 2 + np.abs(spec[..., 1]) ** 2)


def iron_amplitudes(b: np.ndarray, rotor: np.ndarray, periodic_rotor: bool = True) -> np.ndarray:
    """:func:`harmonic_amplitudes` of iron elements ``b`` (N, M, 2); the rotor elements (mask ``rotor``) from the
    rate if their field does not repeat within the period."""
    bk = harmonic_amplitudes(b)
    if not periodic_rotor and rotor.any():
        bk[:, rotor] = harmonic_amplitudes(b[:, rotor], periodic=False)
    return bk


def iron_regions(model, groups: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(iron mask over all elements, region index 0/1/2 = teeth/yoke/rotor per iron element)``."""
    stator, rotor = groups == STATOR_IRON_GROUP, groups == ROTOR_IRON_GROUP
    iron = stator | rotor
    r = np.hypot(centroids[iron, 0], centroids[iron, 1])
    region = np.where(rotor[iron], 2, np.where(in_yoke_band(model, r), 1, 0))
    return iron, region


def in_yoke_band(model, r: np.ndarray) -> np.ndarray:
    """Stator radii in the yoke (between the slot bottoms; the rest of the stator iron are teeth)."""
    lo, hi = getattr(model, "yoke_band", (model.r_yoke_inner, np.inf))
    return (r >= lo) & (r <= hi)


def _rate(b: np.ndarray, periodic: bool) -> np.ndarray:
    """dB/dt (1 Hz fundamental) of ``b`` = (N positions over the period, …): spectral at the positions for a periodic
    signal (exact for the band-limited field; the Nyquist line has no rate), forward differences inside the period
    otherwise (as :func:`magnet_losses.window_rate_spectrum`)."""
    n = b.shape[0]
    if not periodic:
        return np.diff(b, axis=0) * n
    spec = np.fft.rfft(b, axis=0)
    k = np.arange(spec.shape[0], dtype=float).reshape((-1,) + (1,) * (b.ndim - 1))
    spec = spec * (2j * math.pi * k)
    if n % 2 == 0:
        spec[-1] = 0.0
    return np.fft.irfft(spec, n=n, axis=0)


def principal_axes(b: np.ndarray) -> np.ndarray:
    """``b`` = (N, M, 2) expressed along the principal axes of each element's B locus (major axis first): the
    eigenvectors of the covariance of (B_x, B_y) over the period – the hysteresis of a field does not depend on the
    coordinate system the model happens to use."""
    d = b - b.mean(axis=0)
    sxx, syy, sxy = (d[..., 0] ** 2).mean(axis=0), (d[..., 1] ** 2).mean(axis=0), (d[..., 0] * d[..., 1]).mean(axis=0)
    th = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    c, s = np.cos(th), np.sin(th)
    return np.stack([b[..., 0] * c + b[..., 1] * s, -b[..., 0] * s + b[..., 1] * c], axis=-1)


def rainflow_sum(x: np.ndarray, weight, periodic: bool = True) -> np.ndarray:
    """Σ over the closed loops of ``x`` = (N positions, M signals) of ``weight(range, columns)`` (rainflow counting,
    ASTM E1049 three-point rule, all signals in lockstep). Periodic: the period is started at its maximum and closed
    with it, so every loop closes; otherwise the loops left open at the ends count as half loops."""
    x = np.asarray(x, dtype=float)
    n, m = x.shape
    if periodic:
        start = np.argmax(x, axis=0)
        idx = (start[None, :] + np.arange(n + 1)[:, None]) % n
        x = np.take_along_axis(x, idx, axis=0)
    rows = np.arange(m)
    stack = np.empty((m, x.shape[0] + 1))
    cnt = np.zeros(m, dtype=int)
    acc = np.zeros(m)
    least = 3 if periodic else 4  # (open history: a loop with the first point stays in the residue)
    for t in range(x.shape[0]):
        xt = x[t]
        last = stack[rows, np.maximum(cnt - 1, 0)]
        prev = stack[rows, np.maximum(cnt - 2, 0)]
        merge = ((cnt >= 2) & ((xt - last) * (last - prev) >= 0.0)) | ((cnt == 1) & (xt == last))
        stack[merge, cnt[merge] - 1] = xt[merge]  # still the same direction: not a reversal point
        push = ~merge
        stack[push, cnt[push]] = xt[push]
        cnt[push] += 1
        while True:
            cand = np.nonzero(cnt >= least)[0]
            if not len(cand):
                break
            c = cnt[cand]
            a, bb, cc = stack[cand, c - 3], stack[cand, c - 2], stack[cand, c - 1]
            hit = np.abs(cc - bb) >= np.abs(bb - a)
            if not hit.any():
                break
            i = cand[hit]
            acc[i] += weight(np.abs(bb - a)[hit], i)
            stack[i, cnt[i] - 3] = cc[hit]
            cnt[i] -= 2
    # the residue: half loops (a closed period leaves only its start)
    for j in range(int(cnt.max()) - 1):
        sel = np.nonzero(cnt > j + 1)[0]
        acc[sel] += 0.5 * weight(np.abs(stack[sel, j + 1] - stack[sel, j]), sel)
    return acc


def time_domain_terms(b: np.ndarray, alpha: float, phi, model: IronLossModel,
                      periodic: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-domain loss terms (hysteresis, eddy current, excess) per element for a 1 Hz fundamental, from ``b`` =
    (N positions over one period, M elements, 2): Σ (ΔB/2)^α resp. B̂^α·(1 + k_L/B̂·ΣΔB) over the principal axes,
    ⟨|dB/dt|²⟩/(2π²), ⟨|dB/dt|^1.5⟩/C_e – each with φ_x of ``phi(b)`` (→ (φ_h, φ_c, φ_e), coefficients over B).
    A sinusoidal B of peak B̂ gives (B̂^α, B̂², B̂^1.5): the terms of the harmonic model."""
    b = np.asarray(b, dtype=float)
    speed = np.linalg.norm(_rate(b, periodic), axis=-1)  # |dB/dt|
    peak = np.linalg.norm(b, axis=-1).max(axis=0)
    _ph, pc, pe = phi(peak)
    s_c = (speed**2).mean(axis=0) / (2 * math.pi**2) * pc
    s_e = (speed**1.5).mean(axis=0) / C_E * pe
    s_h = np.zeros(b.shape[1])
    axes = principal_axes(b)
    for ax in range(2):
        x = axes[..., ax]
        if model.method == "lavers":
            closed = np.concatenate([x, x[:1]]) if periodic else x
            total_var = np.abs(np.diff(closed, axis=0)).sum(axis=0)
            pp = x.max(axis=0) - x.min(axis=0)
            amp = 0.5 * pp
            minor = np.maximum(0.5 * (total_var - 2.0 * pp), 0.0)
            ok = amp > 0
            corr = np.where(ok, 1.0 + model.lavers_k * np.divide(minor, amp, out=np.zeros_like(amp), where=ok), 0.0)
            s_h += amp**alpha * phi(amp)[0] * corr
        else:
            s_h += rainflow_sum(x, lambda r, _i: (0.5 * r) ** alpha * phi(0.5 * r)[0], periodic)
    return s_h, s_c, s_e


def loss_integrals(b_iron: np.ndarray, volumes_m3: np.ndarray, region: np.ndarray, alpha,
                   periodic_rotor: bool = True) -> np.ndarray:
    """Material-independent loss integrals (3 regions × 3 components) for a fundamental of 1 Hz:

        S_h = Σ V·Σ_k k·B_k^α,   S_c = Σ V·Σ_k (k·B_k)²,   S_e = Σ V·Σ_k (k·B_k)^1.5      [m³ · …]

    With density ρ, stacking factor k_s and the electrical frequency f_1 the losses are
    P_h = ρ·k_s·k_h·k_s^-α·f_1·S_h, P_c = ρ·k_s·k_c·k_s^-2·f_1²·S_c, P_e = ρ·k_s·k_e·k_s^-1.5·f_1^1.5·S_e (B is the
    stack average of FEMM, the steel carries B/k_s; see ``LossMaterial.scale``): the field of a
    magnetostatic sweep does not depend on the speed, so one sweep serves every speed.
    ``alpha``: one hysteresis exponent, or (stator, rotor) for the two laminations. ``periodic_rotor``: False if
    the rotor field does not repeat within the period (``magnet_losses.rotor_periodic``).
    A lamination with coefficients over B passes a :class:`LossShape` instead of α: each harmonic's term is then
    weighted with φ_x at its flux density, S_h = Σ V·Σ_k k·B_k^α·φ_h(B_k/k_s) etc. (the material's k_x at 1.5 T stay
    outside, in ``LossMaterial.scale``).
    """
    a_st, a_rot = (alpha, alpha) if np.isscalar(alpha) else alpha
    time = [a for a in (a_st, a_rot) if getattr(a, "method", "harmonic") != "harmonic"]
    bk = None if len(time) == 2 else iron_amplitudes(b_iron, region == 2, periodic_rotor)  # (K, M)
    k = None if bk is None else np.arange(bk.shape[0], dtype=float)[:, None]
    per_el = np.zeros((3, len(region)))  # (3 components, M)
    for a, sel, periodic in ((a_st, region != 2, True), (a_rot, region == 2, periodic_rotor)):
        if not sel.any():
            continue
        if getattr(a, "method", "harmonic") != "harmonic":  # time domain (B stack-averaged, as the scale expects)
            per_el[:, sel] = np.stack(time_domain_terms(b_iron[:, sel], float(a), a.factors, a.model, periodic))
            continue
        b = bk[:, sel]
        ph, pc, pe = a.factors(b) if isinstance(a, LossShape) else (1.0, 1.0, 1.0)
        per_el[:, sel] = np.stack([(k * b ** float(a) * ph).sum(axis=0), ((k * b) ** 2 * pc).sum(axis=0),
                                   ((k * b) ** 1.5 * pe).sum(axis=0)])
    out = np.zeros((3, 3))
    for reg in range(3):
        sel = region == reg
        out[reg] = per_el[:, sel] @ volumes_m3[sel]
    return out


def losses_from_integrals(s: np.ndarray, core: CoreLoss, f1: float) -> np.ndarray:
    """Losses [W] from loss integrals ``s`` (…, 3 regions, 3 components) at electrical frequency ``f1`` [Hz];
    stator teeth and yoke with the stator lamination, the rotor with the rotor lamination."""
    f1 = float(f1)
    return s * core.scale * np.array([f1, f1**2, f1**1.5])


def excess_warnings(core: CoreLoss) -> list[str]:
    """Notes on the loss data of the laminations: without excess-loss coefficient the excess part of the reference
    loss is counted as hysteresis (∝ f instead of f^1.5), so the losses above the reference frequency come out too
    low; own data whose P_ref is below the eddy-current loss alone cannot be reproduced (k_h = 0)."""
    out = []
    for name, m in (("stator", core.stator), ("rotor", core.rotor)):
        p = m.reference_missed
        if p is not None:
            out.append(f"{name.capitalize()} lamination: P_ref = {m.p_ref:g} W/kg at {m.b_ref:g} T / {m.f_ref:g} Hz "
                       f"is below its classical eddy-current (+ excess) loss alone, {p:.3g} W/kg from the sheet "
                       "thickness and conductivity: k_h = 0, and the model gives that higher value. Check thickness, "
                       "conductivity and P_ref (Materials tab).")
    parts = [name for name, m in (("stator", core.stator), ("rotor", core.rotor)) if m.k_e == 0]
    if parts:
        out.append(f"Excess loss coefficient k_e = 0 ({' and '.join(parts)} lamination): the excess part of the "
                   "reference loss is counted as hysteresis (∝ f instead of f^1.5) – iron losses above the reference "
                   "frequency are underestimated. Enter k_e from the data sheet (Materials tab) for high-speed "
                   "operation.")
    return out


def iron_losses(sw: SweepResult, core: CoreLoss | LossMaterial) -> IronLossResult:
    if sw.span_el < 359:
        raise ValueError("Iron losses need a rotation over a full electrical period.")
    m = sw.model
    base = sw.base
    groups = base.element_groups
    stator = groups == STATOR_IRON_GROUP
    rotor = groups == ROTOR_IRON_GROUP
    iron = stator | rotor

    b = np.stack(sw.b_vec_steps)[:, iron, :].astype(float)  # (N, M_iron, 2)
    n = b.shape[0]

    if isinstance(core, LossMaterial):
        core = CoreLoss.uniform(core)
    model = getattr(core, "model", None) or IronLossModel()
    is_rotor = rotor[iron]
    # per element: the coefficients of its own lamination (stator or rotor)
    coef = lambda attr: np.where(is_rotor, getattr(core.rotor, attr), getattr(core.stator, attr))
    f_el = sw.speed_rpm / 60.0 * m.pole_pairs
    p_h, p_c, p_e = (np.zeros(b.shape[1]) for _ in range(3))
    if model.time_domain:
        harmonics = n // 2
        for mat, sel, periodic in ((core.stator, ~is_rotor, True), (core.rotor, is_rotor, rotor_periodic(m))):
            if sel.any():  # B in the steel (B/k_s); the coefficients of the lamination, with its build factor
                s_h, s_c, s_e = time_domain_terms(b[:, sel] / mat.stacking, mat.alpha, mat.phi, model, periodic)
                p_h[sel] = mat.factor * mat.k_h * f_el * s_h
                p_c[sel] = mat.factor * mat.k_c * f_el**2 * s_c
                p_e[sel] = mat.factor * mat.k_e * f_el**1.5 * s_e
    else:
        # FEMM returns the flux density averaged over steel and insulation; the steel itself carries B/k_s
        bk = iron_amplitudes(b, is_rotor, rotor_periodic(m)) / coef("stacking")[None, :]  # (K, M_iron)
        harmonics = bk.shape[0] - 1
        fk = (np.arange(bk.shape[0]) * f_el)[:, None]
        for mat, sel in ((core.stator, ~is_rotor), (core.rotor, is_rotor)):  # each with its own lamination
            if sel.any():  # (with the calibration factor: build factor of the lamination)
                h, c, e = mat.components(bk[:, sel], fk)
                p_h[sel], p_c[sel], p_e[sel] = h.sum(axis=0), c.sum(axis=0), e.sum(axis=0)
    p = p_h + p_c + p_e  # W/kg per iron element

    reps = m.symmetry.repeats
    mass = base.element_areas[iron] * 1e-6 * m.depth_mm * 1e-3 * coef("stacking") * coef("density")  # kg
    r = np.hypot(base.element_centroids[iron, 0], base.element_centroids[iron, 1])
    in_yoke = (~is_rotor) & in_yoke_band(m, r)
    in_teeth = (~is_rotor) & ~in_yoke_band(m, r)

    def total(values, mask=None):
        w = values * mass
        return float(reps * (w[mask].sum() if mask is not None else w.sum()))

    density = np.full(len(groups), np.nan)
    density[iron] = p
    warnings = []
    if not rotor_periodic(m):
        warnings.append(f"Q/p = {m.slots}/{m.pole_pairs} is not an integer: the rotor field does not repeat "
                        f"within one electrical period. The rotor losses follow from the rate dB/dt inside the "
                        f"period – exact for the eddy currents, an estimate for hysteresis and excess losses.")
    need = math.ceil(4 * m.slots / m.pole_pairs)  # 4 positions per slot pitch (slot harmonics, orders Q/p·k)
    if n < need:
        warnings.append(f"Only {n} positions per period: the slot harmonics (order {m.slots / m.pole_pairs:g} in "
                        f"the rotor frame) are under-resolved – at least {need} (4 per slot pitch) are needed; the "
                        f"rotor iron losses come out too small.")
    warnings += excess_warnings(core)
    if model.time_domain:
        warnings.append(f"Iron losses evaluated in the time domain ({model.describe()}).")

    return IronLossResult(
        frequency_hz=f_el,
        speed_rpm=sw.speed_rpm,
        regions={"Stator teeth": total(p, in_teeth), "Stator yoke": total(p, in_yoke),
                 "Rotor": total(p, is_rotor)},
        components={"Hysteresis": total(p_h), "Eddy current": total(p_c), "Excess": total(p_e)},
        masses={"Stator": float(reps * mass[~is_rotor].sum()), "Rotor": float(reps * mass[is_rotor].sum())},
        density=density,
        harmonics=harmonics,
        warnings=warnings,
        method=model.method,
    )
