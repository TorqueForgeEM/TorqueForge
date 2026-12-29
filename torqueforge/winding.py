"""Three-phase winding layout and winding factors.

Slots are assigned to phases with the slot star: slot ``s`` has the electrical angle
``s * 360° * p / Q`` and falls into one of six 60° sectors (A+, C-, B+, A-, C+, B-).
Integer-slot full-pitch windings are single layer; everything else is double layer, where each
coil runs from the top layer of slot ``s`` to the bottom layer of slot ``s + y``.

Layer names (one convention for every view): the *top layer* holds the coil sides where the coils start (go
sides), the *bottom layer* their return sides. Where a layer lies in the slot is a matter of the view: the FEMM
model, the cross-section, the stator view and round wires put the two layers side by side (top layer in the
counter-clockwise half, :meth:`WindingLayout.slot_sides`); a hairpin column stacks them radially (top layer at the
slot opening).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

PHASES = 3
PHASE_NAMES = ("A", "B", "C")
# 60° sectors of the slot star in order of increasing electrical angle: (phase index, sign)
_SECTORS = ((0, 1), (2, -1), (1, 1), (0, -1), (2, 1), (1, -1))

# Connection of the three phase windings. All "phase" quantities of the models (current Î, flux linkage,
# induced voltage, resistance) are those of one phase WINDING (strand); the connection relates them to the
# terminals: star – line current = phase current, line voltage = √3·phase voltage; delta – line voltage =
# phase voltage, line current = √3·phase current.
CONNECTIONS = (("star", "Star (Y)"), ("delta", "Delta (Δ)"))


def phase_voltage_limit(u_dc: float, connection: str = "star") -> float:
    """Peak voltage a phase winding can get from an inverter with space vector modulation (linear range):
    the line-to-line peak is U_dc, so star U_dc/√3, delta U_dc."""
    return u_dc if connection == "delta" else u_dc / math.sqrt(3)


def voltage_limit_label(connection: str = "star") -> str:
    return "U_dc" if connection == "delta" else "U_dc/√3"


def line_voltage_factor(connection: str = "star") -> float:
    """Line-to-line voltage / phase-winding voltage (fundamental amplitudes)."""
    return 1.0 if connection == "delta" else math.sqrt(3)


def line_current_factor(connection: str = "star") -> float:
    """Line current / phase-winding current (fundamental amplitudes)."""
    return math.sqrt(3) if connection == "delta" else 1.0


@dataclass(frozen=True)
class Conductor:
    phase: int  # 0 = A, 1 = B, 2 = C
    sign: int  # +1 / -1 (current direction)

    @property
    def label(self) -> str:
        return f"{PHASE_NAMES[self.phase]}{'+' if self.sign > 0 else '-'}"

    @property
    def letter(self) -> str:
        """``A`` for A+, ``a`` for A- (layout-string notation)."""
        name = PHASE_NAMES[self.phase]
        return name if self.sign > 0 else name.lower()


@dataclass(frozen=True)
class WindingLayout:
    slots: int
    poles: int  # 2p
    coil_span: int  # y in slot pitches
    single_layer: bool
    top: tuple[Conductor, ...]  # per slot; the only layer for single-layer windings
    bottom: tuple[Conductor | None, ...]  # per slot; all None for single-layer windings
    coils: tuple[tuple[int, int, int], ...]  # (from slot, to slot, phase), 0-based

    @property
    def q(self) -> float:
        return self.slots / (self.poles * PHASES)

    @property
    def integer_slot(self) -> bool:
        return float(self.q).is_integer()

    @property
    def kind(self) -> str:
        if self.integer_slot:
            return "Integer-slot, single layer" if self.single_layer else "Integer-slot, double layer"
        return "Fractional-slot, double layer"

    @property
    def layout_string(self) -> str:
        """E.g. ``aA|Ab|...``: per slot bottom then top layer, upper case = positive."""
        if self.single_layer:
            return "|".join(c.letter for c in self.top)
        return "|".join(f"{b.letter if b else '-'}{t.letter}" for t, b in zip(self.top, self.bottom, strict=True))

    def slot_sides(self, slot: int) -> tuple[Conductor, Conductor]:
        """(left, right) conductor of a slot in the cross-section (slot turned onto the +y axis). Double
        layer side by side: the top layer (go sides) in the left – counter-clockwise – half, the bottom layer
        (return sides) in the right half."""
        top = self.top[slot % self.slots]
        if self.single_layer:
            return top, top
        return top, self.bottom[slot % self.slots]


def is_balanced(slots: int, poles: int) -> bool:
    """A symmetric three-phase winding exists if Q / gcd(Q, p) is a multiple of 3."""
    return slots > 0 and poles >= 2 and (slots // math.gcd(slots, poles // 2)) % PHASES == 0


def radial_force_order(slots: int, poles: int) -> int:
    """Lowest spatial order r (mode number) of the radial air-gap force waves of a slot/pole combination:
    r = gcd(Q, 2p).

    The radial force density ~ B² holds the orders ν ± μ of every pair of field waves. At no load these are the rotor
    waves (2k+1)·p modulated by the slotting (± m·Q): sums and differences are combinations of 2p and Q, so the
    lowest non-zero order is gcd(Q, 2p). Under load the waves of the stator MMF add; for the symmetric windings of
    :func:`generate_winding` they give no lower order (checked for every balanced combination up to Q = 72, 2p = 40,
    both winding types). r = 1: a rotating unbalanced magnetic pull on the rotor (e.g. 9 slots / 8 poles); r = 2:
    an oval deformation of the stator (low natural frequency, typically the loudest); r ≥ 4 is usually uncritical
    for noise. The force wave of order r pulsates at multiples of 2·f_el (no load) and its stator deformation falls
    roughly with 1/r⁴."""
    return math.gcd(int(slots), int(poles))


def default_coil_span(slots: int, poles: int) -> int:
    return max(1, math.floor(slots / poles))


@lru_cache(maxsize=4096)
def _top_layer(slots: int, poles: int) -> tuple[Conductor, ...]:
    """Phase belt of every slot from its slot-star angle s·p·360°/Q, in integers: a phasor exactly on a belt
    boundary (e.g. 84 slots / 10 poles) must not fall to either side by rounding (unbalanced winding)."""
    p = poles // 2
    out = []
    for s in range(slots):
        m = (s * p) % slots  # angle = m·360°/Q; belt = floor((angle + 30°) / 60°) = floor((12·m + Q) / (2·Q))
        phase, sign = _SECTORS[((12 * m + slots) // (2 * slots)) % 6]
        out.append(Conductor(phase, sign))
    return tuple(out)


def _single_layer(slots: int, poles: int, y: int) -> bool:
    return float(slots / (poles * PHASES)).is_integer() and y == slots / poles


def is_single_layer(slots: int, poles: int, coil_span: int) -> bool:
    """Whether the winding of coil span ``coil_span`` is a single layer one (integer q, full pitch); every other
    span gives a double layer winding – twice the coils per phase, so twice the series turns at the same N_c."""
    return _single_layer(slots, poles, coil_span)


def generate_winding(slots: int, poles: int, coil_span: int | None = None) -> WindingLayout:
    y = coil_span or default_coil_span(slots, poles)
    top = _top_layer(slots, poles)
    single = _single_layer(slots, poles, y)
    if single:
        bottom = (None,) * slots
        coils = tuple((s, (s + y) % slots, c.phase) for s, c in enumerate(top) if c.sign > 0)
    else:
        bot: list[Conductor | None] = [None] * slots
        for s, c in enumerate(top):
            bot[(s + y) % slots] = Conductor(c.phase, -c.sign)
        bottom = tuple(bot)
        coils = tuple((s, (s + y) % slots, c.phase) for s, c in enumerate(top))
    return WindingLayout(slots, poles, y, single, top, bottom, coils)


@lru_cache(maxsize=8192)
def _phase_a_coils(slots: int, poles: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Start slots and signs of the phase-A coils used for the phasor sum."""
    top = _top_layer(slots, poles)
    single = _single_layer(slots, poles, y)
    idx = [s for s, c in enumerate(top) if c.phase == 0 and (not single or c.sign > 0)]
    return np.array(idx, dtype=float), np.array([top[s].sign for s in idx], dtype=float)


def winding_factor(slots: int, poles: int, coil_span: int | None, order: float = 1) -> float:
    """|k_w,nu| of phase A from the sum of its coil EMF phasors, normalised to 2 * N_coils. ``order`` ν is relative
    to the working wave (p pole pairs): ν = n/p for the n-th harmonic around the circumference, so sub- and
    inter-harmonics of fractional-slot windings have non-integer ν."""
    y = coil_span or default_coil_span(slots, poles)
    s, sign = _phase_a_coils(slots, poles, y)
    if len(s) == 0:
        return 0.0
    a = math.pi * poles * order / slots
    e = sign * (np.exp(1j * s * a) - np.exp(1j * (s + y) * a))
    return float(abs(e.sum()) / (2 * len(s)))


def coil_span_options(slots: int, poles: int) -> list[tuple[int, float]]:
    """Useful coil spans (kw1 > 0.05) up to 1.5 pole pitches, best fundamental winding factor first."""
    tau_p = slots / poles
    opts = []
    for y in range(1, math.ceil(tau_p * 1.5) + 1):
        if y >= slots:
            break
        kw = winding_factor(slots, poles, y, 1)
        if kw > 0.05:
            opts.append((y, kw))
    return sorted(opts, key=lambda o: -o[1])


def span_description(slots: int, poles: int, y: int) -> str:
    full = math.floor(slots / poles + 0.5)
    return "full pitch" if y == full else ("short pitch" if y < full else "long pitch")


def harmonic_analysis(slots: int, poles: int, coil_span: int | None, max_order: int = 30, sigma_limit: int = 200):
    """Spectrum ``[(nu, |k_w,nu|), ...]`` of the air-gap MMF waves up to ``max_order`` and the differential leakage
    ``sigma_d = sum_{nu != 1} (k_w,nu / (nu * k_w1))^2`` up to ``sigma_limit``.

    Every wave n = 1, 2, … pole pairs around the circumference is evaluated, ν = n/p relative to the working wave:
    fractional-slot windings have sub-harmonics (ν < 1) and inter-harmonics (non-integer ν) – for 12 slots / 10
    poles ν = 0.2, 1.4, 2.2, … Only waves whose winding factor is non-zero are listed; waves with n/t a multiple of 3
    (t = gcd(Q, p)) cancel in the three-phase MMF and are left out (integer-slot windings: ν = 3, 9, …).
    ``nu`` is an int where it is whole."""
    p = poles // 2
    t = math.gcd(slots, p)
    kw1 = winding_factor(slots, poles, coil_span, 1)
    spectrum, sigma = [], 0.0
    for n in range(1, sigma_limit * p + 1):
        if n % t or (n // t) % 3 == 0:  # no wave of this order / cancelled by the three phases
            continue
        nu = n / p
        kw = winding_factor(slots, poles, coil_span, nu)
        if kw < 1e-9:
            continue
        if nu <= max_order:
            spectrum.append((n // p if n % p == 0 else nu, kw))
        if n != p and kw1 > 0:
            sigma += (kw / (kw1 * nu)) ** 2
    return spectrum, (sigma if kw1 > 0 else math.nan)


def coil_phasors(layout: WindingLayout) -> list[list[complex]]:
    """Fundamental EMF phasor of every coil, grouped by phase and rotated so that the phase-A
    resultant points along +x."""
    a = math.pi * layout.poles / layout.slots
    by_phase: list[list[complex]] = [[] for _ in range(PHASES)]
    for s, c in enumerate(layout.top):
        if layout.single_layer and c.sign < 0:
            continue
        e = c.sign * (np.exp(1j * s * a) - np.exp(1j * (s + layout.coil_span) * a))
        if abs(e) > 0.01:
            by_phase[c.phase].append(complex(e))
    if by_phase[0]:
        rot = np.exp(-1j * np.angle(sum(by_phase[0])))
        by_phase = [[e * rot for e in ph] for ph in by_phase]
    return by_phase


@dataclass(frozen=True)
class Coil:
    start: int  # slot of the go side (0-based)
    end: int  # slot of the return side
    sign: int  # +1: go side carries the positive phase current direction, -1: coil connected reversed

    def phasor(self, layout: WindingLayout) -> complex:
        a = math.pi * layout.poles / layout.slots  # electrical slot angle [rad]
        return complex(self.sign * (np.exp(1j * self.start * a) - np.exp(1j * self.end * a)))


def phase_coils(layout: WindingLayout, phase: int) -> list[Coil]:
    """Coils of one phase in slot order (single layer: Q/6, double layer: Q/3 coils per phase)."""
    out = []
    for s, c in enumerate(layout.top):
        if c.phase != phase or (layout.single_layer and c.sign < 0):
            continue
        out.append(Coil(s, (s + layout.coil_span) % layout.slots, c.sign))
    return out


def phase_branches(layout: WindingLayout, a: int, phase: int = 0) -> list[list[Coil]] | None:
    """The coils of a phase split into ``a`` parallel branches of consecutive coils with identical EMF
    phasors (no circulating currents), or None if that is impossible."""
    coils = phase_coils(layout, phase)
    if a < 1 or len(coils) % a:
        return None
    n = len(coils) // a
    branches = [coils[k * n:(k + 1) * n] for k in range(a)]
    sums = [sum(c.phasor(layout) for c in b) for b in branches]
    ref = abs(sums[0])
    if ref < 1e-9 or any(abs(s - sums[0]) > 1e-6 * max(1.0, ref) for s in sums):
        return None
    return branches


def parallel_path_options(layout: WindingLayout) -> list[int]:
    """Numbers of parallel branches with identical branch EMFs (always contains 1)."""
    n = len(phase_coils(layout, 0))
    return [a for a in range(1, n + 1) if n % a == 0 and phase_branches(layout, a) is not None]


def parallel_paths_problem(layout: WindingLayout, a: int) -> str:
    """Why ``a`` parallel branches do not suit the winding ("" if they do): they cannot share the coils of a phase
    (a does not divide them – no such winding exists), or the branch voltages differ (circulating currents)."""
    n = len(phase_coils(layout, 0))
    options = ", ".join(map(str, parallel_path_options(layout)))
    if a < 1 or n % a:
        return (f"a = {a} parallel branches cannot share the {n} coils of a phase (a must divide them); possible: "
                f"{options}.")
    if phase_branches(layout, a) is None:
        return f"a = {a} gives unequal branch voltages (circulating currents); possible: {options}."
    return ""


def slot_turns(layout: WindingLayout, turns_per_coil: float) -> float:
    """All conductors of one slot N_slot: single layer one coil side (N_c), double layer two (2·N_c)."""
    return turns_per_coil if layout.single_layer else 2 * turns_per_coil


def series_turns(layout: WindingLayout, turns_per_coil: float, a: int = 1) -> dict:
    """Turn counts from the turns per coil N_c: turns per slot, coils per phase and series turns per phase
    N_s = coils per phase · N_c / a = Q·N_slot / (6·a) (the last form the same for single and double layer).

    ``a`` must divide the coils of a phase (ValueError otherwise): there is no winding with a fractional number of
    coils per branch, and nothing is computed with one."""
    coils = len(phase_coils(layout, 0))
    if a < 1 or coils % a:
        raise ValueError(parallel_paths_problem(layout, a))
    return {"turns_per_slot": slot_turns(layout, turns_per_coil), "turns_per_coil": turns_per_coil,
            "coils_per_phase": coils, "coils_per_branch": coils // a, "series_turns": coils * turns_per_coil / a,
            "total_turns": coils * turns_per_coil}


def follow_coil_span(old: tuple[int, int], span: int | None, new: tuple[int, int]) -> tuple[int | None, str]:
    """The coil span after a new combination ``(slots, poles)`` and a note: the best one (None) unless one was chosen –
    a span other than the best one of the former combination – and the new combination has it; a chosen span it does
    not have is replaced by the best one, which the note says."""
    had = [y for y, _ in coil_span_options(*old)] if is_balanced(*old) else []
    if span is None or span not in had or span == had[0]:
        return None, ""
    has = [y for y, _ in coil_span_options(*new)] if is_balanced(*new) else []
    if span in has or not has:
        return (span if has else None), ""
    return None, (f"coil_span = {span} is not possible for {new[0]} slots / {new[1]} poles: the best coil span "
                  f"y = {has[0]} is used")


def divides_coils(layout: WindingLayout, a: int) -> bool:
    """Whether ``a`` parallel branches can share the coils of a phase (a divides them; the branch voltages may still
    differ – see :func:`parallel_paths_problem`)."""
    return a >= 1 and len(phase_coils(layout, 0)) % a == 0


def fit_parallel_paths(layout: WindingLayout, a: int) -> int:
    """The branch count to use for ``a``: ``a`` itself if it divides the coils of a phase, else the largest one of
    :func:`parallel_path_options` below it (a new slot / pole combination: e.g. a = 3 of 54/6 with the 4 coils of a
    12/10 phase gives a = 2)."""
    if divides_coils(layout, a):
        return a
    return max(o for o in parallel_path_options(layout) if o <= max(a, 1))  # (1 always)


@dataclass(frozen=True)
class MatrixCell:
    kind: str  # integer | fractional | concentrated | unbalanced | unselected
    kw: float
    coil_span: int


@lru_cache(maxsize=8192)
def evaluate_cell(slots: int, poles: int, distributed=True, concentrated=True) -> MatrixCell:
    """Best winding (highest kw1) of the allowed winding types for a slot/pole combination: ``concentrated`` –
    tooth coils (coil span 1) for any slot number per pole and phase q; ``distributed`` – coil spans ≥ 2. The kind
    of the result: "concentrated" (span 1), else "integer" or "fractional" by q."""
    if not is_balanced(slots, poles):
        return MatrixCell("unbalanced", 0.0, 0)
    q = slots / (poles * PHASES)
    max_span = min(slots // 2, max(1, math.ceil(slots / poles * 1.5)))
    dist = "integer" if float(q).is_integer() else "fractional"
    spans = [(1, "concentrated")] if concentrated else []
    if distributed:
        spans += [(y, dist) for y in range(2, max_span + 1)]
    best = MatrixCell("unselected", 0.0, 0)
    for y, cat in spans:
        kw = winding_factor(slots, poles, y, 1)
        if kw > best.kw or (kw == best.kw and cat == "concentrated"):
            best = MatrixCell(cat, kw, y)
    return best if best.kw > 0 else MatrixCell("unselected", 0.0, 0)
