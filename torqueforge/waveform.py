"""Current waveform of the single operating point: the shape of the phase currents over one electrical period.

The single operating point (single position, rotation, its copper and AC losses) can be fed with other currents than
sinusoids; the maps, the current angle sweep, the demagnetisation check and the simulation model stay sinusoidal (the
d-q description needs that).

Convention: phase A carries ``i_A(φ) = Î·w(φ)`` with φ the electrical phase angle of the current reference – the
angle at which a sinusoid ``cos φ`` would peak, so the current angle γ places every waveform as it places the sinusoid
(a shape symmetric about φ = 0 keeps its fundamental at γ). Phases B and C lag by 120° and 240° (``w(φ − 120°)``,
``w(φ − 240°)``) unless a table gives them their own columns.

Shapes ``w`` (``KINDS``), in per unit of the phase current Î:

* ``sine``: ``cos φ`` (the default).
* ``block``: ±1 over the conduction width β around φ = 0 / 180°, 0 in between (β = 120°: the 120° block current of
  a brushless DC drive; β = 180°: a square wave). At an edge the value is the mean ½ (as the Fourier series).
* ``trapezoid``: ±1 over the flat top β_flat, linear ramps to 0 at ±β/2 (β_flat = 0: a triangle for β = 180°).
* ``harmonics``: ``cos φ + Σ a_n·cos(n·φ + φ_n)`` – the fundamental (1 p.u.) plus harmonics of order n, amplitude a_n
  [p.u. of the fundamental] and phase φ_n [°] (n = 5, 7: the usual inverter harmonics; a multiple of 3 is a zero
  sequence – it does not flow in a star connection without neutral).
* ``table``: points (θ [° el.], i_A [p.u.]) – or (θ, i_A, i_B, i_C) for three phases of their own – over one period,
  linear between the points and periodic (360° wrap).

Î scales ``w`` as it is: for ``block`` / ``trapezoid`` (and a table normalised to 1) it is the peak current, for
``harmonics`` the fundamental amplitude. :meth:`CurrentWaveform.stats` gives peak, rms, fundamental and THD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KINDS = (("sine", "Sinusoidal"), ("block", "Block"), ("trapezoid", "Trapezoidal"),
         ("harmonics", "Sinusoidal + harmonics"), ("table", "Custom table"))
KIND_KEYS = tuple(k for k, _ in KINDS)
# the input keys of the waveform (excitation section; the two tables in ``inputs["waveform_data"]``)
PARAM_KEYS = ("current_waveform", "waveform_conduction", "waveform_flat_top")
DATA_KEYS = ("waveform_table", "waveform_harmonics")
KEYS = PARAM_KEYS + DATA_KEYS
SAMPLES = 3600  # grid of the checks and the Fourier analysis (0.1° el.)
TOL = 1e-9

# ready-made tables (θ [° el.], i_A [p.u.]) of the Custom table editor: starting points to edit
PRESETS: dict[str, tuple[tuple[float, ...], ...]] = {
    "120° block": ((0, 1), (60, 1), (60, 0), (120, 0), (120, -1), (240, -1), (240, 0), (300, 0), (300, 1)),
    "180° square": ((0, 1), (90, 1), (90, -1), (270, -1), (270, 1)),
    "Trapezoid 60°/120°": ((0, 1), (30, 1), (60, 0), (120, 0), (150, -1), (210, -1), (240, 0), (300, 0), (330, 1)),
    "Six-step (quasi-sine)": ((0, 1), (30, 1), (30, 0.5), (90, 0.5), (90, -0.5), (150, -0.5), (150, -1), (210, -1),
                              (210, -0.5), (270, -0.5), (270, 0.5), (330, 0.5), (330, 1)),
}


def _wrap(phi):
    """Angle [°] wrapped to [−180°, 180°)."""
    return (np.asarray(phi, dtype=float) + 180.0) % 360.0 - 180.0


def _trapezoid(phi, conduction: float, flat: float) -> np.ndarray:
    """±1 over ``flat`` around 0° / 180°, linear to 0 at ±``conduction``/2, 0 in between (a step: ½ at the edge)."""
    x = np.abs(_wrap(phi))  # 0 … 180: distance from the positive peak
    sign = np.where(x <= 90.0, 1.0, -1.0)
    d = np.where(x <= 90.0, x, 180.0 - x)  # distance from the nearer peak (0 … 90)
    h_flat, h_cond = flat / 2.0, conduction / 2.0
    if h_cond - h_flat <= TOL:  # a block: the mean at the edge
        y = np.where(d < h_cond - TOL, 1.0, np.where(d <= h_cond + TOL, 0.5, 0.0))
    else:
        y = np.clip((h_cond - d) / (h_cond - h_flat), 0.0, 1.0)
    if h_cond >= 90.0 - TOL:  # conduction 180°: the half waves meet at ±90° – the mean of +y and −y there is 0
        y = np.where(np.abs(d - 90.0) <= TOL, 0.0, y)
    return sign * y


@dataclass(frozen=True)
class CurrentWaveform:
    """The shape of the phase currents of the single operating point (see the module)."""

    kind: str = "sine"
    conduction: float = 120.0  # block / trapezoid: conduction width per half period β [° el.]
    flat_top: float = 60.0  # trapezoid: flat top β_flat [° el.]
    harmonics: tuple[tuple[float, float, float], ...] = ()  # (order n, amplitude a_n [p.u.], phase φ_n [°])
    table: tuple[tuple[float, ...], ...] = ()  # (θ [° el.], i_A [p.u.]) or (θ, i_A, i_B, i_C)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_values(cls, values: dict | None) -> CurrentWaveform:
        """The waveform of an excitation dict (``current_waveform``, ``waveform_conduction``, …, the tables as
        ``waveform_table`` / ``waveform_harmonics``); the sinusoid without them."""
        v = values or {}
        kind = str(v.get("current_waveform") or "sine")
        if kind not in KIND_KEYS:
            raise ValueError(f"Unknown current waveform {kind!r}; one of {', '.join(KIND_KEYS)}.")
        table = tuple(tuple(float(x) for x in row) for row in (v.get("waveform_table") or ()))
        harm = tuple(tuple(float(x) for x in row) for row in (v.get("waveform_harmonics") or ()))
        return cls(kind, float(v.get("waveform_conduction", 120.0) or 0.0), float(v.get("waveform_flat_top", 60.0)
                                                                                    or 0.0), harm, table)

    @property
    def is_sine(self) -> bool:
        """The plain sinusoid (also ``harmonics`` without a harmonic)."""
        return self.kind == "sine" or (self.kind == "harmonics" and not any(a for _, a, _ in self.harmonics))

    def problems(self) -> list[str]:
        """What keeps this waveform from being used (empty: fine)."""
        out = []
        if self.kind in ("block", "trapezoid") and not 0.0 < self.conduction <= 180.0:
            out.append("The conduction width β of the current waveform must be > 0° and ≤ 180° el.")
        if self.kind == "trapezoid" and not 0.0 <= self.flat_top <= self.conduction:
            out.append("The flat top of the trapezoidal current must be between 0° and the conduction width β.")
        if self.kind == "harmonics":
            for row in self.harmonics:
                if len(row) != 3:
                    out.append("Every harmonic needs order, amplitude and phase.")
                    break
                n = row[0]
                if n < 2 or not float(n).is_integer():
                    out.append(f"Harmonic order {n:g}: the orders must be whole numbers ≥ 2.")
        if self.kind == "table":
            rows = self.table
            widths = {len(r) for r in rows}
            if len(rows) < 2:
                out.append("The current table needs at least 2 points (θ, i_A).")
            elif not widths <= {2, 4} or len(widths) > 1:
                out.append("Every row of the current table has 2 columns (θ, i_A) or 4 columns (θ, i_A, i_B, i_C).")
            else:
                th = np.array([r[0] for r in rows])
                if not np.all(np.isfinite(np.array(rows, dtype=float))):
                    out.append("The current table contains invalid numbers.")
                elif np.any(np.diff(th) < 0):
                    out.append("The angles θ of the current table must not decrease.")
                elif th[-1] - th[0] >= 360.0:
                    out.append("The current table spans one electrical period: the last angle must be less than "
                               "360° after the first.")
        return out

    def check(self) -> CurrentWaveform:
        p = self.problems()
        if p:
            raise ValueError(" ".join(p))
        return self

    # ------------------------------------------------------------------ evaluation
    def _shape(self, phi) -> np.ndarray:
        """w(φ) of phase A [p.u.] (generated shapes)."""
        phi = np.asarray(phi, dtype=float)
        if self.kind == "block":
            return _trapezoid(phi, self.conduction, self.conduction)
        if self.kind == "trapezoid":
            return _trapezoid(phi, self.conduction, self.flat_top)
        r = np.radians(phi)
        y = np.cos(r)
        if self.kind == "harmonics":
            for n, a, ph in self.harmonics:
                y = y + a * np.cos(n * r + math.radians(ph))
        return y

    def _table_column(self, phi, col: int) -> np.ndarray:
        """Column ``col`` (1: A, 2: B, 3: C) of the table at φ: linear, periodic. Two points at the same angle make a
        step: the value is the left one before it, the right one after it and their mean on it (as for a block)."""
        th = np.array([r[0] for r in self.table], dtype=float)
        y = np.array([r[col] for r in self.table], dtype=float)
        th0 = th[0]
        th = np.append(th, th0 + 360.0)  # close the period: the first point again at θ_0 + 360
        y = np.append(y, y[0])
        x = (np.asarray(phi, dtype=float) - th0) % 360.0 + th0  # in [θ_0, θ_0 + 360)

        def side(xs, which):
            k = np.clip(np.searchsorted(th, xs, side=which), 1, len(th) - 1)
            t0, t1, y0, y1 = th[k - 1], th[k], y[k - 1], y[k]
            span = t1 - t0
            f = np.where(span > TOL, (xs - t0) / np.where(span > TOL, span, 1.0), 1.0)
            return y0 + f * (y1 - y0)

        right = side(x, "right")  # the limit from the right (th[k-1] <= x < th[k])
        left = side(np.where(x <= th0, x + 360.0, x), "left")  # from the left (th[k-1] < x <= th[k])
        return 0.5 * (left + right)

    def values(self, phi) -> np.ndarray:
        """Phase currents (A, B, C) [p.u. of Î] at the phase angles ``phi`` [° el.]: shape (..., 3)."""
        phi = np.asarray(phi, dtype=float)
        if self.kind == "table":
            if self.table and len(self.table[0]) == 4:
                cols = [self._table_column(phi, c) for c in (1, 2, 3)]
            else:
                cols = [self._table_column(phi - 120.0 * k, 1) for k in range(3)]
        else:
            cols = [self._shape(phi - 120.0 * k) for k in range(3)]
        return np.stack(cols, axis=-1)

    def factors(self, phi: float) -> list[float]:
        """The three phase currents [p.u.] at the phase angle ``phi`` [° el.] (as ``model.phase_current_factors``)."""
        if self.kind == "sine":
            return [math.cos(math.radians(phi - 120.0 * k)) for k in range(3)]
        return [float(x) for x in self.values(float(phi))]

    # ------------------------------------------------------------------ properties of the period
    def _period(self) -> tuple[np.ndarray, np.ndarray]:
        phi = np.arange(SAMPLES) * 360.0 / SAMPLES
        return phi, self.values(phi)

    @property
    def half_wave_symmetric(self) -> bool:
        """i(φ + 180°) = −i(φ) in every phase: half a period of a half-wave symmetric machine suffices."""
        if self.kind in ("sine", "block", "trapezoid"):
            return True
        if self.kind == "harmonics":
            return all(int(n) % 2 for n, a, _ in self.harmonics if a)
        _, v = self._period()
        return bool(np.allclose(np.roll(v, -SAMPLES // 2, axis=0), -v, atol=1e-9))

    @property
    def sixth_symmetric(self) -> bool:
        """i_A(φ + 60°) = −i_B(φ), i_B(φ + 60°) = −i_C(φ), i_C(φ + 60°) = −i_A(φ): one sixth of the period (60° el.)
        determines the rest – as for the sinusoid (``analysis.reconstruct_full_period``)."""
        if self.kind in ("sine", "block", "trapezoid"):
            return True
        _, v = self._period()
        s = np.roll(v, -SAMPLES // 6, axis=0)
        return bool(np.allclose(s, -np.roll(v, -1, axis=1), atol=1e-9))

    def stats(self) -> dict:
        """Per unit of Î: ``peak`` (max |i| of the phases), ``rms`` (of phase A), ``fundamental`` (amplitude of
        the fundamental of phase A), ``fundamental_angle`` (its phase: i_A,1 = a·cos(φ − angle) [°]), ``thd``
        (rms of the harmonics / rms of the fundamental), ``zero_sequence`` (max |i_A + i_B + i_C|)."""
        _, v = self._period()
        a = v[:, 0]
        c = np.fft.rfft(a) / SAMPLES
        fund = 2.0 * abs(c[1])
        rms = float(np.sqrt(np.mean(a**2)))
        rms1 = fund / math.sqrt(2.0)
        harm = math.sqrt(max(rms**2 - rms1**2 - abs(c[0]) ** 2, 0.0))
        return {"peak": float(np.max(np.abs(v))), "rms": rms, "fundamental": float(fund),
                "fundamental_angle": float(-math.degrees(np.angle(c[1]))) if fund > TOL else 0.0,
                "thd": float(harm / rms1) if rms1 > TOL else math.inf, "dc": float(c[0].real),
                "zero_sequence": float(np.max(np.abs(v.sum(axis=1))))}

    def describe(self) -> str:
        """One line: the shape and its parameters."""
        if self.kind == "block":
            return f"block, β = {self.conduction:g}° el."
        if self.kind == "trapezoid":
            return f"trapezoidal, β = {self.conduction:g}°, flat top {self.flat_top:g}° el."
        if self.kind == "harmonics":
            h = ", ".join(f"{a:g}·cos({n:g}φ{ph:+g}°)" for n, a, ph in self.harmonics if a)
            return "sinusoidal" + (f" + {h}" if h else "")
        if self.kind == "table":
            cols = "A, B, C" if self.table and len(self.table[0]) == 4 else "A (B, C shifted by 120°)"
            return f"custom table, {len(self.table)} points, phases {cols}"
        return "sinusoidal"


SINE = CurrentWaveform()


def waveform_of(values: dict | None) -> CurrentWaveform | None:
    """The waveform of an excitation dict, None for the plain sinusoid (nothing changes then)."""
    w = CurrentWaveform.from_values(values)
    return None if w.is_sine else w


def model_half_wave(model, scale: float = 1.0) -> bool:
    """Whether a period of the FEMM model ``model`` fed at ``scale`` of its operating point current follows from its
    first half: the field (``model.half_wave``) and the current waveform of the operating point are half-wave
    symmetric (no stator current: the field alone)."""
    if not bool(model.half_wave):
        return False
    w = waveform_of((model.excitation or {}).get("waveform"))
    return w is None or scale == 0 or w.half_wave_symmetric


def waveform_inputs(inp: dict) -> dict:
    """The waveform entries of the inputs (excitation section + ``inputs["waveform_data"]``) as one dict."""
    exc = inp.get("excitation") or {}
    data = inp.get("waveform_data") or {}
    out = {k: exc[k] for k in PARAM_KEYS if k in exc}
    out["waveform_table"] = [list(r) for r in data.get("table") or ()]
    out["waveform_harmonics"] = [list(r) for r in data.get("harmonics") or ()]
    return out


def read_table(path: str) -> list[list[float]]:
    """A current table from a CSV / text file: 2 columns (θ [° el.], i_A [p.u.]) or 4 (θ, i_A, i_B, i_C); a header
    line, ``;`` / tab / blank separators and a decimal comma (with ``;``) are accepted."""
    rows = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if ";" in s:
                parts = [p.replace(",", ".") for p in s.split(";")]
            else:
                parts = s.replace("\t", ",").replace(" ", ",").split(",")
            parts = [p.strip() for p in parts if p.strip()]
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                if rows:
                    raise ValueError(f"{path}: not a number in line {line.strip()!r}") from None
                continue  # a header
    w = CurrentWaveform("table", table=tuple(tuple(r) for r in rows))
    w.check()
    return [list(r) for r in rows]
