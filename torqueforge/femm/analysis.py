"""Post-processing of rotor-position sweeps: dq transform, full-period reconstruction, back-EMF."""

from __future__ import annotations

import math

import numpy as np

from ..winding import WindingLayout


def phase_a_axis_el(winding: WindingLayout) -> float:
    """Electrical angle [deg] of the direction in which positive phase-A flux linkage points.

    From the conductor phasor of phase A: a full-pitch coil with its + side at θ1 links flux
    pointing 90° el. *behind* the phasor of its conductors (FEMM sign convention, checked against
    the PM flux of the default SPMSM).
    """
    p = winding.poles // 2
    s = 0j
    for k in range(winding.slots):
        theta = p * (k + 0.5) * 2 * math.pi / winding.slots
        for c in winding.slot_sides(k):
            if c.phase == 0:
                s += c.sign * np.exp(1j * theta)
    return (math.degrees(np.angle(s)) - 90.0) % 360


def park(abc: np.ndarray, theta_el_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude-invariant Park transform. ``theta`` is the angle of the d-axis measured from the
    phase-A axis (B lags A by 120°)."""
    t = np.radians(theta_el_deg)
    a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
    k = 2 * np.pi / 3
    d = 2 / 3 * (a * np.cos(t) + b * np.cos(t - k) + c * np.cos(t + k))
    q = -2 / 3 * (a * np.sin(t) + b * np.sin(t - k) + c * np.sin(t + k))
    return d, q


def reconstruct_full_period(abc_sixth: np.ndarray) -> np.ndarray:
    """Full electrical period of three-phase quantities from one sixth (60° el.).

    Uses the symmetry of balanced machines with alternating poles: advancing by 60° el. gives
    A(θ+60°) = -B(θ), B(θ+60°) = -C(θ), C(θ+60°) = -A(θ) (verified against a computed full
    period). ``abc_sixth`` holds N samples spaced 60°/N (end point excluded); the result has 6N
    samples spaced equally over 360°.
    """
    a, b, c = abc_sixth[:, 0], abc_sixth[:, 1], abc_sixth[:, 2]
    seg_a = [a, -b, c, -a, b, -c]
    seg_b = [b, -c, a, -b, c, -a]
    seg_c = [c, -a, b, -c, a, -b]
    return np.column_stack([np.concatenate(seg_a), np.concatenate(seg_b), np.concatenate(seg_c)])


def periodic_derivative(y: np.ndarray, step: float) -> np.ndarray:
    """Central difference of a periodic, uniformly sampled signal (along axis 0)."""
    return (np.roll(y, -1, axis=0) - np.roll(y, 1, axis=0)) / (2 * step)


def spectral_derivative(y: np.ndarray, period: float = 2 * math.pi) -> np.ndarray:
    """Derivative of a periodic signal sampled uniformly over exactly one ``period`` (along axis 0): every harmonic
    n of the samples differentiated exactly, ŷ_n → j·n·(2π/period)·ŷ_n. Exact for the trigonometric polynomial
    through the samples (the harmonics they resolve), unlike a finite difference, which scales harmonic n by
    sin(nΔ)/(nΔ). The Nyquist term (even N) is cos(N/2·θ), whose derivative is 0 at the samples."""
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    spec = np.fft.rfft(y, axis=0)
    k = np.arange(spec.shape[0], dtype=float)
    if n % 2 == 0:
        k[-1] = 0.0
    shape = (-1,) + (1,) * (y.ndim - 1)
    return np.fft.irfft(spec * (1j * k * 2 * math.pi / period).reshape(shape), n=n, axis=0)


def back_emf(psi_full: np.ndarray, pole_pairs: int, speed_rpm: float) -> np.ndarray:
    """Phase voltages e = dψ/dt [V] for a full electrical period of flux linkage samples: the exact derivative of
    every harmonic, e_n = n·ω·ψ_n (:func:`spectral_derivative`) – the harmonics, THD and crest of e are those of the
    computed flux linkage."""
    omega_el = speed_rpm / 60 * 2 * math.pi * pole_pairs
    return spectral_derivative(psi_full) * omega_el


def emf_harmonics(y: np.ndarray, max_order: int = 25) -> np.ndarray:
    """Amplitudes of the harmonics 0 … ``max_order`` of a signal sampled over exactly one period."""
    spec = 2 * np.abs(np.fft.rfft(y)) / len(y)
    spec[0] /= 2
    out = np.zeros(max_order + 1)
    n = min(len(spec), max_order + 1)
    out[:n] = spec[:n]
    return out


def harmonic_amplitude(y: np.ndarray, order: int = 1) -> float:
    """Amplitude of the given harmonic of a signal sampled over exactly one period."""
    return float(2 * abs(np.fft.rfft(y)[order]) / len(y))
