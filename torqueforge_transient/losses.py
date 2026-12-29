"""Eddy-current losses of a transient run, in the result classes of TorqueForge's loss models.

The transient solution contains the eddy currents themselves (with their field reaction), so the loss is evaluated
directly: P = ∫ J²/σ dV, averaged over the last (steady-state) period – the **2D value** (``total_2d``; the currents
close at infinity, as in every 2D model).

Separately labelled, the **analytic end correction** of TorqueForge's loss models is applied on top (``total``):
the currents of a magnet segment / wedge close over its ends (width modes, ``magnet_losses.mode_factor``), the
sleeve currents per circumferential order (``sleeve.order_factors``). The correction is taken per harmonic and
segment exactly as in the multistatic model, with the transient current density in place of the resistance-limited
one. Axial magnet segments enter only there (the 2D model cannot have them); the width segmentation is part of the
transient model itself (one zero-net-current constraint per segment).

:func:`install` makes TorqueForge's loss evaluation (``torqueforge.core.losses_of``) use these functions for
transient sweeps, and leaves every other sweep to the original functions.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from torqueforge.femm.magnet_losses import (
    N_MODES,
    MagnetLossResult,
    _mode_split,
    mode_factors,
    segment_length_mm,
    skin_depth_mm,
)
from torqueforge.femm.sleeve import SleeveLossResult, _order_split, order_factors, sleeve_layout

from .machine import KINDS

NOTE_2D = ("Transient FEM: eddy currents with their field reaction, solved at {speed:.0f} rpm. 'Total' adds the "
           "analytic end correction of the axial current return to the 2D value.")


def _is_transient(sw) -> bool:
    return getattr(sw, "transient", None) is not None


def _spectra(tr, sel: np.ndarray, area_m2: np.ndarray):
    """Harmonics of the eddy current density of the conductor elements ``sel`` (indices into the conductor arrays)
    over the last period: (Ĵ (K, M) peak amplitudes, row 0 the mean; exact loss per element and harmonic [W/m])."""
    j = np.asarray(tr.j_cond[:, sel], dtype=float)  # (S, M)
    n = j.shape[0]
    spec = np.fft.rfft(j, axis=0) * (2.0 / n)
    spec[0] *= 0.5
    if n % 2 == 0:
        spec[-1] *= 0.5
    w = np.full(len(spec), 0.5)
    w[0] = 1.0
    sigma = tr.cond_sigma[sel]
    p_h = w[:, None] * np.abs(spec) ** 2 / sigma[None, :] * area_m2[None, :]  # (K, M) [W/m] element-mean current
    exact = tr.p_cond[sel]  # ∫J²/σ over the element (J linear in the element) [W/m]
    tot = p_h.sum(axis=0)
    scale = np.divide(exact, tot, out=np.ones_like(exact), where=tot > 0)
    return spec, p_h * scale[None, :]


def _kind_index(tr, kind: str) -> np.ndarray:
    return np.flatnonzero(tr.cond_kind == KINDS.index(kind))


def _notes(sw, tr, data, sigma_run: float, extra: list[str] | None = None) -> list[str]:
    out = [NOTE_2D.format(speed=sw.speed_rpm)]
    if sw.speed_mismatch:
        out.append(f"The speed was changed to {sw.__dict__['requested_speed_rpm']:.0f} rpm after the transient run – "
                   f"these losses are for {sw.speed_rpm:.0f} rpm. Run the analyses again for the new speed.")
    if data is not None and abs(data.conductivity_ms_m * 1e6 - sigma_run) > 1e-6 * max(sigma_run, 1.0):
        out.append(f"The conductivity was changed to {data.conductivity_ms_m:g} MS/m after the run (solved with "
                   f"{sigma_run / 1e6:g} MS/m) – run the analyses again.")
    if getattr(data, "factor", 1.0) != 1.0:
        out.append(f"Calibration factor {data.factor:g} applied to the transient loss.")
    if not tr.log.converged:
        out.append(f"The steady state was not reached within {tr.log.periods:g} periods (last change "
                   f"{100 * (tr.log.change[-1] if tr.log.change else math.nan):.2f} %).")
    return out + (extra or [])


# ---------------------------------------------------------------------------------------------- magnets / wedges
def _piece_losses(sw, data, kind: str, layout_key: str, result_cls, noun: str):
    tr, m = sw.transient, sw.model
    sel = _kind_index(tr, kind)
    lay = tr.conductor_info.get(layout_key)
    if lay is None or not len(sel):
        return None
    elements = tr.cond_elements[sel]
    if not np.array_equal(elements, lay.elements):
        raise RuntimeError(f"Transient {noun} elements do not match their layout.")
    area = sw.base.element_areas[elements] * 1e-6
    spec, p_h = _spectra(tr, sel, area)
    nc = int(tr.conductor_info.get("magnet_segments", 1)) if kind == "magnets" else 1
    data_run = replace(data, segments_width=nc) if kind == "magnets" else data
    n_seg = lay.n_pieces * nc
    seg = lay.segments(nc)
    tot, modes = _mode_split(spec, seg, lay.local(nc), area, n_seg, N_MODES)
    k = mode_factors(lay.width_mm, m, data_run)[np.arange(n_seg) // nc, 1:]
    tot3 = tot - ((1.0 - k)[None] * modes).sum(axis=-1)
    ratio = np.divide(tot3, tot, out=np.ones_like(tot), where=tot > 0)  # (K, n_seg)
    factor = float(getattr(data, "factor", 1.0))
    depth, reps = m.depth_mm * 1e-3, m.symmetry.repeats
    p3 = p_h * ratio[:, seg] * factor  # (K, M) [W/m]
    p2 = p_h * factor
    per_piece = np.bincount(lay.piece, weights=p3.sum(axis=0), minlength=lay.n_pieces) * depth
    per_piece_2d = np.bincount(lay.piece, weights=p2.sum(axis=0), minlength=lay.n_pieces) * depth
    harm = p3.sum(axis=1) * depth * reps
    density = np.full(len(sw.base.element_groups), np.nan)
    density[elements] = p3.sum(axis=0) / area
    f1 = sw.speed_rpm / 60.0 * m.pole_pairs
    res = result_cls(
        speed_rpm=sw.speed_rpm, frequency_hz=f1, total=float(per_piece.sum() * reps),
        total_2d=float(per_piece_2d.sum() * reps), per_magnet=per_piece, width_mm=lay.width_mm,
        k_axial=np.divide(per_piece, per_piece_2d, out=np.ones_like(per_piece), where=per_piece_2d > 0),
        harmonic_orders=np.arange(len(harm)), harmonic_losses=harm, density=density,
        volume_m3=float(area.sum() * depth * reps), magnets=lay.n_pieces * reps, data=data,
        segment_length_mm=segment_length_mm(m, data))
    extra = []
    if harm.sum() > 0:
        kd = int(np.argmax(harm[1:]) + 1) if len(harm) > 1 else 0
        res.dominant_order = kd
        res.skin_depth_mm = skin_depth_mm(kd * f1, data) if kd else math.inf
        p_m = modes[kd].sum(axis=0)
        m_mean = (np.arange(1, len(p_m) + 1) * p_m).sum() / p_m.sum() if p_m.sum() > 0 else 1.0
        res.current_scale_mm = float((lay.width_mm / nc).max() / max(m_mean, 1.0))
    if kind == "magnets" and data.nc != nc:
        extra.append(f"The magnets were solved with {nc} segment(s) across the width; the Materials tab now has "
                     f"{data.nc} – run the analyses again.")
    res.warnings = _notes(sw, tr, data, float(tr.cond_sigma[sel][0]), extra)
    return res


def magnet_losses(sw, data) -> MagnetLossResult | None:
    """Magnet eddy-current losses of a transient sweep (None without conducting magnets)."""
    return _piece_losses(sw, data, "magnets", "magnet_layout", MagnetLossResult, "magnet")


def wedge_losses(sw, data):
    """Wedge eddy-current losses of a transient sweep (None without conducting wedges)."""
    from torqueforge.femm.wedge import WedgeLossResult

    if data.conductivity_ms_m <= 0:
        return None
    return _piece_losses(sw, data, "wedges", "wedge_layout", WedgeLossResult, "wedge")


# ---------------------------------------------------------------------------------------------- sleeve
def sleeve_losses(sw, data) -> SleeveLossResult | None:
    """Sleeve eddy-current losses of a transient sweep (None without a conducting sleeve)."""
    tr, m, base = sw.transient, sw.model, sw.base
    sel = _kind_index(tr, "sleeve")
    lay = sleeve_layout(m, base.element_groups, base.element_centroids, base.element_areas)
    if lay is None or not len(sel):
        return None
    elements = tr.cond_elements[sel]
    order = np.argsort(elements)
    sel, elements = sel[order], elements[order]
    pos = np.searchsorted(elements, lay.elements)
    if not np.array_equal(elements[np.clip(pos, 0, len(elements) - 1)], lay.elements):
        raise RuntimeError("Transient sleeve elements do not match the sleeve layout.")
    sel = sel[pos]
    area = base.element_areas[lay.elements] * 1e-6
    spec, p_h = _spectra(tr, sel, area)
    factor = float(getattr(data, "factor", 1.0))
    depth, reps = m.depth_mm * 1e-3, m.symmetry.repeats
    tot, parts = _order_split(spec, lay, area)  # (K,), (K, K_ν) in Σ A_e|Ĵ|²
    k = order_factors(lay, depth)
    tot3 = tot - ((1.0 - k)[None, :] * parts).sum(axis=1)
    ratio = np.divide(tot3, tot, out=np.ones_like(tot), where=tot > 0)
    p3 = p_h * ratio[:, None] * factor
    p2 = p_h * factor
    harm = p3.sum(axis=1) * depth * reps
    share = np.divide(parts, tot[:, None], out=np.zeros_like(parts), where=tot[:, None] > 0)
    order_losses = (p2.sum(axis=1)[:, None] * share).sum(axis=0) * depth * reps
    density = np.full(len(base.element_groups), np.nan)
    density[lay.elements] = p3.sum(axis=0) / area
    f1 = sw.speed_rpm / 60.0 * m.pole_pairs
    res = SleeveLossResult(
        speed_rpm=sw.speed_rpm, frequency_hz=f1, total=float(harm.sum()), total_2d=float(p2.sum() * depth * reps),
        harmonic_orders=np.arange(len(harm)), harmonic_losses=harm, order_losses=order_losses, orders=lay.orders,
        density=density, volume_m3=float(area.sum() * depth * reps), thickness_mm=lay.thickness * 1e3,
        radius_mm=lay.radius * 1e3, data=data)
    if harm.sum() > 0 and len(harm) > 1:
        kd = int(np.argmax(harm[1:]) + 1)
        res.dominant_order = kd
        f = kd * f1
        sig = float(tr.cond_sigma[sel][0])
        res.skin_depth_mm = 1e3 * math.sqrt(1.0 / (math.pi * f * 4e-7 * math.pi * sig)) if f > 0 and sig > 0 \
            else math.inf
    res.warnings = _notes(sw, tr, data, float(tr.cond_sigma[sel][0]))
    return res


# ---------------------------------------------------------------------------------------------- other regions
def other_eddy_losses(sw) -> dict[str, float]:
    """Eddy-current losses [W] of the regions TorqueForge has no loss model of: shaft, solid rotor / stator iron
    (2D, mean over the last period)."""
    tr = sw.transient
    return {k: v for k, v in tr.eddy_mean.items() if k in ("shaft", "rotor iron", "stator iron")}


def add_ac_copper(res, sw) -> None:
    """Resolved stator conductors: the stator copper loss of TorqueForge (DC, R_s·Σi², end windings included) plus
    the AC excess of the active part, P_AC − P_DC (2D), of the run's AC-loss method."""
    from .ac_losses import METHOD_NAMES

    ac = getattr(sw.transient, "ac", None)
    if ac is None:
        return
    excess = ac.p_active - ac.p_dc_active
    name = METHOD_NAMES.get(ac.method, ac.method)
    if hasattr(res, "copper_ac"):
        res.copper_ac, res.copper_ac_method = float(excess), ac.method
        circ = float(getattr(ac, "p_circulating", float("nan")))
        res.copper_ac_circulating = circ if circ == circ else None
    if res.copper_stator is not None:
        res.copper_stator += excess
        kac = f" = k_AC {ac.k_ac:.3f} × {ac.p_dc_active:.4g} W DC" if ac.p_dc_active > 0 else " (no current)"
        res.warnings.append(f"Stator copper incl. AC losses ({name}): active part {ac.p_active:.4g} W{kac}, "
                            f"+{excess:.4g} W added to the DC estimate (end windings DC).")
    else:
        res.warnings.append(f"AC losses of the stator conductors ({name}): active part {ac.p_active:.4g} W "
                            f"(k_AC {ac.k_ac:.3f}); not in the totals – the resistance is unknown.")
    res.warnings.extend(ac.notes)


# ---------------------------------------------------------------------------------------------- dispatch
_ORIGINAL: dict = {}


def install() -> None:
    """Route TorqueForge's loss evaluation of transient sweeps to this module (other sweeps unchanged).
    Idempotent; :func:`uninstall` restores the original functions."""
    from torqueforge import core

    if _ORIGINAL:
        return
    for name, fn in (("magnet_losses", magnet_losses), ("sleeve_losses", sleeve_losses),
                     ("wedge_losses", wedge_losses)):
        orig = getattr(core, name)
        _ORIGINAL[name] = orig

        def dispatch(sw, data, _orig=orig, _fn=fn):
            return _fn(sw, data) if _is_transient(sw) else _orig(sw, data)

        dispatch.__wrapped__ = orig
        setattr(core, name, dispatch)
    orig_losses = core.losses_of
    _ORIGINAL["losses_of"] = orig_losses

    def losses_of(study, materials, cu=None):
        res, note = orig_losses(study, materials, cu)
        sw = getattr(study, "rotation", None)
        if res is not None and _is_transient(sw):
            other = other_eddy_losses(sw)
            if other:
                res.warnings.append("Transient FEM, further eddy-current losses (2D, not in the totals above): "
                                    + ", ".join(f"{k} {v:.3g} W" for k, v in other.items()) + ".")
            if any(k in other for k in ("rotor iron", "stator iron")):
                res.warnings.append("Solid iron: its eddy currents are part of the transient solution; the iron "
                                    "loss model of the lamination is evaluated as well – do not add both.")
            add_ac_copper(res, sw)
        return res, note

    losses_of.__wrapped__ = orig_losses
    core.losses_of = losses_of


def uninstall() -> None:
    from torqueforge import core

    for name, fn in _ORIGINAL.items():
        setattr(core, name, fn)
    _ORIGINAL.clear()
