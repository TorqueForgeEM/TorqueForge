"""Rotor step skew in the FEMM runs (multi-slice).

A rotor skewed in N steps is N axial segments of length L/N, segment k turned by θ_k against the unskewed rotor
(``FemmModel.skew_offsets``). The stator and its currents are the same for every segment, so every magnetostatic
solution of an analysis becomes N solutions: the same stator currents, the rotor turned by θ_k (the 2D slice of
segment k). Every slice is the 2D model with the full stack length, so the machine quantities are the means over
the slices – exact for a step skew within the 2D model (no skew factor, no inter-segment axial flux):

* torque and flux linkages: the mean of the slices at every position (the torque ripple from the mean curve);
* flux maps, current angle sweep: ψ_d, ψ_q (in the frame of the unskewed rotor) and torque averaged per point;
* loss maps: the loss integrals of every slice (from its own fields) averaged – the losses are additive over the
  segments;
* rotations: the slices are kept (``skew_slices``) – the losses are computed per slice and averaged;
* demagnetisation: every slice is a part of the magnets: its positions join those of the check (the worst element
  over all of them counts).

The fields shown (field plots, |B| pictures) are those of the middle slice (k = N // 2) unless another slice is chosen:
every slice keeps its fields (single position: ``skew_statics``; rotations: ``skew_slices``; the field pictures of the
map analyses and of the demagnetisation: ``fields.slices``).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np


def offsets(model) -> tuple[float, ...]:
    """Rotor angles of the skew slices [° mech] (() = unskewed)."""
    return tuple(getattr(model, "skew_offsets", ()) or ())


def reduction(offs, period_deg: float) -> float:
    """Factor by which the step skew with rotor angles ``offs`` [° mech] scales the fundamental of an effect with the
    mechanical period ``period_deg`` (cogging torque: 360°/lcm(Q, 2p); slot harmonics: the slot pitch 360°/Q): the
    mean of the slices' phasors, 1 = not reduced, 0 = cancelled."""
    offs = np.asarray(offs, dtype=float)
    if len(offs) < 2 or period_deg <= 0:
        return 1.0
    return float(abs(np.mean(np.exp(2j * np.pi * offs / period_deg))))


FUNDAMENTAL_WARN = 0.5  # skew factor of the fundamental below which the skew is said to cost much torque


def fundamental_factor(poles: int, offs) -> float:
    """Skew factor of the fundamental (electrical period 720°/2p mech) of the step skew with rotor angles ``offs``
    [° mech]: torque, back EMF and flux linkage of the fundamental scale by it (1 = unskewed)."""
    return reduction(offs, 720.0 / int(poles)) if poles > 0 else 1.0


def skew_warning(slots: int, poles: int, offs) -> str:
    """Warning for a step skew that does not act ("" if it does): the angle between neighbouring slices is a whole
    number of cogging periods 360°/lcm(Q, 2p) (all slices in the same cogging phase) or of slot pitches 360°/Q. With a
    fractional-slot winding a skew by one slot pitch is such a case when N_sk divides lcm(Q, 2p)/Q (12 slots / 10
    poles, N_sk = 5: five cogging periods, the slices 6° = one cogging period apart). Also for a skew that reduces the
    fundamental strongly (about a pole pitch or more: skew factor below :data:`FUNDAMENTAL_WARN`)."""
    offs = tuple(offs or ())
    if len(offs) < 2 or slots <= 0 or poles <= 0:
        return ""
    out = []
    cog, pitch = 360.0 / math.lcm(int(slots), int(poles)), 360.0 / int(slots)
    step = (offs[-1] - offs[0]) / (len(offs) - 1)
    lost = [(name, per) for name, per in (("cogging torque", cog), ("slot harmonics", pitch))
            if reduction(offs, per) > 0.99]
    if lost:
        periods = " and of ".join(f"the {label} {per:g}°" for (_n, per), label in
                                  zip(lost, ["cogging period 360°/lcm(Q, 2p)" if n == "cogging torque" else "slot pitch"
                                             for n, _p in lost], strict=True))
        out.append(f"The skew does not reduce the {' and the '.join(n for n, _p in lost)}: its {len(offs)} slices are "
                   f"{step:g}° apart, a whole multiple of {periods} – every slice sees the same. θ_sk = {cog:g}° (one "
                   f"cogging period) cancels the cogging torque with any number of steps.")
    k1 = fundamental_factor(poles, offs)
    if k1 < FUNDAMENTAL_WARN:
        theta = step * len(offs)  # θ_sk: the slices are θ_sk/N apart
        out.append(f"The skew reduces the fundamental strongly: skew factor k_sk1 = {k1:.3f} (θ_sk = {theta:g}° = "
                   f"{theta / (360.0 / poles):.3g} pole pitches) – torque and back EMF of the fundamental are "
                   f"{100 * k1:.0f} % of the unskewed machine's. A skew of about one slot pitch or one cogging period is "
                   f"usual.")
    return " ".join(out)


def skewed(model, make: Callable, combine: Callable):
    """``(jobs, assemble)`` of ``make()`` for every skew slice: the jobs of slice k with the rotor turned by θ_k (same
    currents), the results assembled per slice and merged by ``combine(list of results)``. Unskewed: ``make()``."""
    offs = offsets(model)
    if len(offs) < 2:
        return make()
    sets = [make() for _ in offs]
    jobs = []
    for off, (js, _asm) in zip(offs, sets, strict=True):
        for j in js:
            j.rotor = float(j.rotor) + off
            j.text = f"{j.text} [skew {off:+.2f}°]"
        jobs += js
    sizes = [len(js) for js, _ in sets]

    def assemble(r, seconds):
        out, k = [], 0
        for (_js, asm), n in zip(sets, sizes, strict=True):
            out.append(asm(r[k:k + n], seconds))
            k += n
        return combine(out)

    return jobs, assemble


def middle(objs: list):
    return objs[len(objs) // 2]


def _derived(obj, key: str) -> bool:
    """``key`` is a computed attribute (property) of ``obj``, e.g. ψ_d0 of a flux map read from its ψ_d array: it
    follows from the averaged fields by itself (the mean of the slices' ψ_d0 is ψ_d0 of the mean map)."""
    return isinstance(getattr(type(obj), key, None), property)


def mean_of(objs: list, keys: tuple[str, ...]):
    """A copy of the middle object with the fields ``keys`` averaged over ``objs`` (arrays element-wise, numbers,
    lists of numbers). Keys that are properties of the object are skipped (derived from the averaged fields)."""
    mid = middle(objs)
    changes = {}
    for key in keys:
        if _derived(mid, key):
            continue
        vals = [getattr(o, key, None) for o in objs]
        if any(v is None for v in vals):
            continue
        if isinstance(vals[0], np.ndarray):
            changes[key] = np.mean(np.stack([np.asarray(v, dtype=float) for v in vals]), axis=0).astype(
                vals[0].dtype if vals[0].dtype.kind in "fc" else float)
        elif isinstance(vals[0], list | tuple):
            changes[key] = [float(x) for x in np.mean(np.asarray(vals, dtype=float), axis=0)]
        elif isinstance(vals[0], int | float):
            changes[key] = float(np.mean(vals))
    if not dataclasses.is_dataclass(mid):
        for k, v in changes.items():
            setattr(mid, k, v)
        return mid
    init = {f.name for f in dataclasses.fields(mid) if f.init}
    out = dataclasses.replace(mid, **{k: v for k, v in changes.items() if k in init})
    for k, v in changes.items():  # plain attributes set after construction (e.g. skew_slices)
        if k not in init:
            setattr(out, k, v)
    return out


def mean_deep(objs: list):
    """The mean of results of the same kind (e.g. the losses of every slice): numbers, float arrays of equal shape
    and dicts of numbers averaged, nested results (dataclasses) likewise; everything else from the middle one."""
    mid = middle(objs)
    if not dataclasses.is_dataclass(mid):
        return mid
    changes = {}
    for f in dataclasses.fields(mid):
        vals = [getattr(o, f.name, None) for o in objs]
        v = vals[len(objs) // 2]
        if any(x is None for x in vals) or any(type(x) is not type(v) for x in vals):
            continue
        if isinstance(v, bool | int | str):
            continue
        if isinstance(v, float):
            changes[f.name] = float(np.mean(vals))
        elif isinstance(v, np.ndarray) and v.dtype.kind in "fc" and all(x.shape == v.shape for x in vals):
            changes[f.name] = np.mean(np.stack(vals), axis=0).astype(v.dtype)
        elif isinstance(v, dict) and all(isinstance(x, int | float) for x in v.values()):
            changes[f.name] = {k: float(np.mean([x.get(k, 0.0) for x in vals])) for k in v}
        elif dataclasses.is_dataclass(v):
            changes[f.name] = mean_deep(vals)
    return dataclasses.replace(mid, **changes)


def combine_static(results: list):
    """Single position: the full result of the middle slice with the mean torque and flux linkages; every slice's own
    solution in ``skew_statics`` (the field views show any slice; on the middle slice's mesh when it is the same)."""
    out = mean_of(results, ("torque_nm", "flux_linkage", "field_flux_linkage"))
    out.info = dict(out.info or {}) | {"skew_slices": len(results), "skew_torques": [r.torque_nm for r in results]}
    mid = middle(results)
    out.skew_statics = [on_mesh_of(r, mid) for r in results]
    return out


def on_mesh_of(res, base):
    """``res`` (a full result) with the mesh arrays of ``base`` when both have exactly the same mesh: a project file
    then stores the mesh once (its arrays are shared by reference)."""
    if res is base or not dataclasses.is_dataclass(res) or not _same_mesh(res, base):
        return res
    names = {f.name for f in dataclasses.fields(res)}
    out = dataclasses.replace(res, **{k: getattr(base, k) for k in _MESH_KEYS if k in names})
    for k, v in vars(res).items():  # plain attributes set after construction
        if k not in names:
            setattr(out, k, v)
    return out


def shifted_fields(fs, offset: float):
    """Field pictures ``fs`` (snapshots.FieldSnapshots) with their rotor angles turned by a slice's ``offset`` [° mech]:
    the points are noted before the jobs of a slice are turned (:func:`skewed`), the fields are those of the turned
    rotor."""
    if fs is None or not offset:
        return fs
    return dataclasses.replace(fs, snapshots=[dataclasses.replace(s, rotor_angle_mech=s.rotor_angle_mech + offset)
                                              for s in fs.snapshots])


def with_slice_fields(out, results: list):
    """``out`` (a combined map result) with the field pictures of every slice (``fields.slices``, each at its own rotor
    angle); ``fields`` itself those of the middle slice."""
    kept = [getattr(r, "fields", None) for r in results]
    model = getattr(out, "model", None) or getattr(getattr(out, "top", None), "model", None)  # (field levels: top)
    offs = offsets(model)
    if getattr(out, "fields", None) is None or any(f is None for f in kept) or len(offs) != len(kept):
        return out
    kept = [shifted_fields(f, o) for f, o in zip(kept, offs, strict=True)]
    out.fields = dataclasses.replace(middle(kept), slices=kept)
    return out


def combine_sweep(results: list):
    """Rotation / open circuit: mean torque, flux linkages (and field flux linkage) at every position; the slices
    themselves for the losses (``skew_slices``, reduced to what the losses read: :func:`loss_slice`)."""
    out = mean_of(results, ("torque", "flux_linkage", "field_flux_linkage"))
    mid = middle(results)
    out.skew_slices = [loss_slice(r, getattr(mid, "base", None)) for r in results]
    return out


# fields of a slice's rotation the losses never read (|B| follows from B; H and J are for the field view, which shows
# the middle slice: the rotation itself)
_VIEW_ONLY = ("b_steps", "h_vec_steps", "j_steps")
# mesh data of a full result the losses read (stator/rotor iron, magnet, sleeve and wedge layouts)
_MESH_KEYS = ("element_groups", "elements", "element_areas", "element_centroids", "nodes_unrotated")


def _same_mesh(a, b) -> bool:
    """``a`` and ``b`` (full results) have exactly the same mesh – the same model solved at other rotor angles (the
    air-gap element turns the rotor, the mesh stays)."""
    if a is b:
        return True
    if getattr(a, "model", None) is not getattr(b, "model", None):
        return False
    for key in _MESH_KEYS:
        x, y = getattr(a, key, None), getattr(b, key, None)
        if (x is None) != (y is None) or (x is not None and not np.array_equal(x, y)):
            return False
    return True


def loss_slice(sweep, base=None):
    """A slice's rotation as kept for the losses after the run (and in the project file): its B and A at every
    position, currents, speed and span; without |B|, H and J per position (only the field view reads them – it shows
    the middle slice), and on the mesh of ``base`` (the middle slice's full result) when it is exactly the same, so the
    mesh, the air-gap field and the first position's fields are stored once. The losses come out exactly the same."""
    if not dataclasses.is_dataclass(sweep):
        return sweep
    names = {f.name for f in dataclasses.fields(sweep)}
    changes = {k: [] for k in _VIEW_ONLY if k in names}
    own = getattr(sweep, "base", None)
    if "base" in names and base is not None and own is not None and _same_mesh(own, base):
        changes["base"] = base
    out = dataclasses.replace(sweep, **changes)
    for k, v in vars(sweep).items():  # plain attributes set after construction (field current, connection, …)
        if k not in names:
            setattr(out, k, v)
    return out


_MAP_KEYS = ("psi_d", "psi_q", "torque", "psi_abc",
             "psi_d_pos", "psi_q_pos", "torque_pos", "psi_f", "psi_f_pos")  # (_pos: at every rotor position of an averaged map)


def combine_map(results: list):
    """Flux maps (Cartesian, polar, or one per field level), current angle sweep: the fluxes and torques averaged."""
    first = results[0]
    if hasattr(first, "maps") and isinstance(first.maps, list):  # FieldFluxMaps: level by level
        levels = [combine_map([r.maps[i] for r in results]) for i in range(len(first.maps))]
        return with_slice_fields(dataclasses.replace(middle(results), maps=levels), results)
    out = mean_of(results, (*_MAP_KEYS, "psi_d0", "psi_q0", "torque0"))
    if getattr(first, "field_levels", None) is not None:  # HESM current angle sweep: its sweeps per field level too
        out.field_levels = combine_map([r.field_levels for r in results])
    return with_slice_fields(out, results)


def combine_lossmap(results: list):
    """Loss maps: fluxes, torques and every loss integral averaged; the ripple from the mean torque curve."""
    out = mean_of(results, ("torque", "psi_d", "psi_q", "integrals", "magnet_integrals", "sleeve_integrals",
                            "wedge_integrals", "torque_steps"))
    edges = [getattr(r, "slot_edge", None) for r in results]
    if all(e is not None for e in edges) and len({e.shape[1:] for e in edges}) == 1:  # every slice's slot field
        out.slot_edge = np.concatenate(edges, axis=0)  # (the AC losses: per slice, then averaged)
    steps = getattr(out, "torque_steps", None)
    if steps is not None:
        out.torque_ripple = np.ptp(steps, axis=-1)
    return with_slice_fields(out, results)


def combine_demag(results: list):
    """One load case of the demagnetisation check: ``(DemagCase, full result)`` per slice. The slices' positions are
    concatenated (H of every magnet element at every position of every slice), fluxes and torque averaged; the full
    result of the first slice (its first position is the first row)."""
    cases = [c for c, _full in results]
    case = mean_of(cases, ("psi_d", "psi_q", "torque"))
    case = dataclasses.replace(case, hpar=np.concatenate([c.hpar for c in cases], axis=0))
    return case, results[0][1]


def rotor_angles(model, rot: np.ndarray) -> np.ndarray:
    """The rotor positions of a skewed check: every position of every slice (slice by slice)."""
    offs = offsets(model)
    if len(offs) < 2:
        return np.asarray(rot, dtype=float)
    return np.concatenate([np.asarray(rot, dtype=float) + off for off in offs])
