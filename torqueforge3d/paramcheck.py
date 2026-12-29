"""Checks of the parameter dicts of the axial- and transverse-flux machines that the forms of the GUI enforce by
themselves but a script does not: every value of the machine's own parameters (:class:`torqueforge.geometry.catalog.
Param`) of the right kind and within its range, choices spelled exactly; unknown keys (typos) named."""

from __future__ import annotations

import difflib
import math

import numpy as np


def _number(v) -> float | None:
    if isinstance(v, bool | np.bool_):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def param_errors(p: dict, params) -> list[str]:
    """Errors of the values of ``params`` in ``p`` (keys that are missing are not checked)."""
    err = []
    for q in params:
        if q.key not in p:
            continue
        v = p[q.key]
        name = f"{q.key} ({q.label})"
        if q.kind == "choice":
            options = [c for c, _ in q.choices]
            if options and v not in options:
                near = difflib.get_close_matches(str(v).lower(), [str(o).lower() for o in options], n=1)
                hint = f" – did you mean '{options[[str(o).lower() for o in options].index(near[0])]}'?" if near else ""
                err.append(f"{name}: '{v}' is not one of {', '.join(repr(o) for o in options)}{hint}")
            continue
        if q.kind == "bool":
            if not (isinstance(v, bool | np.bool_) or (isinstance(v, int | np.integer) and v in (0, 1))):
                err.append(f"{name}: {v!r} is not True or False.")
            continue
        x = _number(v)
        if x is None:
            err.append(f"{name}: {v!r} is not a finite number.")
            continue
        if q.kind == "int" and x != round(x):
            err.append(f"{name}: {v!r} is not a whole number.")
            continue
        if q.minimum is not None and x < float(q.minimum) - 1e-12:
            err.append(f"{name}: {v:g} is below the minimum {q.minimum:g}.")
        elif q.maximum is not None and x > float(q.maximum) + 1e-12:
            err.append(f"{name}: {v:g} is above the maximum {q.maximum:g}.")
    return err


def grade_errors(p: dict) -> list[str]:
    """Errors of the magnet and lamination grades of ``p`` that the material database does not have."""
    from torqueforge.femm.materials import grade_key, magnet_key

    return [f"{k}: '{p[k]}' is not a grade of the material database." for k, key in (
        ("magnet", magnet_key), ("stator_steel", grade_key), ("rotor_steel", grade_key))
        if k in p and key(p[k]) != p[k]]


def known_keys(own_params) -> set[str]:
    """Every key a parameter dict may carry: the machine's own parameters, those of the TorqueForge tabs the GUI
    passes on (materials, losses, temperatures, calibration, operating point, FEMM, analyses) and the derived ones."""
    import torqueforge.femm.settings as fs
    from torqueforge.geometry.catalog import Param

    keys = {q.key for q in own_params}
    for value in vars(fs).values():
        if isinstance(value, tuple) and value and all(isinstance(q, Param) for q in value):
            keys |= {q.key for q in value}
    return keys | GUI_KEYS


# keys the GUI derives or adds (shared values of the main window, the single-position card, the drive limits)
GUI_KEYS = {"current_max", "angle_ref", "current_angle", "phase_angle", "u_dc", "connection", "headless", "instances",
            "precision", "min_angle", "slice_mesh", "run_static", "run_rotation", "run_open_circuit", "steps_per_60",
            "oc_steps_per_60", "rs_mode", "r_phase", "cal_rs", "winding_conductor", "speed", "n_max", "magnet_temp",
            "cu_temp", "template",
            # options the model and study functions read besides the forms
            "axial_symmetry", "nonlinear", "exact_profiles", "open_circuit_mirror", "k_sc", "short_circuit",
            "speed_mode", "mech_rho_iron",
            "fw_table"}  # (the loss curve of the mechanical losses, Loss Models tab)


def unknown_key_errors(p: dict, own_params) -> list[str]:
    """Errors for the keys of ``p`` that no parameter has (e.g. ``zp`` for ``Zp``), with the closest known key."""
    known = known_keys(own_params)
    lower = {k.lower(): k for k in known}
    err = []
    for k in sorted(set(p) - known, key=str):
        near = lower.get(str(k).lower()) or next(iter(difflib.get_close_matches(str(k), sorted(known), n=1)), None)
        err.append(f"Unknown parameter '{k}'" + (f" – did you mean '{near}'?" if near else "."))
    return err
