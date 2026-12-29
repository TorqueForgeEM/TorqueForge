"""What follows from a changed geometry input – one version for every front end.

:func:`follow` returns the other inputs that change with one input: the teeth of a new slot count, the rotor of a new
pole count, the slot of a new shape, the pocket of a new pocket shape, the layers of a flux-barrier rotor that no
longer fit. ``Session.set`` applies it to its inputs, the Qt window to its forms. The air-gap chains
(``geometry.catalog.apply_gap_drives``) are applied in between, as the dimensions depend on each other.
"""

from __future__ import annotations

from ..geometry.catalog import MACHINE_TYPES, apply_gap_drives, rotor_for_pole_pairs


def follow(type_id: str, stator: dict, rotor: dict, key: str, old, *, section: str = "stator") -> tuple[dict, dict]:
    """``(stator updates, rotor updates)`` after ``key`` of ``section`` ("stator" / "rotor") was changed from ``old``.
    ``stator``, ``rotor``: the values with the change (not modified)."""
    st, ro = dict(stator), dict(rotor)
    new = (st if section == "stator" else ro).get(key)
    if new == old:
        return {}, {}
    if section == "stator":
        if key == "N_slot":  # the teeth keep their share of the slot pitch
            from ..geometry.stator import teeth_for_slot_count

            st.update(teeth_for_slot_count(st, int(old), int(new)))
        elif key == "Zp":  # rotor widths tied to the pole pitch follow, the gap is kept
            from ..geometry.machine import fit_rotor_to_poles

            ro.update(rotor_for_pole_pairs(type_id, ro, int(old), int(new)))
            _gaps(type_id, st, ro)
            ro.update(fit_rotor_to_poles(type_id, st | ro))  # shrunk as far as needed for a rotor without overlaps
            _gaps(type_id, st, ro)
        elif key in ("slot_type", "so_slot_type"):  # the input of the new shape from the slot drawn so far
            from ..geometry.stator import shape_switch

            st.update(shape_switch(st | ro, key, MACHINE_TYPES[type_id].arrangement))
    elif key.startswith("pocket_shape") and new == "rounded":  # the pocket from the magnet drawn so far
        from ..geometry.rotors.common import rounded_pocket_inputs

        ro.update(rounded_pocket_inputs(st | ro, key.removeprefix("pocket_shape")))
    elif key.removeprefix("o_") == "num_layers":
        ro.update(fit_layers(ro, key[:-len("num_layers")]))
    return ({k: v for k, v in st.items() if stator.get(k) != v}, {k: v for k, v in ro.items() if rotor.get(k) != v})


def fit_layers(rotor: dict, prefix: str = "") -> dict:
    """More barrier layers: the distances and thicknesses of all layers shrunk by one factor if the layers no longer
    fit between rotor surface and shaft / yoke (``prefix`` "o_": outer rotor of a double rotor)."""
    n = int(rotor[prefix + "num_layers"])
    keys = [k for i in range(1, n + 1) for name in ("Distance", "Dicke") if (k := f"{prefix}{name}_{i}") in rotor]
    if prefix + "r_out" not in rotor or prefix + "r_in" not in rotor:
        return {}
    need, room = sum(rotor[k] for k in keys), 0.9 * (rotor[prefix + "r_out"] - rotor[prefix + "r_in"] - 1.0)
    return {k: round(rotor[k] * room / need, 2) for k in keys} if need > room > 0 else {}


def _gaps(type_id: str, stator: dict, rotor: dict) -> None:
    """The derived dimension of every air-gap chain follows (in place)."""
    try:
        upd = apply_gap_drives(type_id, stator | rotor)
    except (KeyError, ValueError, ZeroDivisionError):  # incomplete parameters
        return
    stator.update({k: v for k, v in upd.items() if k in stator})
    rotor.update({k: v for k, v in upd.items() if k not in stator and k in rotor})


def change_type(old_type: str, stator: dict, new_type: str, dxf: dict | None = None) -> tuple[dict, dict, list[str]]:
    """``(stator, rotor, notes)`` of machine type ``new_type`` with the ``stator`` configured for ``old_type``: the
    default rotor of the new type scaled so that the air gap(s) stay as they are, and fitted to the pole pairs. Another
    arrangement has another stator: then only what all of them share is kept (pole pairs, slots, active length,
    skew). ``dxf``: imported parts that stay."""
    from .. import core
    from ..geometry.catalog import SKEW_PARAMS, default_params, outer_gap_radius, stator_params_for
    from ..geometry.machine import fit_rotor_to_poles

    old_mt, mt, p0 = MACHINE_TYPES[old_type], MACHINE_TYPES[new_type], default_params(new_type)
    st = {q.key: p0[q.key] for q in stator_params_for(new_type)}
    ro = {q.key: p0[q.key] for q in mt.rotor_params}
    if mt.arrangement != old_mt.arrangement:
        shared = ("Zp", "N_slot", "stack_length", *(q.key for q in SKEW_PARAMS))
        st.update({k: stator[k] for k in shared if k in stator})
    else:
        p = core.params({"type_id": new_type, "stator": st, "rotor": ro} | ({"dxf": dxf} if dxf else {}))
        k_in = k_out = 1.0
        if mt.arrangement != "outer":  # inner rotor surface at R_in − air gap
            k_in = (stator["R_in"] - stator["air_gap"]) / mt.outer_radius(p)
        if mt.arrangement != "inner":  # outer rotor surface at R_out + air gap
            gap = stator["air_gap" if mt.arrangement == "outer" else "air_gap_o"]
            k_out = (stator["R_out"] + gap) / outer_gap_radius(new_type, p)
        outer = lambda key: mt.arrangement == "outer" or (mt.arrangement == "double" and key.startswith("o_"))
        ro.update({q.key: round(ro[q.key] * (k_out if outer(q.key) else k_in), 4) for q in mt.rotor_params
                   if q.kind == "float" and "[mm]" in q.label})
        st.update({k: v for k, v in stator.items() if k in st})
        _gaps(new_type, st, ro)
    notes = []
    if st["Zp"] != p0["Zp"]:  # the default rotor is designed for the type's default pole pairs
        ro.update(rotor_for_pole_pairs(new_type, ro, p0["Zp"], st["Zp"]))
        _gaps(new_type, st, ro)
        before, upd = dict(ro), fit_rotor_to_poles(new_type, st | ro)
        if upd:
            ro.update(upd)
            _gaps(new_type, st, ro)
            label = {q.key: q.label.split(" [")[0] for q in mt.rotor_params}
            notes.append("rotor fitted to the pole pitch: "
                         + ", ".join(f"{label.get(k, k)} {before[k]:g} → {v:g}" for k, v in upd.items()))
    return st, ro, notes
