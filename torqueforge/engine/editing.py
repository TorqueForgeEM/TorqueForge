"""Interactive editing of a session: what a form does when the user changes an input.

``Session.set`` is for scripts: the result depends only on the inputs and the value set. While a machine is *drawn*, more
is expected – going back to a pole count or a machine type brings its rotor back as it was left, a parallel path count
that does not fit is lowered instead of refused, a table waveform starts from a template – and what followed is told in
a line. :class:`Editor` does that for every front end with forms (Qt window, web): :meth:`Editor.edit` for an input,
:meth:`Editor.change_type` for the machine type. Both return the notes to show.
"""

from __future__ import annotations

import copy

from .. import core
from ..femm.settings import default_current_angle
from ..geometry.catalog import MACHINE_TYPES, SKEW_PARAMS, Param, skew_magnet_segments
from .rules import change_type

# what the stators of all arrangements share (a rotor design comes back if it is unchanged)
_SHARED = ("Zp", "N_slot", "stack_length", *(q.key for q in SKEW_PARAMS))


class Editor:
    """Edits the inputs of ``session`` as a form does (see the module text)."""

    def __init__(self, session):
        self.session = session
        self._designs: dict[str, tuple[dict, dict]] = {}  # machine type -> (stator, rotor) as they were left
        self._poles: dict | None = None  # rotor of every pole count passed since the rotor was edited last

    def forget(self) -> None:
        """Another machine is opened: the designs kept for going back belong to the old one."""
        self._designs, self._poles = {}, None

    # ------------------------------------------------------------------------------------------ inputs
    def replace(self, inputs: dict) -> list[str]:
        """Take over the complete inputs of a front end; what had to be adapted (parallel paths) is noted."""
        with self.session.lock, self.session._collect_notes() as notes:
            self.session.replace_inputs(inputs)
        return notes

    def edit(self, section: str, values: dict, *, scale: bool = False) -> list[str]:
        """Set the inputs ``values`` ({storage key: value}) of ``section`` with everything that follows from them.
        ``scale``: a new outer stator radius scales the whole cross-section. An input that is refused raises
        ValueError and leaves the session as it was."""
        s = self.session
        with s.lock, s._atomic(), s._collect_notes() as notes:
            before, given = s._combination(), dict(core.section_values(s._inp, section))
            for key, value in values.items():
                p = self._param(section, key)
                old = core.section_values(s._inp, section).get(key)
                rotor = dict(s._inp["rotor"])
                s._set_one(section, p, _checked(p, value), scale)
                if (section, key) == ("stator", "Zp") and value != old:
                    notes += self._pole_count(rotor, int(old), int(value))
            s._after_inputs(before, set())  # (parallel paths that do not fit are lowered, not refused)
            self._templates(section, values, given)
            s._changed()
        return notes

    def _param(self, section: str, key: str) -> Param:
        return next(p for p in core.section_params(self.session.type_id)[section] if p.key == key)

    def _pole_count(self, before: dict, old: int, new: int) -> list[str]:
        """After a new pole count (the rotor widths tied to the pole pitch have followed): that is not reversible by
        itself (shrunk to fit), so the rotor of every pole count passed is kept while the rotor is not edited – going
        back to one restores it exactly."""
        s, mem = self.session, self._poles
        if mem is None or mem["type"] != s.type_id or not _same(mem["current"], before):  # (edited since: start over)
            mem = self._poles = {"type": s.type_id, "rotors": {old: before}}
        else:
            mem["rotors"].setdefault(old, before)
        rotor, notes = s._inp["rotor"], []
        if new in mem["rotors"]:
            rotor.update(mem["rotors"][new])
            core.update_derived(s._inp)
            notes.append(f"rotor of Z_p = {new} restored as it was")
        else:
            changed = [k for k, v in rotor.items() if isinstance(v, float) and v != before.get(k)]
            if changed:
                label = {p.key: p.label.split(" [")[0] for p in MACHINE_TYPES[s.type_id].rotor_params}
                notes.append(f"rotor adapted to Z_p = {new}: "
                             + ", ".join(f"{label.get(k, k)} {before[k]:g} → {rotor[k]:g}" for k in changed[:4])
                             + (f" and {len(changed) - 4} more" if len(changed) > 4 else "")
                             + f" (back to Z_p = {old} restores them)")
        mem["current"] = dict(rotor)
        mem["rotors"][new] = mem["current"]
        return notes

    def _templates(self, section: str, values: dict, given: dict) -> None:
        """Choices that need data start with a template: a current waveform given as a table or by its harmonics, a
        custom lamination (the grade chosen before – ``given``: the values of the section before the edit). The
        magnets of a skewed rotor are cut at the skew steps."""
        inp = self.session._inp
        magnets = inp["materials"].get("magnets", {})
        if "magnet_seg_axial" in magnets:
            magnets["magnet_seg_axial"] = skew_magnet_segments(inp["stator"], magnets["magnet_seg_axial"])
        for key, value in values.items():
            if key.endswith("_steel") and value == "custom" and given.get(key) != "custom":
                from ..femm.materials import custom_values

                core.section_values(inp, section).update(custom_values(given.get(key), key.removesuffix("_steel")))
        kind = values.get("current_waveform") if section == "excitation" else None
        if kind in ("table", "harmonics"):
            from ..waveform import PRESETS

            data = inp.setdefault("waveform_data", {})
            if not data.get(kind):
                data[kind] = ([list(map(float, r)) for r in PRESETS["120° block"]] if kind == "table"
                              else [[5.0, 0.1, 0.0], [7.0, 0.05, 0.0]])

    # ------------------------------------------------------------------------------------------ machine type
    def dropped_imports(self, type_id: str) -> list[str]:
        """The imported parts a change to ``type_id`` replaces by the parametric design."""
        s = self.session
        same = MACHINE_TYPES[type_id].arrangement == MACHINE_TYPES[s.type_id].arrangement
        return [p for p in ("rotor", "stator") if core.imported(s._inp, p) is not None and (p == "rotor" or not same)]

    def change_type(self, type_id: str) -> list[str]:
        """Change the machine type and keep the stator configured so far: the default rotor of the new type is fitted
        into its air gap – or the rotor comes back as it was left, if the stator is still the same."""
        s = self.session
        old_type = s.type_id
        if type_id == old_type:
            return []
        if type_id not in MACHINE_TYPES:
            raise ValueError(f"Unknown machine type '{type_id}'.")
        with s.lock, s._atomic(), s._collect_notes() as notes:
            inp = copy.deepcopy(s._inp)
            old = (dict(inp["stator"]), dict(inp["rotor"]))
            if core.imported(inp, "rotor") is None:
                self._designs[old_type] = old
            for part in self.dropped_imports(type_id):
                inp["dxf"].pop(part)
            if not inp.get("dxf"):
                inp.pop("dxf", None)
            span = s._combination()
            inp["type_id"] = type_id
            stator, rotor, fitted = change_type(old_type, old[0], type_id, inp.get("dxf"))
            kept = self._designs.get(type_id)
            if kept is not None and self._same_stator(old_type, type_id, stator, kept[0]):
                stator, rotor = dict(kept[0]), dict(kept[1])
                fitted = [f"your last {MACHINE_TYPES[type_id].name} rotor dimensions restored"]
            inp["stator"], inp["rotor"] = stator, rotor
            # a current angle still at the default of the old type: the default of the new one (reluctance: 45°)
            exc = inp["excitation"]
            if abs(float(exc["current_angle"]) - default_current_angle(old_type)) < 1e-9:
                exc["current_angle"] = default_current_angle(type_id)
            s._inp = inp
            s._after_inputs(span, set())
            s._changed()
            notes += fitted
        return notes

    @staticmethod
    def _same_stator(old_type: str, new_type: str, now: dict, then: dict) -> bool:
        """The stator is still the one a design was left with: all of it – between arrangements what they share."""
        if any(now.get(k) != then.get(k) for k in _SHARED):
            return False
        return MACHINE_TYPES[old_type].arrangement != MACHINE_TYPES[new_type].arrangement or _same(now, then)


def _same(a: dict, b: dict) -> bool:
    """The same dimensions, apart from the rounding of an input field (4 digits at most are shown)."""
    near = lambda x, y: x == y or (isinstance(x, float) and isinstance(y, int | float) and abs(x - y) <= 5.1e-3)
    return a.keys() == b.keys() and all(near(v, b[k]) for k, v in a.items())


def _checked(p: Param, value):
    from .session import coerce

    return coerce(p, value, p.label.split(" [")[0])


