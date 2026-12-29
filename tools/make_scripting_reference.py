"""Generate ``docs/scripting/reference.md``: every input of the scripting API, from the parameter catalog.

    uv run python tools/make_scripting_reference.py

The file is generated – edit the parameter definitions (``geometry/catalog.py``, ``femm/settings.py``) or the
public names (``torqueforge/naming.py``) and run this script again. ``tests/test_api.py`` checks that it is current.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from torqueforge import core
from torqueforge.femm.settings import MATERIAL_GROUPS
from torqueforge.geometry.catalog import (
    MACHINE_TYPES,
    STATOR_DOUBLE_PARAMS,
    STATOR_OUTER_PARAMS,
    STATOR_PARAMS,
    Param,
    topology_path,
)
from torqueforge.naming import public_name, unit

OUT = os.path.join(ROOT, "docs", "scripting", "reference.md")
_TAGS = re.compile(r"<[^>]+>")
# machine-dependent parts of GUI labels (e.g. "Automatic (20 on this computer)") – not written into the reference
_MACHINE_DEPENDENT = re.compile(r"\s*\(\d+ on this computer\)")


def _text(html: str) -> str:
    t = html.replace("<br>", " ").replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")
    t = _MACHINE_DEPENDENT.sub("", _TAGS.sub("", t))
    return re.sub(r"\s+", " ", t).strip().replace("|", "\\|")


def _value(v) -> str:
    if isinstance(v, bool):
        return "`True`" if v else "`False`"
    if isinstance(v, float):
        return f"`{v:g}`"
    if isinstance(v, int):
        return f"`{v}`"
    return f'`"{v}"`'


def _range(p: Param) -> str:
    if p.kind == "bool":
        return "`True` / `False`"
    if p.kind == "choice":
        return "<br>".join(f'`"{v}"` – {_text(label)}' for v, label in p.choices)
    lo = "" if p.minimum is None else f"{p.minimum:g}"
    hi = "" if p.maximum is None else f"{p.maximum:g}"
    kind = "integer" if p.kind == "int" else "number"
    if lo or hi:
        return f"{kind}, {lo or '−∞'} … {hi or '∞'}"
    return kind


def _label(p: Param) -> str:
    """The GUI label without the unit in brackets."""
    return _text(re.sub(r"\s*\[[^\]]*\]", "", p.label))


def _describe(p: Param, extra: str = "") -> str:
    parts = [_label(p), extra, _text(p.help)]
    return ". ".join(t.rstrip(".") for t in parts if t) + "."


# coupled pairs: one input drives, the other follows (rotor radii at the gap: see the air gaps)
_COUPLED = {"air_gap": None, "air_gap_o": None, "current_peak": "J_cu", "J_cu": "current_peak", "field_current": "J_f_cu",
            "J_f_cu": "field_current"}


def _table(params, default_of=None) -> list[str]:
    rows = ["| Name | Unit | Default | Values | Description | Project key |",
            "|---|---|---|---|---|---|"]
    for p in params:
        if p.key in _COUPLED:
            other = f"`{public_name(_COUPLED[p.key])}`" if _COUPLED[p.key] else "the rotor radius at the gap"
            note = (f"Coupled with {other}: one of the two is driving, the other follows; setting it makes it "
                    "driving (see the guide, *Couplings*)")
        else:
            note = ""
        default = p.default if default_of is None else default_of.get(p.key, p.default)
        rows.append(f"| `{public_name(p.key)}` | {unit(p) or '–'} | {_value(default)} | {_range(p)} | "
                    f"{_describe(p, note)} | `{p.key}` |")
    return rows


def _rotor_tables() -> list[str]:
    out = []
    inner_ids = [tid for tid, mt in MACHINE_TYPES.items() if mt.arrangement == "inner"]
    for tid in inner_ids:
        mi, mo = MACHINE_TYPES[tid], MACHINE_TYPES.get("outer_" + tid)
        out += [f"### {topology_path(tid).split(' › ', 1)[1]}", "",
                f"Type ids: `{tid}` (inner runner)" + (f", `outer_{tid}` (outer runner)" if mo else "")
                + (f", `double_{tid}` (double rotor)" if "double_" + tid in MACHINE_TYPES else "") + ".", ""]
        inner = {p.key: p for p in mi.rotor_params}
        outer = {p.key: p for p in mo.rotor_params} if mo else {}
        keys = list(inner) + [k for k in outer if k not in inner]
        out += ["| Name | Unit | Default inner runner | Default outer runner | Values | Description | Project key |",
                "|---|---|---|---|---|---|---|"]
        for k in keys:
            p = inner.get(k) or outer[k]
            po = outer.get(k)
            d_in = _value(inner[k].default) if k in inner else "–"
            d_out = _value(po.default) if po is not None else "–"
            desc = _describe(p)
            if po is not None and k in inner and _label(po) != _label(inner[k]):
                desc = desc.rstrip(".") + f". *Outer runner:* {_label(po)}."
            if k not in inner:
                desc = "*Outer runner only.* " + desc
            out.append(f"| `{public_name(k)}` | {unit(p) or '–'} | {d_in} | {d_out} | {_range(p)} | {desc} | `{k}` |")
        out.append("")
    return out


def build() -> str:
    lines = [
        "# TorqueForge scripting API – input reference",
        "",
        "<!-- Generated by tools/make_scripting_reference.py from the parameter catalog – do not edit by hand. -->",
        "",
        ("Every input of a model, by section, with its **name** (what scripts use: `model.set(name, value)`, "
        "`model.set_<section>(name=value)`), unit, default value, allowed values and the **project key** (the key in "
        "`.tqf` project files; scripts accept it as well). Units: lengths in mm, angles in degrees (° el. = electrical, "
        "° mech. = mechanical), currents as peak values. Defaults are those of a new model; the geometry defaults "
        "depend on the machine type. `model.describe(name)` returns the same information at run time, including whether "
        "an input is *active* (has an effect) for the current values – inactive inputs keep their value. The naming "
        "convention is explained in the [guide](README.md#naming-convention)."),
        "",
        "## Contents",
        "",
        "- [Machine types](#machine-types)",
        "- [Stator](#stator) – section `stator`, setter `set_stator`",
        "- [Rotor](#rotor) – section `rotor`, setter `set_rotor`",
        ("- [Winding](#winding) · [Phase resistance](#phase-resistance) · [Stator currents](#stator-currents) · "
        "[Field winding](#field-winding-eesm) · [Temperatures](#temperatures) · [Operating point](#operating-point) · "
        "[Load profile](#load-profile)"),
        "- [Materials](#materials) – sections `materials.<group>`, setter `set_material(group, …)`",
        "- [Analyses](#analyses) · [Calibration](#calibration) · [FEMM settings](#femm-settings)",
        "",
        "## Machine types",
        "",
        "`Model(type_id)`; `torqueforge.api.types()` returns this list.",
        "",
        "| Type id | Topology |",
        "|---|---|",
    ]
    lines += [f"| `{tid}` | {topology_path(tid)} |" for tid in MACHINE_TYPES]
    lines += ["", "## Stator", "", ("Section `stator` (`model.set_stator(...)`). The parameters depend on the "
              "arrangement of the machine type."), "", "### Inner runners", "",
              "Slots at the bore (`stator_inner_radius`), the rotor inside.", ""]
    lines += _table(STATOR_PARAMS)
    lines += ["", "### Outer runners", "", ("Slots at the outside (`stator_outer_radius`), `stator_inner_radius` is "
              "the inner hub; the rotor is a ring around the stator."), ""]
    lines += _table(STATOR_OUTER_PARAMS)
    lines += ["", "### Double rotor", "", ("One stator between an inner and an outer rotor. `air_gap` is the inner, "
              "`outer_air_gap` the outer air gap; the slots on the outside start with `outer_`."), ""]
    lines += _table(STATOR_DOUBLE_PARAMS)
    lines += ["", ("The winding layout is set with `model.set_coil_span(y)` (coil span in slot pitches; "
              "`model.coil_span_options()` lists the possible spans with their winding factor, `None` = the best)."), "",
              "## Rotor", "",
              ("Section `rotor` (`model.set_rotor(...)`). One table per rotor design with the inner-runner and the "
              "outer-runner variant. **Double rotor** (`double_<id>`): the inner rotor has the parameters of the inner "
              "runner, the outer rotor those of the outer runner with the prefix `outer_rotor_` (a leading `rotor_` is "
              "dropped: `rotor_inner_radius` → `outer_rotor_inner_radius`); the defaults are scaled to the double-rotor "
              "stator. Layers (`layer1_…`) are counted from the air gap."), ""]
    lines += _rotor_tables()
    sections = core.section_params("eesm") | core.section_params("ipmsm_v")
    for title, section, setter, text in (
            ("Winding", "winding", "set_winding", "Stator (and EESM field) winding build-up."),
            ("Phase resistance", "resistance", "set_resistance", ("Copper losses of efficiency map and torque–speed "
                                                                 "voltage drop.")),
            ("Stator currents", "excitation", "set_excitation",
             ("Peak values. `phase_current` and `current_density` are coupled: set either one. `phase_current` (Î) "
              "is the current of the single operating point (static, rotation, losses); `max_phase_current` "
              "(Î_max, GUI: Operating Point › Drive Limits) is the current limit of the flux map, torque–speed "
              "curve, efficiency map, demagnetisation check and load profile.")),
            ("Field winding (EESM)", "field", "set_field",
             ("Only for field-wound machines (`eesm*`, `hesm_*`). `field_current` and `field_current_density` are "
              "coupled. `field_current` (I_f) is the field current of the single operating point; "
              "`max_field_current` (I_f,max, Drive Limits) bounds the field current of flux map, torque–speed "
              "curve, efficiency map and demagnetisation check.")),
            ("Temperatures", "temperature", "set_temperature", "Resistances and magnet remanence."),
            ("Operating point", "operating", "set_operating",
             ("Evaluated live – a change needs no new FEMM run. `speed` is the speed of the single operating point; "
              "`dc_link_voltage` and `max_speed` are drive limits (GUI: Operating Point › Drive Limits)."))):
        params = [p for p in sections[section] if not (section in ("excitation", "field") and p.key in core._TEMPS)]
        lines += ["", f"## {title}", "", f"Section `{section}` (`model.{setter}(...)`). {text}", ""] + _table(params)
    lines += ["", "## Load profile", "", (
        "Section `load_profile` (`model.set_load_profile(...)`; GUI: Operating Point › Load Profile). Operating points "
        "over time: a drive cycle with the vehicle model, a duty type of IEC 60034-1 or an imported profile. With "
        "`run_drive_cycle_losses` (Analyses) the losses along it are evaluated from the efficiency map, no extra FEMM "
        "run; samples where the map has no operating point (above `max_speed`, or beyond the speed reached within "
        "`max_phase_current` and the voltage limit) are reported and not evaluated, never counted as 0 W. Own data: "
        "`model.import_drive_cycle(path)` (CSV: time [s], vehicle speed [km/h]; sets `drive_cycle=\"custom\"`), "
        "`model.import_load_profile(path)` (CSV: time [s], speed [rpm], torque [Nm]; sets "
        "`load_profile_source=\"import\"`); both also take the data directly (`time=`, `speed_kmh=` / `speed_rpm=`, "
        "`torque=`) – a model script TorqueForge writes carries them so and runs without the CSV file; "
        "`model.load_profile()` returns the profile of the machine, "
        "`model.export_load_profile(path)` writes it as CSV. Inputs of the other sources (e.g. the vehicle with a "
        "duty type) are inactive and keep their value."), ""] + _table(sections["load_profile"])
    lines += ["", "## Materials", "", ("Sections `materials.<group>` (`model.set_material(group, ...)`; "
              "`model.set(name, value)` works as well). A group only exists for machine types that have the component."),
              ""]
    for g in MATERIAL_GROUPS:
        if not g.params:
            continue
        types = "all machine types" if g.types is None else ", ".join(f"`{t}`" for t in g.types) + " (and their outer "\
            "runner / double-rotor variants)"
        lines += [f"### {g.title} – `{g.id}`", "", f"{_text(g.info)} Applies to {types}.", ""] + _table(g.params) + [""]
    for title, section, setter, text in (
            ("Analyses", "analyses", "set_analyses",
             ("What `model.run()` solves (`run_*` switches) and the settings of each analysis. `model.run(\"static\", "
             "\"rotation\", …)` sets the switches for you.")),
            ("Calibration", "calibration", "set_calibration", "Factors on the material data (1 = as entered)."),
            ("FEMM settings", "femm", "set_femm", "Model and solver settings.")):
        lines += [f"## {title}", "", f"Section `{section}` (`model.{setter}(...)`). {text}", ""] \
            + _table(sections[section]) + [""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    import argparse

    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args(argv)  # -h / --help: no file written
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build())
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
