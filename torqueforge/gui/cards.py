"""The summary lines of the cards in the Analyses tab (plain text, no Qt)."""

from __future__ import annotations

from .. import core

AC_SHORT = {"hybrid": "A", "submodel": "B", "iterated": "B+", "transient": "C"}


def card_line(key: str, plan: dict, own: tuple) -> str:
    """The short summary of an Analyses card (the full plan of it: the tooltip): ``plan`` with the card ticked."""
    def sweep(span_el: float, per_60: int) -> str:
        if span_el > 359:
            return f"Full period · {6 * per_60} positions ({per_60} per 60° el.)"
        return f"1/6 period · {per_60} positions"

    if key == "rotation":
        return (sweep(plan["span_el"], plan["steps_per_60"]) + (" · with losses" if plan["span_el"] > 359 else "")
                + ac_suffix("ac_rotation", plan))
    if key == "open_circuit":
        return sweep(plan["oc_span_el"], plan["oc_steps_per_60"]) + " · no stator current" + ac_suffix(
            "ac_open_circuit", plan)
    if key == "fluxmap":
        grid = (f"Polar {len(plan['current_fractions'])} × {len(plan['map_gammas'])}" if plan["map_grid"] == "polar"
                else f"i_d × i_q {len(plan['id_fractions'])} × {len(plan['iq_fractions'])}")
        if plan["field_fractions"] is not None:
            grid += f" × {len(plan['field_fractions'])} field levels"
        return grid + (f" · {plan['map_positions']} positions per point" if plan["map_span_el"] else "")
    if key == "torque_speed":
        if own == ("fluxmap",):
            return "From the flux maps"
        levels = plan.get("ts_field_fractions")
        return (f"Current angle sweep at Î_max · {len(plan['gammas'])} angles"
                + (f" × {len(levels)} field levels" if levels is not None else ""))
    if key == "effmap":
        n_f = len(plan["em_field_fractions"]) if plan["em_field_fractions"] is not None else 1
        pts = plan["em_points"] // n_f
        return (f"{pts} current points" + (f" × {n_f} field levels" if n_f > 1 else "")
                + (f" · {plan['em_positions']} rotor position{'s' if plan['em_positions'] > 1 else ''}, flux only (MTPA)"
                   if plan.get("em_flux_only")
                   else f" · {plan['em_positions']} positions per period") + ac_suffix("ac_map", plan))
    if key == "load_profile":
        return "From the efficiency map · load profile of the Operating Point tab"
    if key == "demag":
        ds = plan["demag_settings"]
        cases = ["no load"] + [c for c, on in (("overcurrent", ds["overcurrent"]), ("short circuit", ds["short_circuit"]),
                                               ("custom point", ds.get("own"))) if on]
        extra = [name for flag, name in ((plan.get("demag_crit"), "critical current"), (plan["demag_map"], "map"),
                                         (plan["demag_scmap"], "short-circuit map")) if flag]
        return (", ".join(cases).capitalize() + f" · {ds['positions']} positions per slot pitch"
                + (" · + " + ", ".join(extra) if extra else ""))
    if key == "mechanics":
        return "Centrifugal stresses of the rotor at the overspeed"
    if key == "thermal":
        return "Temperatures, S1 continuous torque, peak duration, load profile"
    if key == "simmodel":
        n_lev = len(plan["sim_field_fractions"]) if plan.get("sim_field_fractions") is not None else 1
        pos = f"{plan['sim_positions']} positions" if plan["sim_span_el"] else "θ_el = 0"
        return (f"i_d × i_q {len(plan['sim_id_fractions'])} × {len(plan['sim_iq_fractions'])}"
                + (f" × {n_lev} field levels" if n_lev > 1 else "") + f" · {pos}")
    return ""


def ac_suffix(part: str, plan: dict) -> str:
    """The AC winding losses of a card in its summary line ("" when off): the method and where its field comes
    from."""
    method = core.ac_method_of(part, plan)
    if method == "off":
        return ""
    src = "from FEMM" if core.ac_from_femm(part, plan) else "own field runs"
    cal = (plan.get("ac_settings") or {}).get("calibration", "off") if part == "ac_map" else "off"
    return (f" · AC losses {AC_SHORT.get(method, method)} ({src}"
            + (f", calibrated with {AC_SHORT.get(cal, cal)}" if cal != "off" else "") + ")")
