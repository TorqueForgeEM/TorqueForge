"""The results of an axial- or transverse-flux session as plain objects and numbers (no Qt here) – the counterpart of
:class:`torqueforge.engine.Results` and :mod:`torqueforge.engine.metrics`."""

from __future__ import annotations

import numpy as np

from torqueforge.core import stale_notice
from torqueforge.engine.metrics import table_metrics
from torqueforge.engine.results import plain_data

from .report3d import all_rows, at_speed

STUDY_OF_NAME = {"static": "static", "rotation": "rotation", "open_circuit": "no_load"}


class Results3d:
    """All results that belong to the inputs of a session, with the quantities evaluated from them.

    ``static``, ``rotation``, ``open_circuit``: ``{field model: AfmStudyResult}`` ("slices" 2.5D, "fem3d", "hybrid"; {}
    if there is no such study);
    ``summaries``: ``{study: {field model: key figures}}`` at the current speed; ``flux_map``, ``angle_sweep``,
    ``demagnetization_result``, ``demagnetization_map``: the further analyses; evaluated live: ``torque_speed``,
    ``demagnetization``, ``copper`` (phase resistance), ``masses``; ``stale``: names of stored results left out."""

    def __init__(self, session, context: dict):
        self.machine_class, self.type_id = session.machine_class, session.type_id
        self.params = dict(context["params"])
        self._context = context
        studies: dict = {}
        for (study, solver), r in context["results"].items():
            studies.setdefault(study, {})[solver] = r
        self.static, self.rotation = studies.get("static", {}), studies.get("rotation", {})
        self.open_circuit = studies.get("no_load", {})
        speed = self.params.get("speed")
        self.summaries = {name: at_speed(context["summaries"][study], speed)
                          for name, study in STUDY_OF_NAME.items() if study in context["summaries"]}
        ex = context["extras"]
        self.flux_map = getattr(ex, "fluxmap", None)
        self.angle_sweep = getattr(ex, "angle_sweep", None)
        self.demagnetization_result = getattr(ex, "demag", None)
        self.demagnetization_map = getattr(ex, "demag_map", None)
        self.demagnetization = context["demag_eval"]
        self.torque_speed = context["torque_speed"]
        self.copper, self.masses = context["copper"], context["masses"]
        self.stale = list(context["stale"])
        self.stale_notice = stale_notice(self.stale)

    def key_figures(self, study: str) -> dict:
        """The key figures of "static", "rotation" or "open_circuit" with its best field model (3D or hybrid before
        2.5D); {} without."""
        sums = self.summaries.get(study, {})
        return dict(next((sums[m] for m in ("fem3d", "hybrid", "slices") if m in sums), {}))

    def summary(self) -> list[tuple[str, str, str, str]]:
        """The results table: rows ``(section, quantity, value, unit)``."""
        return all_rows(self._context)

    def to_dict(self) -> dict:
        """Everything as plain data (dicts, lists, numbers, arrays) – the field pictures left out."""
        return {"machine_class": self.machine_class, "type_id": self.type_id, "params": plain_data(self.params),
                "summaries": plain_data(self.summaries),
                **{name: {m: _study_data(r) for m, r in getattr(self, name).items()} for name in STUDY_OF_NAME},
                **{name: plain_data(getattr(self, name)) for name in (
                    "flux_map", "angle_sweep", "demagnetization_result", "demagnetization_map", "demagnetization",
                    "torque_speed", "copper", "masses", "stale")}}

    def __repr__(self) -> str:
        have = [*self.summaries, *(n for n in ("flux_map", "angle_sweep", "demagnetization_result",
                                               "demagnetization_map") if getattr(self, n) is not None)]
        return f"<Results3d {self.machine_class} {self.type_id}: {', '.join(have) or 'none'}>"


def _study_data(r) -> dict:
    """The curves of a study over the rotor positions."""
    out = {"rotor_angle_deg": r.angles, "torque": r.torque, "psi_abc": r.psi, "psi_dq": r.psi_dq, "currents": r.currents,
           "air_gap_field": r.gap, "info": r.info, "seconds": r.seconds, "summary": r.summary()}
    if len(r.angles) > 1:
        angle, emf = r.back_emf()
        out |= {"back_emf": {"angle_el": angle, "e_abc": emf}}
    return {k: plain_data(v) for k, v in out.items()}


def metrics_of(r: Results3d) -> dict[str, float]:
    """Key figures as plain numbers with stable names, those of :func:`torqueforge.engine.metrics.metrics_of` where the
    quantity is the same: ``static_torque``; ``torque_mean``, ``torque_ripple``, ``torque_ripple_pct`` (rotation);
    ``cogging_pkpk``, ``back_emf_phase_peak``, ``back_emf_phase_fundamental``, ``back_emf_line_fundamental`` (open
    circuit, amplitudes at the speed of the operating point); ``torque_max``, ``power_max`` (torque–speed estimate);
    ``phase_resistance``; and ``table.<section>.<quantity>`` for every single number of the results table. With several
    field models the plain names are those of the best one, each model also as ``<name>.<model>``."""
    out: dict[str, float] = {}

    def add(name: str, value) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if np.isfinite(v):
            out[name] = v

    figures = {"static": {"static_torque": "torque_mean"},
               "rotation": {"torque_mean": "torque_mean", "torque_ripple": "torque_ripple_pp",
                            "torque_ripple_pct": "torque_ripple_pct"},
               "open_circuit": {"cogging_pkpk": "cogging_pp", "back_emf_phase_peak": "emf_peak",
                                "back_emf_phase_fundamental": "emf_fundamental",
                                "back_emf_line_fundamental": "emf_line_fundamental"}}
    for study, names in figures.items():
        sums = r.summaries.get(study, {})
        for name, key in names.items():
            add(name, r.key_figures(study).get(key))
            if len(sums) > 1:
                for model, d in sums.items():
                    add(f"{name}.{model}", d.get(key))
    if r.torque_speed is not None:
        add("torque_max", np.nanmax(r.torque_speed.torque))
        add("power_max", np.nanmax(r.torque_speed.power))
    if not r.copper.get("error"):
        add("phase_resistance", r.copper.get("R_s"))
    return out | table_metrics(r.summary())
