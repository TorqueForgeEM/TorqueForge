"""The results of a session as one object: the FEMM analyses (raw objects with every array) and the quantities
derived from them for the current inputs, as tables, plain data, exports and plots."""

from __future__ import annotations

import dataclasses
import os
import re

import numpy as np

from ..core import PARTS

# parts of a study (core.PARTS) -> their names in Results.analyses / Results attributes
PART_NAMES = {"static": "static", "rotation": "rotation", "open_circuit": "open_circuit", "fluxmap": "flux_map",
              "angle_sweep": "current_angle_sweep", "effmap": "loss_map", "demag": "demagnetization",
              "demag_crit": "critical_current", "demag_map": "demagnetization_map", "demag_scmap": "short_circuit_map", "mechanics": "mechanics",
              "thermal": "thermal_section", "effmap_temps": "loss_maps_magnet_temperatures",
              "simmodel": "simulation_model_maps", "ac_rotation": "ac_losses", "ac_open_circuit": "ac_losses_open_circuit",
              "ac_map": "ac_losses_map"}
# section of the results table with the stale notice (core.stale_notice)
STALE_SECTION = "Stale results"


# ---------------------------------------------------------------------------------------------- results
_SKIP_FIELDS = {"model", "material", "materials", "plan"}


def plain_data(obj, depth: int = 0):
    """Results as plain data: dicts, lists, numbers, strings and numpy arrays (for MATLAB, .mat or JSON)."""
    if depth > 8:
        return None
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, dict):
        return {str(k): plain_data(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        items = [plain_data(v, depth + 1) for v in obj]
        arrays = [v for v in items if isinstance(v, np.ndarray)]
        if items and len(arrays) == len(items) and len({a.shape for a in arrays}) == 1:
            return np.stack(arrays)  # e.g. the field of every rotor position: (positions, elements, …)
        if items and all(isinstance(v, int | float) and not isinstance(v, bool) for v in items):
            return np.asarray(items, dtype=float)
        return items
    if dataclasses.is_dataclass(obj):
        out = {f.name: plain_data(getattr(obj, f.name), depth + 1) for f in dataclasses.fields(obj)
               if f.name not in _SKIP_FIELDS}
        out |= {k: plain_data(v, depth + 1) for k, v in _extras(obj).items()}
        return out
    return None  # not representable (FEMM model, sessions, …)


def _extras(obj) -> dict:
    """Derived quantities of a result object (computed by its methods)."""
    from ..femm.efficiency import EfficiencyMap
    from ..femm.fluxmap import CurrentAngleSweep, FieldFluxMaps
    from ..femm.losses import IronLossResult
    from ..femm.magnet_losses import MagnetLossResult
    from ..femm.mechanics import MechResult
    from ..femm.runner import SweepResult

    out: dict = {}

    def add(name, fn):
        try:
            out[name] = fn()
        except Exception:  # noqa: BLE001,S110 – a quantity the result cannot provide
            pass

    if isinstance(obj, SweepResult):
        add("torque_mean", lambda: float(obj.torque.mean()))
        add("torque_ripple", lambda: float(obj.torque.max() - obj.torque.min()))
        add("dq", obj.dq)
        add("flux_linkage_period", lambda: dict(zip(("angle_el", "psi_abc"), obj.flux_linkage_full_period(),
                                                    strict=True)))
        add("back_emf", lambda: dict(zip(("angle_el", "e_abc"), obj.back_emf(), strict=True)))
        add("line_emf", lambda: dict(zip(("angle_el", "u_line", "e_0"), obj.line_emf(), strict=True)))
    elif isinstance(obj, FieldFluxMaps):
        add("field_curves", obj.field_curves)
    elif isinstance(obj, CurrentAngleSweep):
        add("i_d", lambda: obj.i_d)
        add("i_q", lambda: obj.i_q)
        add("torque_dq", lambda: obj.torque_dq)
        add("mtpa", obj.mtpa_at)
    elif hasattr(obj, "psi_d") and hasattr(obj, "grid") and hasattr(obj, "mtpa"):  # flux maps
        add("kind", lambda: obj.kind)
        add("grid", lambda: dict(zip(("i_d", "i_q"), obj.grid, strict=True)))
        add("torque_dq", lambda: obj.torque_dq)
        add("L_d", lambda: obj.L_d)
        add("L_q", lambda: obj.L_q)
        add("psi_d0", lambda: obj.psi_d0)
        add("psi_q0", lambda: obj.psi_q0)
        add("mtpa", obj.mtpa)
        add("characteristic_current", lambda: obj.characteristic_current)
    elif isinstance(obj, IronLossResult):
        add("total", lambda: obj.total)
        add("magnet_total", lambda: obj.magnet_total)
        add("sleeve_total", lambda: obj.sleeve_total)
        add("wedge_total", lambda: obj.wedge_total)
        add("copper_total", lambda: obj.copper_total)
    elif isinstance(obj, MagnetLossResult):
        add("segment_width_mm", lambda: obj.segment_width_mm)
        add("mean_density", lambda: obj.mean_density)
    elif isinstance(obj, MechResult):
        add("von_mises", lambda: obj.von_mises)
        add("radial_displacement", obj.radial_displacement)
    elif isinstance(obj, EfficiencyMap):
        add("label", lambda: obj.label)
        add("peak_eta", lambda: dict(zip(("eta", "speed_rpm", "torque"), obj.peak("eta"), strict=True)))
    return out


class Results:
    """All results of a model: the FEMM analyses (raw objects with every array) and the quantities derived
    from them for the current inputs.

    Attributes: ``static`` (``FemmResult``), ``rotation`` / ``open_circuit`` (``SweepResult``), ``flux_map``,
    ``current_angle_sweep``, ``loss_map``, ``mechanics_result`` (``MechResult``), ``iron_losses`` (``IronLossResult``),
    ``magnet_losses`` (``MagnetLossResult``, magnet eddy-current losses; also ``iron_losses.magnets``),
    ``sleeve_losses`` (``SleeveLossResult``, rotor sleeve eddy-current losses; also ``iron_losses.sleeve``),
    ``wedge_losses`` (``WedgeLossResult``, rotor wedge eddy-current losses; also ``iron_losses.wedges``),
    the copper losses as ``iron_losses.copper_stator`` / ``iron_losses.copper_rotor`` (field winding; with the AC
    winding losses ``copper_stator`` includes their excess ``iron_losses.copper_ac``), ``ac_losses`` /
    ``ac_losses_open_circuit`` (``AcOperatingPoint``) and ``ac_losses_map`` (``AcMapData``),
    ``torque_speed`` (``TorqueSpeedResult``), ``efficiency_maps`` (``{strategy: EfficiencyMap}``), ``mechanics``
    (key figures at k·n_max), ``copper`` (resistances). Missing analyses are None.
    """

    def __init__(self, study, type_id: str, derived: dict, done: dict):
        self.study = study
        self.type_id = type_id
        self.static = study.static
        self.rotation = study.rotation
        self.open_circuit = getattr(study, "open_circuit", None)
        self.flux_map = study.fluxmap
        self.current_angle_sweep = study.angle_sweep
        self.loss_map = study.lossmap
        self.mechanics_result = study.mechanics
        self.iron_losses = derived["losses"]
        self.magnet_losses = getattr(self.iron_losses, "magnets", None)
        self.sleeve_losses = getattr(self.iron_losses, "sleeve", None)
        self.wedge_losses = getattr(self.iron_losses, "wedges", None)
        self.torque_speed = derived["torque_speed"]
        self.efficiency_maps = derived["effmaps"] or {}
        self.mechanics = derived["mechanics"]
        # the load cases of the demagnetisation check (without it: those of the critical current – the same cases);
        # the critical current: the cases and the solutions along them (None if it did not run)
        self.critical_current_result = getattr(study, "demag_crit", None)
        self.demagnetization_result = getattr(study, "demag", None) or self.critical_current_result
        self.demagnetization_map = getattr(study, "demag_map", None)
        self.short_circuit_map = getattr(study, "demag_scmap", None)
        self.simulation_model_maps = getattr(study, "simmodel", None)  # the simulation model's own flux maps
        # the loss maps at T_mag ± ΔT of the thermal coupling both ways: {T_mag [°C]: LossMapResult}
        self.loss_maps_magnet_temperatures = getattr(study, "lossmap_temps", None)
        # thermal model: the reduced FE cross-section (run part) and the temperatures (evaluated live)
        self.thermal_section = getattr(study, "thermal", None)
        self.thermal = derived.get("thermal")
        # AC losses of the stator winding (torqueforge_transient.ac_multistatic): AcOperatingPoint at the Operating
        # Point / at no load, AcMapData of the loss-map points (in the efficiency maps' copper losses)
        self.ac_losses = getattr(study, "ac_rotation", None)
        self.ac_losses_open_circuit = getattr(study, "ac_open_circuit", None)
        self.ac_losses_map = getattr(study, "ac_map", None)
        self.demagnetization = derived.get("demag")
        self.load_profile = derived.get("load_profile")  # loadprofile.LoadProfile (None: off)
        self.profile_losses = derived.get("profile_losses")  # loadprofile.ProfileResult: losses along it
        self.copper = derived["copper"]
        self.machine = {"copper": derived["copper"], **(derived.get("machine") or {})}  # masses, inertia, R
        self.notes = derived["notes"]
        # stored results left out: an input or a setting of theirs changed since they were solved (core.stale_notice)
        self.stale = list(derived.get("stale") or [])
        self.stale_notice = derived.get("stale_notice", "")
        self.analyses = [PART_NAMES[p] for p in PARTS if done.get(p)]
        self.elapsed = study.elapsed
        self._dict = None

    def __repr__(self) -> str:
        return f"<TorqueForge Results {self.type_id}: {', '.join(self.analyses) or 'none'}>"

    # ------------------------------------------------------------------ tables
    def mtpa_current_angle(self) -> float:
        """MTPA current angle γ [° el.] at Î: from the current angle sweep, else from the flux maps."""
        from ..femm.fluxmap import angle_sweep_from_maps

        if self.current_angle_sweep is not None:
            return float(self.current_angle_sweep.mtpa_at()["gamma"])
        if self.flux_map is not None:
            return float(angle_sweep_from_maps(self.flux_map).mtpa_at()["gamma"])
        raise ValueError("No current angle sweep or flux map in the results.")

    def summary(self) -> list[tuple[str, str, str, str]]:
        """The results table of the GUI: rows ``(section, quantity, value, unit)``."""
        return [r for r in self._rows() if not r[1].startswith("## ")]

    def _rows(self) -> list[tuple[str, str, str, str]]:
        """The table rows with the sub-headings of the sections (quantity ``"## …"``)."""
        from ..femm.report import summary_rows

        stale = [(STALE_SECTION, "Warning", self.stale_notice, "")] if self.stale_notice else []
        return stale + summary_rows(self.study, self.type_id, self.iron_losses, self.torque_speed,
                                    self.efficiency_maps or None, self.mechanics, self.demagnetization, self.machine,
                                    profile_result=self.profile_losses)

    def summary_text(self) -> str:
        """The results table as text."""
        rows, out, section = self._rows(), [], None
        width = max((len(q) for _, q, _, _ in rows), default=10)
        for sec, q, v, u in rows:
            if sec != section:
                out.append(f"\n[{sec}]")
                section = sec
            out.append(f"  – {q[3:]} –" if q.startswith("## ") else f"  {q:<{width}}  {v} {u}".rstrip())
        if self.notes:
            out.append("\nNotes: " + self.notes.replace("\n", "; "))
        return "\n".join(out).lstrip("\n")

    def export_csv(self, folder: str, analyses=None, load_profile_quantities=None) -> list[str]:
        """Summary table and the raw data of every analysis as CSV files, with ``export_info.txt`` (what every file
        holds, units, grids) – as the GUI export. Files of an earlier export into the same folder that this one does
        not write are removed (those its export_info.txt lists). ``analyses``: only the tables of these
        (:meth:`export_analyses`; None: all); ``load_profile_quantities``: the columns of load_profile.csv
        (:meth:`load_profile_quantities`; None: all)."""
        from ..femm.report import export_csv

        os.makedirs(folder, exist_ok=True)
        return export_csv(folder, self.study, self.type_id, self.iron_losses, self.torque_speed,
                          self.efficiency_maps or None, self.mechanics, self.demagnetization, self.machine,
                          profile_result=self.profile_losses, analyses=analyses,
                          profile_keys=load_profile_quantities, profile_extra=self._profile_extra())

    def export_xlsx(self, path: str, analyses=None, load_profile_quantities=None) -> str:
        """The tables of :meth:`export_csv` as one Excel workbook (a sheet per table and the sheet "info"): numbers
        are stored as numbers, so it opens correctly in Excel in every language and regional setting. ``analyses``,
        ``load_profile_quantities``: as :meth:`export_csv`."""
        from ..femm.report import export_xlsx

        return export_xlsx(path, self.study, self.type_id, self.iron_losses, self.torque_speed,
                           self.efficiency_maps or None, self.mechanics, self.demagnetization, self.machine,
                           profile_result=self.profile_losses, analyses=analyses,
                           profile_keys=load_profile_quantities, profile_extra=self._profile_extra())

    def export_analyses(self) -> dict[str, list[str]]:
        """The analyses :meth:`export_csv` can write (key -> the tables of it)."""
        from ..femm.report import export_groups, export_tables

        tables = export_tables(self.study, self.type_id, self.iron_losses, self.torque_speed,
                               self.efficiency_maps or None, self.mechanics, self.demagnetization, self.machine,
                               profile_result=self.profile_losses, profile_extra=self._profile_extra())
        return {k: names for k, _title, names in export_groups(tables)}

    def _profile_extra(self) -> dict | None:
        """More quantities along the load profile from other analyses (key -> (label, unit, values)) for
        load_profile.csv; None: none – the temperatures of the thermal model along the profile."""
        from ..thermal.analysis import cycle_series

        return cycle_series(getattr(self.thermal, "cycle", None))

    def load_profile_quantities(self) -> dict[str, tuple[str, str]]:
        """The quantities over the load profile that load_profile.csv of :meth:`export_csv` holds (key -> label,
        unit): those of the profile and every quantity of the efficiency map along it, the losses, the loss energy."""
        from ..loadprofile import export_quantities

        if self.profile_losses is None:
            raise ValueError("No drive-cycle losses in these results (Analyses › Drive-cycle losses).")
        return export_quantities(self.profile_losses.profile, self.profile_losses, self._profile_extra())

    # ------------------------------------------------------------------ plain data
    def to_dict(self) -> dict:
        """Every result as plain data (nested dicts of numbers, strings and numpy arrays)."""
        if self._dict is None:
            self._dict = {
                "type_id": self.type_id, "analyses": list(self.analyses), "elapsed_s": self.elapsed,
                "static": plain_data(self.static), "rotation": plain_data(self.rotation),
                "open_circuit": plain_data(self.open_circuit), "flux_map": plain_data(self.flux_map),
                "current_angle_sweep": plain_data(self.current_angle_sweep), "loss_map": plain_data(self.loss_map),
                "mechanics_result": plain_data(self.mechanics_result), "iron_losses": plain_data(self.iron_losses),
                "demagnetization_result": plain_data(self.demagnetization_result),
                "critical_current_result": plain_data(self.critical_current_result),
                "demagnetization_map": plain_data(self.demagnetization_map),
                "short_circuit_map": plain_data(self.short_circuit_map),
                "simulation_model_maps": plain_data(self.simulation_model_maps),
                "demagnetization": plain_data(self.demagnetization),
                "torque_speed": plain_data(self.torque_speed),
                "efficiency_maps": {k: plain_data(v) for k, v in self.efficiency_maps.items()},
                "mechanics": plain_data(self.mechanics), "copper": plain_data(self.copper), "notes": self.notes,
                "stale": list(self.stale),
                # (also inside iron_losses: magnets, sleeve, wedges – documented under their own paths)
                "magnet_losses": plain_data(self.magnet_losses), "sleeve_losses": plain_data(self.sleeve_losses),
                "wedge_losses": plain_data(self.wedge_losses), "load_profile": plain_data(self.load_profile),
                "profile_losses": plain_data(self.profile_losses), "machine": plain_data(self.machine),
            }
        return self._dict

    def keys(self, path: str = "") -> list[str]:
        """Names below a result path, e.g. ``keys()``, ``keys("rotation")``."""
        v = self.get(path) if path else self.to_dict()
        return list(v) if isinstance(v, dict) else []

    def get(self, path: str):
        """One result by its path, e.g. ``"static.torque_nm"``, ``"rotation.torque"``, ``"rotation.back_emf.e_abc"``,
        ``"efficiency_maps.me.data.eta"`` (see :meth:`keys`). Arrays come back as numpy arrays."""
        v = self.to_dict()
        for part in filter(None, path.split(".")):
            if isinstance(v, dict) and part in v:
                v = v[part]
            elif isinstance(v, list) and part.isdigit() and int(part) < len(v):
                v = v[int(part)]
            else:
                raise KeyError(f"No result '{path}' (at '{part}'); available: "
                               f"{list(v) if isinstance(v, dict) else type(v).__name__}")
        return v

    def save_mat(self, path: str) -> str:
        """All results as a MATLAB ``.mat`` file (one struct per analysis)."""
        from scipy.io import savemat

        def clean(v):
            if v is None:
                return np.zeros((0, 0))
            if isinstance(v, dict):
                return {re.sub(r"\W", "_", k)[:63] or "x": clean(x) for k, x in v.items()}
            if isinstance(v, list):
                return np.array([clean(x) for x in v], dtype=object)
            return v

        savemat(path, clean(self.to_dict()), long_field_names=True, do_compression=True)
        return path

    # ------------------------------------------------------------------ plots
    PLOTS = ("field", "gap", "torque", "flux_linkage", "back_emf", "emf_harmonics", "open_circuit_torque",
             "current_angle_sweep", "mtpa", "operating_plane", "torque_speed", "efficiency", "total_losses",
             "loss_breakdown", "magnet_losses", "loss_map", "demag_short_circuit", "demag_share", "demag_temperature",
             "demag_dq_map", "demag_sc_map", "demag_sc_current",
             "mech_stress", "mech_deformation", "mech_speed")

    def plot(self, name: str, path: str | None = None, *, key: str = "eta", strategy: str | None = None,
             dpi: int = 200, max_speed: float | None = None, speed: float | None = None):
        """A results graph as a matplotlib figure (saved to ``path`` if given). ``name``: one of :attr:`PLOTS`;
        ``key`` / ``strategy``: quantity and operating strategy of the efficiency map."""
        from matplotlib.figure import Figure

        from ..femm import plots

        fig = Figure(figsize=(9, 6), layout="constrained")
        need = _need
        if name == "field":
            base = self.static or (self.rotation.base if self.rotation else None)
            plots.plot_field(fig, fig.add_subplot(), need(base, "field solution"))
        elif name == "gap":
            plots.plot_gap(fig.add_subplot(), need(self.static or (self.rotation and self.rotation.base), "solution"))
        elif name == "torque":
            from ..femm.report import loss_torque

            sw = need(self.rotation, "rotation")
            plots.plot_torque(fig.add_subplot(), sw, virtual=sw.virtual_work_torque(),
                              loss_torque=loss_torque(self.iron_losses))
        elif name == "open_circuit_torque":
            plots.plot_torque(fig.add_subplot(), need(self.open_circuit, "open-circuit rotation"))
        elif name == "flux_linkage":
            plots.plot_flux_linkage(fig.add_subplot(), need(self.rotation or self.open_circuit, "rotation"))
        elif name == "back_emf":
            plots.plot_back_emf(fig.add_subplot(), need(self.open_circuit or self.rotation, "rotation"))
        elif name == "emf_harmonics":
            plots.plot_emf_harmonics(fig.add_subplot(), need(self.open_circuit or self.rotation, "rotation"))
        elif name == "current_angle_sweep":  # the fast sweep, or the same from the flux maps
            from ..femm.fluxmap import angle_sweep_from_maps

            sw = self.current_angle_sweep or (angle_sweep_from_maps(self.flux_map) if self.flux_map else None)
            plots.plot_angle_sweep(fig, need(sw, "current angle sweep or flux map"))
        elif name == "mtpa":
            fm = need(self.flux_map, "flux map")
            plots.plot_mtpa(fig, getattr(fm, "top", fm))
        elif name == "operating_plane":
            fm = need(self.flux_map, "flux map")
            plots.plot_operating_plane(fig, getattr(fm, "top", fm))
        elif name == "torque_speed":
            plots.plot_torque_speed(fig, need(self.torque_speed, "torque–speed curve"))
        elif name == "efficiency":
            maps = need(self.efficiency_maps or None, "efficiency map")
            em = maps[strategy] if strategy else maps.get("me") or next(iter(maps.values()))
            plots.plot_efficiency_map(fig, em, key)
        elif name == "demag_short_circuit":
            res = need(self.demagnetization_result, "demagnetization check")
            plots.plot_short_circuit(fig, need(res.short_circuit, "short circuit"), res.current_unit)
        elif name == "demag_dq_map":
            ev = need(self.demagnetization, "demagnetization check")
            need(ev.map_share, "d-q demagnetization map")
            plots.plot_demag_dq_map(fig, self.demagnetization_map, ev, self.demagnetization_result)
        elif name == "demag_sc_map":
            ev = need(self.demagnetization, "demagnetization check")
            need(ev.sc_share, "short-circuit map")
            plots.plot_demag_sc_map(fig, self.short_circuit_map, ev)
        elif name == "demag_sc_current":
            ev = need(self.demagnetization, "demagnetization check")
            need(ev.sc_share, "short-circuit map")
            plots.plot_demag_sc_map(fig, self.short_circuit_map, ev, "current")
        elif name == "demag_temperature":
            ev = need(self.demagnetization, "critical current")
            need(ev.critical or None, "critical current (run 'critical_current')")
            plots.plot_demag_temperature(fig, ev, self.critical_current_result)
        elif name == "demag_share":
            ev = need(self.demagnetization, "demagnetization check")
            plots.plot_demag_share(fig, ev, self.critical_current_result or self.demagnetization_result)
        elif name == "total_losses":
            plots.plot_total_loss_breakdown(fig, need(self.iron_losses, "losses"))
        elif name == "loss_breakdown":
            plots.plot_loss_breakdown(fig, need(self.iron_losses, "losses"))
        elif name == "magnet_losses":
            plots.plot_magnet_losses(fig, need(self.magnet_losses, "magnet losses"))
        elif name == "loss_map":
            from ..femm.settings import core_loss

            em = next(iter(self.efficiency_maps.values()), None)
            core_data = em.material if em is not None and em.material is not None else core_loss({})
            plots.plot_loss_map(fig, need(self.loss_map, "loss map"), core_data,
                                speed or (self.rotation.speed_rpm if self.rotation else 3000.0),
                                getattr(em, "magnet", None), getattr(em, "sleeve", None), getattr(em, "wedge", None))
        elif name in ("mech_stress", "mech_deformation", "mech_speed"):
            mr, ev = need(self.mechanics_result, "mechanics"), self.mechanics
            if name == "mech_stress":
                plots.plot_mech_stress(fig, fig.add_subplot(), mr, ev)
            elif name == "mech_deformation":
                plots.plot_mech_deformation(fig, fig.add_subplot(), mr, ev)
            else:
                plots.plot_mech_speed(fig, mr, ev, max_speed or ev["speed_rpm"] / ev.get("overspeed", 1.0))
        else:
            raise ValueError(f"Unknown plot '{name}'; available: {', '.join(self.PLOTS)}")
        if path:
            fig.savefig(path, dpi=dpi)
        return fig


def _need(obj, what: str):
    if obj is None:
        raise ValueError(f"No {what} in the results – run that analysis first.")
    return obj
