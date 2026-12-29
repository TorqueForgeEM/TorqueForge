"""TorqueForge scripting API: build a complete model, run every analysis and read every result from Python.

:class:`Model` is a :class:`torqueforge.engine.Session` (inputs, couplings, stored results, runs – the UI-free core)
with the conveniences of a script: setters per section, current waveforms, load profiles, DXF import, plots, model
scripts and the visible mode – the TorqueForge window following the script (``visible=True`` / :meth:`Model.show`).
FEMM always runs hidden unless ``run(femm_window=True)`` (or the FEMM setting ``femm_window = "gui"``) asks for its
window.

Example::

    from torqueforge.api import Model

    model = Model("ipmsm_v")                        # inner runner, IPM, single V – default geometry
    model.set_stator(stator_outer_radius=120.0, stack_length=80.0)
    model.set("magnet_grade", "N45")                # any input by its name (model.keys(), model.describe(name))
    model.set_analyses(run_rotation=True, rotation_span="full")  # full period: with the losses
    results = model.run(progress=print)             # FEMM, hidden
    print(results.summary_text())
    torque = results.get("rotation.torque")         # every result as numbers / numpy arrays
    model.save("my_machine.tqf")                    # project with results – opens in the GUI
    model.export_script("my_machine.py")            # or as a script (.py, or .m for MATLAB)

The inputs are the same as in the GUI (and in a project file): sections ``stator``, ``rotor``, ``winding``,
``resistance``, ``excitation``, ``field``, ``temperature``, ``materials.<group>``, ``operating``, ``analyses``,
``calibration`` and ``femm``. :meth:`Model.set` applies the couplings of the inputs (e.g. a new air gap moves the
rotor surface, a current density sets the current, a lamination grade brings its stacking factor). Input names follow
one convention (``torqueforge.naming``); the storage keys of the project files (``R_out``, ``Zp``, …) are accepted
too. The complete reference is ``docs/scripting/reference.md``.
"""

from __future__ import annotations

import contextvars
import math
import os
import sys
import warnings

import numpy as np

from . import core
from .engine.results import PART_NAMES, STALE_SECTION, Results, _need, plain_data  # noqa: F401 – (re-exported)
from .engine.session import ANALYSES, Session, coerce, types  # noqa: F401 – (re-exported)

__all__ = ["ANALYSES", "Model", "Results", "load", "types"]

# results contain symbols (ψ, η, Ĵ, …): never fail on a console that cannot show them (Windows cp1252)
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and "utf" not in (getattr(_stream, "encoding", "") or "").lower():
        try:
            _stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

# folder of the script being run or loaded (scripting._run): relative paths of input files are taken from there
SCRIPT_DIR: contextvars.ContextVar[str | None] = contextvars.ContextVar("torqueforge_script_dir", default=None)
# setters of the sections (``set_<name>``)
_SECTION_SETTERS = ("stator", "rotor", "winding", "resistance", "excitation", "field", "temperature", "operating",
                    "analyses", "calibration", "losses", "femm", "cooling")


def input_file(path) -> str:
    """An input file of the model (DXF drawing, CSV) as an absolute path. A relative path is taken from the folder
    of the model script that runs (``torqueforge script.py``, Open in TorqueForge) if the file is there, else from
    the current directory; a script run as ``python script.py`` finds it next to itself too."""
    path = os.fspath(path)
    if os.path.isabs(path):
        return path
    base = SCRIPT_DIR.get()
    if base and os.path.exists(os.path.join(base, path)):
        return os.path.abspath(os.path.join(base, path))
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    if base is None and main and not os.path.exists(path) \
            and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(main)), path)):
        return os.path.join(os.path.dirname(os.path.abspath(main)), path)
    return os.path.abspath(path)


def _series(call: str, **columns) -> list[np.ndarray]:
    """The columns of a drive cycle / load profile given as numbers: all given, finite, of one length ≥ 2."""
    out = []
    for key, values in columns.items():
        if values is None:
            raise ValueError(f"{call}: {key} is missing (give {', '.join(columns)})")
        try:
            a = np.asarray(values, dtype=float).ravel()
        except (TypeError, ValueError):
            raise ValueError(f"{call}: {key} must be numbers") from None
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{call}: {key} must be finite numbers")
        out.append(a)
    if len({len(a) for a in out}) > 1 or len(out[0]) < 2:
        raise ValueError(f"{call}: {', '.join(columns)} need the same length, at least 2 values")
    return out


def load(path: str, visible: bool = False) -> Model:
    """A model from a project file (``.tqf``, with its results) or a model script (``.py``)."""
    return Model.load(path, visible=visible)


class Model(Session):
    """One TorqueForge session for scripts: all inputs of a machine, its analyses and their results.

    ``Model(type_id)`` starts with the default machine of that type (see :func:`types`). ``visible=True`` shows the
    TorqueForge window, which follows every change of the script and shows the results (invisible by default).
    """

    def __init__(self, type_id: str = "ipmsm_v", *, visible: bool = False):
        super().__init__(type_id)
        self._gui: _Gui | None = None
        self._gui_unsub = None
        if visible:
            self.visible = True

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_inputs(cls, inputs: dict, results=None, *, visible: bool = False) -> Model:
        """A model from an inputs dict (as a project file stores it); ``results`` (a StudyResult) are taken as the
        results of these inputs for the analyses listed in ``inputs["done"]``."""
        m = cls.from_dict(inputs, results)
        if visible:
            m.visible = True
        return m

    @classmethod
    def load(cls, path: str, *, visible: bool = False) -> Model:
        """A model from a project file (``.tqf``, with its stored results) or from a model script (``.py``: the script
        is run in import mode – its ``if __name__ == "__main__":`` part is skipped)."""
        if path.lower().endswith(".py"):
            from .scripting import load_script_model

            m = load_script_model(path)
            if visible:
                m.visible = True
            return m
        from .project import load as load_project

        project = load_project(path)
        for w in project.warnings:
            print(f"TorqueForge: {w}", file=sys.stderr)
        kind = core.machine_class(project.inputs)
        if kind != "radial":  # the API models the radial-flux machine; the other one is kept for TorqueForge 3D
            article = "an" if kind == "axial" else "a"
            print(f"TorqueForge: {os.path.basename(path)} holds {article} {kind}-flux machine of TorqueForge 3D. The "
                  "model covers the radial-flux machine stored alongside it; the axial- / transverse-flux data are "
                  "kept unchanged when the model is saved.", file=sys.stderr)
        model = cls.from_inputs(project.inputs, project.results, visible=visible)
        model.machine_results = project.machine_results
        return model

    def copy(self) -> Model:
        """An independent copy (inputs and results; invisible)."""
        m = super().copy()
        m._gui, m._gui_unsub = None, None
        return m

    # MATLAB-friendly aliases (``set``/``get`` are also MATLAB function names)
    def set_value(self, name: str, value, section: str | None = None, *, scale: bool = False) -> Model:
        return self.set(name, value, section, scale=scale)

    def get_value(self, name: str, section: str | None = None):
        return self.get(name, section)

    # ------------------------------------------------------------------------------------------ section setters
    def set_stator(self, **kw) -> Model:
        return self.update(kw, "stator")

    def set_rotor(self, **kw) -> Model:
        return self.update(kw, "rotor")

    def set_winding(self, **kw) -> Model:
        """Windings step: turns, parallel paths, connection, fill factors (coil span: :meth:`set_coil_span`)."""
        return self.update(kw, "winding")

    def set_resistance(self, **kw) -> Model:
        return self.update(kw, "resistance")

    def set_excitation(self, **kw) -> Model:
        """Stator currents: ``phase_current`` (peak; or ``current_density``), ``current_angle``, …"""
        return self.update(kw, "excitation")

    def set_current_waveform(self, kind: str | None = None, *, table=None, harmonics=None,
                             conduction_width: float | None = None, flat_top: float | None = None,
                             path: str | None = None) -> Model:
        """Waveform of the phase currents of the single operating point (single position, rotation and their losses;
        the maps stay sinusoidal) – see :mod:`torqueforge.waveform`. ``i_A = Î·w(φ)``, B and C 120° / 240° later.

        ``kind``: "sine" (default), "block", "trapezoid", "harmonics" or "table" (None: keep; giving ``table`` /
        ``path`` or ``harmonics`` alone selects "table" / "harmonics").
        ``conduction_width`` β [° el.] (block, trapezoid: width of each half wave, 120° = brushless DC block),
        ``flat_top`` [° el.] (trapezoid).
        ``harmonics``: rows ``(order, amplitude [p.u. of the fundamental], phase [°])`` added to cos φ.
        ``table``: rows ``(θ [° el.], i_A [p.u. of Î])`` or ``(θ, i_A, i_B, i_C)`` over one period, linear between
        the points, periodic; two rows at the same θ make a step. ``path``: the table from a CSV file instead.

        >>> model.set_current_waveform("block", conduction_width=120)
        >>> model.set_current_waveform(table=[(0, 1), (60, 1), (60, 0), (120, 0), (120, -1), (240, -1), (240, 0),
        ...                                   (300, 0), (300, 1)])
        >>> model.set_current_waveform("sine")      # back to sinusoidal currents
        """
        from .waveform import CurrentWaveform, read_table

        if path is not None:
            if table is not None:
                raise ValueError("set_current_waveform: give a table or a path, not both")
            table = read_table(input_file(path))
        if kind is None:
            kind = "table" if table is not None else ("harmonics" if harmonics is not None else None)
        data = dict(self._inp.get("waveform_data") or {})
        if table is not None:
            data["table"] = [[float(x) for x in row] for row in table]
        if harmonics is not None:
            data["harmonics"] = [[float(x) for x in row] for row in harmonics]
        exc = dict(self._inp["excitation"])
        upd: dict = {}
        if kind is not None:
            upd["current_waveform"] = kind
        if conduction_width is not None:
            upd["waveform_conduction"] = conduction_width
        if flat_top is not None:
            upd["waveform_flat_top"] = flat_top
        trial = CurrentWaveform.from_values(exc | upd | {"waveform_table": data.get("table"),
                                                         "waveform_harmonics": data.get("harmonics")})
        if trial.kind != "sine":
            trial.check()
        with self._atomic():
            if upd:
                self.update(upd, "excitation")
            data = {k: v for k, v in data.items() if v}
            if data:
                self._inp["waveform_data"] = data
            else:
                self._inp.pop("waveform_data", None)
            self._changed()
        return self

    def current_waveform(self):
        """The current waveform of the single operating point (:class:`torqueforge.waveform.CurrentWaveform`:
        ``values(φ)`` in p.u. of Î, ``stats()`` – peak, rms, fundamental, THD –, ``describe()``)."""
        from .waveform import CurrentWaveform

        return CurrentWaveform.from_values(core.excitation_values(self._inp))

    def phase_currents(self, angle_el=None) -> tuple[np.ndarray, np.ndarray]:
        """``(φ [° el.], i (N, 3))``: the phase currents A, B, C of the single operating point over the phase angle
        of the current reference (default: one period in 1° steps) in A: Î (``phase_current``) × the waveform."""
        phi = np.arange(360.0) if angle_el is None else np.asarray(angle_el, dtype=float)
        amp = float(self._inp["excitation"].get("current_peak", 0.0))
        return phi, amp * self.current_waveform().values(phi)

    def radial_force_order(self) -> int:
        """Lowest spatial order r of the radial air-gap force waves of the slot/pole combination: gcd(Q, 2p)
        (:func:`torqueforge.winding.radial_force_order`; r = 1: unbalanced magnetic pull)."""
        from .winding import radial_force_order

        st = self._inp["stator"]
        return radial_force_order(int(st["N_slot"]), 2 * int(st["Zp"]))

    def set_field(self, **kw) -> Model:
        """EESM field winding: ``field_current`` (or ``field_current_density``)."""
        return self.update(kw, "field")

    def set_temperature(self, **kw) -> Model:
        return self.update(kw, "temperature")

    def set_cooling(self, **kw) -> Model:
        """Cooling tab (thermal model): coolants, housing, insulation, contacts, end space, mechanical losses and
        temperature limits, e.g. ``set_cooling(th_j_flow=10, th_j_inlet=60, th_lim_winding=155)``. Every key:
        ``torqueforge.thermal.params.COOLING_KEYS``. Live: no FEMM result becomes stale (the FE cross-section only
        when a conductivity or contact of the cross-section changes)."""
        return self.update(kw, "cooling")

    def set_operating(self, **kw) -> Model:
        """Operating point: ``speed``, ``dc_link_voltage``, ``max_speed``."""
        return self.update(kw, "operating")

    def set_load_profile(self, **kw) -> Model:
        """Load profile of the Operating Point tab: ``load_profile=True``, ``load_profile_source`` ("cycle", "duty",
        "import"), ``drive_cycle`` (a key of ``loadprofile.CYCLES`` or "custom"), the vehicle (``vehicle_mass``,
        ``gear_ratio``, ``wheel_radius``, …) or the duty type (``duty_type="S6"``, ``duty_speed``, ``duty_torque``,
        …), ``load_profile_time_step`` [s]. See :meth:`load_profile` and ``Results.profile_losses``."""
        return self.update(kw, "load_profile")

    def import_drive_cycle(self, path: str | None = None, *, time=None, speed_kmh=None, name: str | None = None,
                           source: str | None = None) -> Model:
        """Use a drive cycle from a CSV file (time [s], vehicle speed [km/h]) for the load profile
        (``drive_cycle="custom"``). With ``time`` [s] and ``speed_kmh`` the data are given directly – a model script
        carries them so (it runs without the file) – and ``path`` only names where they came from."""
        from .loadprofile import CYCLES, DriveCycle, read_cycle

        if time is None and speed_kmh is None:
            if path is None:
                raise ValueError("import_drive_cycle: give a CSV file or time and speed_kmh")
            path = path if path in CYCLES else input_file(path)  # (relative: from the folder of a running script)
            cyc = read_cycle(path)
        else:
            t, v = _series("import_drive_cycle", time=time, speed_kmh=speed_kmh)
            if np.any(np.diff(t) <= 0):
                raise ValueError("import_drive_cycle: the times must increase")
            if np.any(v < 0):
                raise ValueError("import_drive_cycle: negative vehicle speeds (reverse driving) are not supported")
            path = "" if path is None else (path if path in CYCLES else input_file(path))
            cyc = DriveCycle(name or "Imported cycle", t - t[0], v, path if source is None else source)
        self._inp.setdefault("load_data", {})["cycle"] = cyc.to_dict() | {"path": path}
        self._inp["load_profile"].update({"lp_source": "cycle", "lp_cycle": "custom"})
        self._changed()
        return self

    def import_load_profile(self, path: str | None = None, *, time=None, speed_rpm=None, torque=None,
                            name: str | None = None) -> Model:
        """Use a load profile from a CSV file (time [s], speed [rpm], torque [Nm]) (``load_profile_source="import"``).
        With ``time``, ``speed_rpm`` and ``torque`` the data are given directly (as a model script carries
        them); ``path`` then only names where they came from."""
        from .loadprofile import LoadProfile, read_profile

        if time is None and speed_rpm is None and torque is None:
            if path is None:
                raise ValueError("import_load_profile: give a CSV file or time, speed_rpm and torque")
            path = input_file(path)  # (relative: from the folder of a running script)
            prof = read_profile(path)
        else:
            t, n, tq = _series("import_load_profile", time=time, speed_rpm=speed_rpm, torque=torque)
            if np.any(np.diff(t) < 0) or t[-1] <= t[0]:
                raise ValueError("import_load_profile: the times must not decrease and must span a time")
            sign = np.where(n < 0, -1.0, 1.0)  # (as the CSV import: the reverse direction mirrored, quadrant kept)
            path = "" if path is None else input_file(path)
            prof = LoadProfile(name or "Imported load profile", t - t[0], np.abs(n), sign * tq, "import")
        self._inp.setdefault("load_data", {})["profile"] = prof.to_dict() | {"path": path}
        self._inp["load_profile"].update({"lp_source": "import"})
        self._changed()
        return self

    def load_profile(self):
        """The load profile of the inputs (``loadprofile.LoadProfile``: time, speed, torque of the machine) – also
        when it is not switched on (it is built as if it were)."""
        inp = dict(self._inp)
        inp["load_profile"] = dict(inp["load_profile"]) | {"lp_on": True}
        prof, note = core.load_profile_input(inp)
        if prof is None:
            raise ValueError(note or "No load profile.")
        return prof

    def export_load_profile(self, path: str, quantities=None) -> None:
        """Write :meth:`load_profile` as CSV: time and the ``quantities`` – None: time_s, speed_rpm, torque_Nm (what
        :meth:`import_load_profile` reads back); else keys of ``loadprofile.export_quantities`` without results
        (``vehicle_speed``, ``acceleration``, ``speed``, ``torque``, ``p_shaft``). The quantities of the efficiency
        map along the profile: ``Results.export_load_profile``."""
        from .loadprofile import write_profile

        write_profile(path, self.load_profile(), keys=quantities)

    def set_analyses(self, **kw) -> Model:
        return self.update(kw, "analyses")

    def set_calibration(self, **kw) -> Model:
        return self.update(kw, "calibration")

    def set_losses(self, **kw) -> Model:
        """The loss models (Loss Models tab): ``iron_loss_evaluation`` ("harmonic", "rainflow", "lavers") and
        ``lavers_factor``. The loss data of the laminations, magnets etc. stay with their materials (``set_material``),
        the loss calibration factors with ``set_calibration``."""
        return self.update(kw, "losses")

    def set_mechanical_losses(self, model: str = "estimate", *, curve=None, **kw) -> Model:
        """The mechanical losses (bearing friction, windage), a loss over the speed added to every total: ``model``
        "off" (the default of a new model), "estimate" (from the geometry: bearings after Palmgren with the bearing
        size from the shaft, windage of the air gap and the rotor end faces) or "table" (a loss curve). ``curve``: rows
        (speed [rpm], loss [W]) of the loss curve (:meth:`set_friction_curve`). Further keywords: ``bearings``,
        ``bearing_bore`` [mm] (0: from the shaft), ``bearing_friction_factor`` (Palmgren f_0), ``lubricant_viscosity``
        [mm²/s], ``windage_factor``. Live: no new run."""
        from .femm.friction import FRICTION_METHODS

        if model not in dict(FRICTION_METHODS):
            raise ValueError(f"Unknown mechanical-loss model {model!r}: one of {', '.join(dict(FRICTION_METHODS))}.")
        if curve is not None:
            self.set_friction_curve(curve)
        return self.set_losses(mechanical_losses=model, **kw)

    def set_friction_curve(self, rows) -> Model:
        """The loss curve of the mechanical losses: rows (speed [rpm], loss [W]), e.g. from a run-down test (used with
        ``set_mechanical_losses("table")``; linear in between, P(0) = 0 unless given, a power law above the last
        point). An empty list clears it."""
        table = []
        for i, r in enumerate(rows or ()):
            try:
                n, p = float(r[0]), float(r[1])
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"Loss curve, row {i + 1}: (speed [rpm], loss [W]) expected, got {r!r}.") from None
            if n < 0 or p < 0 or not (math.isfinite(n) and math.isfinite(p)):
                raise ValueError(f"Loss curve, row {i + 1}: speed and loss must be finite and not negative.")
            table.append([n, p])
        self._inp.setdefault("losses", {})["fw_table"] = sorted(table, key=lambda r: r[0])
        self._changed()
        return self

    @property
    def friction_curve(self) -> list[list[float]]:
        """The rows (speed [rpm], loss [W]) of the loss curve of the mechanical losses (empty: none)."""
        return [list(r) for r in (self._inp.get("losses") or {}).get("fw_table") or []]

    def mechanical_losses(self, speed_rpm):
        """The mechanical losses [W] of the current inputs at ``speed_rpm`` (scalar or array; 0 while off)."""
        out = core.friction_of(self._inp).power(np.asarray(speed_rpm, dtype=float))
        return float(out) if np.ndim(out) == 0 else out

    def set_iron_loss_method(self, method: str, *, lavers_factor: float | None = None) -> Model:
        """How the iron losses are evaluated from B(t): "harmonic" (Bertotti per harmonic, the default), "rainflow"
        (time domain, hysteresis from the minor loops by rainflow counting) or "lavers" (time domain, hysteresis of
        the major loop with Lavers' minor-loop correction, factor ``lavers_factor`` k_L ≈ 0.6 … 0.7). Live for the single
        operating point; the efficiency map is re-run (its loss integrals depend on it)."""
        from .femm.losses import IRON_LOSS_METHODS

        if method not in dict(IRON_LOSS_METHODS):
            raise ValueError(f"Unknown iron-loss method {method!r}: one of {', '.join(dict(IRON_LOSS_METHODS))}.")
        return self.set_losses(iron_loss_evaluation=method, **({} if lavers_factor is None else {"lavers_factor": lavers_factor}))

    def set_femm(self, **kw) -> Model:
        return self.update(kw, "femm")

    def set_material(self, group: str, **kw) -> Model:
        """Materials of one component, e.g. ``set_material("magnets", magnet_grade="N45")``; groups: :meth:`material_groups`."""
        return self.update(kw, group if group.startswith("materials.") else f"materials.{group}")

    def material_groups(self) -> list[str]:
        return [s.split(".", 1)[1] for s in self.sections() if s.startswith("materials.")]

    def set_display(self, **kw) -> Model:
        """Display options of the GUI (view mode, colours, …): stored with the project, no effect on results."""
        self._inp.setdefault("display", {}).update(kw)
        return self

    # ------------------------------------------------------------------------------------------ DXF import
    def import_dxf(self, path: str, part: str = "both", rotor: dict | None = None, stator: dict | None = None, *,
                   layers: list[str] | None = None, tolerance: float = 1e-3, **settings) -> Model:
        """Use the rotor and / or stator (``part``: "rotor", "stator", "both") of a DXF drawing [mm] instead of the
        parametric one. Every region gets its role from a point inside it, per part a dict role -> point or list of
        points: rotor roles "iron", "magnet", "coil" (field winding), "shaft", "wedge"; stator roles "iron", "coil",
        "wedge" – all other regions of the part are air. Rotated and mirrored copies of a marked region (the other
        poles / slots) are found by themselves; a magnet point may carry its magnetisation ``(x, y, angle [deg])``
        (else ``magnetisation``: "normal" – perpendicular to the magnet's long side, "parallel" – to the pole axis,
        "radial"; a north pole drives its flux outwards through the air gap). Pole and slot count, the pole axis
        (d-axis) and the slot axis are detected; ``settings`` override them: ``poles``, ``consequent_pole``,
        ``slots``, ``rotor_swap_axis``, ``stator_swap_axis``, ``rotor_outer``. ``layers``: only these DXF layers (default: all
        but construction lines); ``tolerance`` [mm]: line ends this close count as joined. The parametric part that
        stays is scaled to keep the air gap::

            m = Model().import_dxf("motor.dxf", "both",
                                   rotor={"iron": (30, 5), "magnet": [(52, 9), (52, -9)], "shaft": (0, 0)},
                                   stator={"iron": (110, 3), "coil": (85, 3)})
        """
        from .dxf_import import RegionPoint, import_dxf

        pts = []
        for name, spec in (("rotor", rotor), ("stator", stator)):
            for role, given in (spec or {}).items():
                for q in ([given] if isinstance(given[0], int | float) else given):
                    pts.append(RegionPoint(name, role, float(q[0]), float(q[1]),
                                           float(q[2]) if len(q) > 2 and q[2] is not None else None))
        path = input_file(path)  # (relative: from the folder of a running script)
        result = import_dxf(path, part, pts, layers=layers, tolerance=tolerance, **settings)
        for w in result["warnings"]:
            warnings.warn(w, UserWarning, stacklevel=2)
        from .dxf_import import from_dict

        made = {"settings": dict(settings), "layers": layers} | ({"tolerance": tolerance} if tolerance != 1e-3 else {})
        for p in ("rotor", "stator"):  # what the import was made from (project files, scripts, Edit Import…)
            if result.get(p) is not None:
                result[p] = from_dict(result[p].to_dict() | made)
        self.apply_import(result)
        return self

    def plot(self, path: str | None = None, *, full: bool = False, num_poles: int = 1, ax=None, dpi: int = 200,
             **options):
        """Draw the cross-section (``options``: see ``plotting.plot_machine``, e.g. ``show_legend=False``); saved to
        ``path`` (PNG/SVG/PDF) if given. Returns the matplotlib figure."""
        from matplotlib.figure import Figure

        from .plotting import plot_machine

        m = self.machine(full=full, num_poles=num_poles)
        fig = ax.figure if ax is not None else Figure(figsize=(8, 8), layout="constrained")
        ax = ax or fig.add_subplot()
        plot_machine(m, ax, **options)
        ax.set_title(f"{m.name} cross-section (Z_p = {m.params['Zp']}, N_slot = {m.params['N_slot']})")
        if path:
            fig.savefig(path, dpi=dpi)
        return fig

    def export_geometry(self, path: str, full: bool = False) -> None:
        """Cross-section as JSON (polygons as GeoJSON, FEMM block-label seed points) or, for a ``.dxf`` path, as a
        DXF drawing (one closed polyline per region outline, a layer per part and region, mm)."""
        if str(path).lower().endswith(".dxf"):
            from .dxf_export import write_dxf

            write_dxf(self.machine(full=full), path)
            return
        import json

        from .core import json_clean

        # the whole text first: an error leaves no half-written file (shapely geometry: GeoJSON, core.json_clean)
        text = json.dumps(json_clean(self.machine(full=full).to_dict()), indent=1)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)


    def set_mtpa_current_angle(self) -> float:
        """"Set γ to operating point" of the GUI: the MTPA current angle at Î_max from the current angle sweep (or the
        flux maps) of the results becomes the current angle γ of the operating point (``current_angle_reference`` =
        "dq"). Returns γ [° el.]. The current angle is a model input: results that depend on it need a new run."""
        r = self.results
        if r is None:
            raise ValueError("No results for the current inputs – run the torque–speed estimate or the flux maps first.")
        gamma = round(r.mtpa_current_angle(), 1)
        self.set_excitation(angle_ref="dq", current_angle=gamma)
        return gamma

    def close(self) -> None:
        """Close the FEMM window of the last run and the TorqueForge window (if shown)."""
        super().close()
        if self._gui is not None:
            self._gui.close()
            self._gui = None

    # ------------------------------------------------------------------------------------------ files
    def save(self, path: str) -> str:
        """Save the model: ``.tqf`` project with all inputs and the results (opens in the GUI), or – by the
        suffix – a model script ``.py`` / ``.m`` (inputs only)."""
        if path.lower().endswith((".py", ".m")):
            return self.export_script(path)
        return super().save(path)

    def to_script(self, language: str = "python") -> str:
        """The model as a script: ``"python"`` or ``"matlab"`` (MATLAB through its Python interface)."""
        from .scripting import matlab_script, python_script

        return (matlab_script if language.lower() in ("matlab", "m") else python_script)(self.inputs)

    def export_script(self, path: str, language: str | None = None) -> str:
        """Write the model as a script (``.py``: Python, ``.m``: MATLAB; by the suffix unless ``language``)."""
        from .scripting import write_script

        return write_script(path, self.inputs, language)

    # ------------------------------------------------------------------------------------------ visible mode
    @property
    def visible(self) -> bool:
        """True while the TorqueForge window shows this model (it follows every change of the script)."""
        return self._gui is not None

    @visible.setter
    def visible(self, on: bool) -> None:
        if on and self._gui is None:
            self._gui = _Gui()
            self._gui.push(self)
            self._gui_unsub = self.subscribe(lambda _what: self._gui.push(self) if self._gui is not None else None)
        elif not on and self._gui is not None:
            if self._gui_unsub is not None:
                self._gui_unsub()
                self._gui_unsub = None
            self._gui.close()
            self._gui = None

    def show(self, block: bool = True) -> Model:
        """Show the model in the TorqueForge window. ``block=True`` waits until the window is closed and then takes
        over everything changed or solved in it (the script continues with the GUI state)."""
        self.visible = True
        if block:
            self._gui.exec()
            self._pull_gui()
            self._gui.close()
            self._gui = None
        return self

    def _pull_gui(self) -> None:
        inputs, study, done = self._gui.pull()
        self._inp = core.complete(inputs)
        self.set_stored(study, done)
        self._derived_cache = None



# ---------------------------------------------------------------------------------------------- visible mode
class _Gui:
    """The TorqueForge window following a scripted model."""

    def __init__(self):
        from PySide6.QtWidgets import QApplication

        from .gui import theme
        from .gui.app import MainWindow
        from .gui.window_common import _settings, app_icon

        self.app = QApplication.instance() or QApplication(sys.argv[:1] or ["torqueforge"])
        self.app.setApplicationName("TorqueForge")
        self.app.setOrganizationName("TorqueForge")
        self.app.setWindowIcon(app_icon())
        theme.apply(self.app, _settings().value("theme", "system"))
        self.win = MainWindow()
        self.win.show()
        self.app.processEvents()

    def push(self, model: Model) -> None:
        w = self.win
        w._apply_inputs(model.inputs)
        if model._study is not None and model._sig == core.signature_of(model._inp):
            # every stored part: the window shows the current ones, the stale ones with the notice
            w._set_stored(model._study, dict(model._done), ("Results from the script", "ok"),
                          result_inputs=model.result_inputs)
        self.app.processEvents()

    def pull(self) -> tuple[dict, object, dict]:
        w = self.win
        inputs = w._collect_inputs()
        current = w._stored is not None and w._results_sig == w._result_signature()
        return inputs, (w._stored[0] if current else None), dict(w._stored[1]) if current else {}

    def exec(self) -> None:
        from PySide6.QtCore import QEventLoop

        loop = QEventLoop()
        self.win.destroyed.connect(loop.quit)
        orig = self.win.closeEvent

        def on_close(event, orig=orig):
            orig(event)
            if event.isAccepted():
                loop.quit()

        self.win.closeEvent = on_close
        if self.win.isVisible():
            loop.exec()

    def close(self) -> None:
        try:
            self.win.close()
            self.app.processEvents()
        except RuntimeError:  # already deleted
            pass
