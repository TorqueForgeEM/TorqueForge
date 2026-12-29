"""Transient rotation studies: the time-stepping counterpart of ``torqueforge.femm.runner.sweep``.

:func:`run_rotation` steps whole electrical periods at constant speed until the steady state is reached and returns
a :class:`TransientSweep` – a :class:`torqueforge.femm.runner.SweepResult` of the last period (so every analysis of
TorqueForge that reads a rotation works with it) plus the transient data (``sweep.transient``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from torqueforge.femm.model import FemmModel
from torqueforge.femm.runner import FemmResult, SweepResult, rotate_rotor_nodes
from torqueforge.waveform import model_half_wave
from torqueforge.winding import PHASE_NAMES

from .machine import KINDS, MM, ConductorData, Machine, build_conductors, build_machine
from .solver import Feed, RunLog, Simulator, fundamental, run_periods

FEEDS = ("current", "voltage_auto", "voltage")
STEPS_PER_HARMONIC = 48  # time steps per period of the slot harmonic (SPMSM: eddy-current loss 1 … 2.5 % above
# the time-step limit; 24 steps: 6 … 11 %, BDF2 converges with the second order)
MAX_AUTO_SUBSTEPS = 16
DEFAULT_SHAFT_SIGMA = 4.0  # [MS/m] structural steel
COPPER_STEPS_PER_PERIOD = 240  # AC losses, method C (transient): time steps per electrical period at least (48 per
# period of the 5th harmonic)
AC_SAMPLES_PER_PERIOD = 96  # AC losses, methods A/B/B+: time steps per period of the run without conductor eddy
# currents at least – the harmonics up to the 47th (48 samples are usually enough)
AC_METHODS = ("off", "transient", "hybrid", "submodel", "iterated")


@dataclass
class TransientSettings:
    """Settings of a transient run (the GUI: Analyses tab, solver "transient")."""

    feed: str = "current"  # "current" | "voltage_auto" (the fundamental of the voltage the set currents need) | "voltage"
    voltage_peak: float = 0.0  # phase voltage amplitude [V] ("voltage")
    voltage_angle_deg: float = 0.0  # of the phase-A voltage relative to the phase-A current reference [° el.]
    l_end_mh: float = 0.0  # end-winding leakage inductance per phase [mH] (2D has no end windings)
    substeps: int = 0  # time steps per rotor position (0: automatic – 1 without eddy-current regions, else about
    # STEPS_PER_HARMONIC per period of the slot harmonic in the rotor frame, see :func:`auto_substeps`)
    min_periods: int = 2
    max_periods: int = 12  # current feed
    max_voltage_periods: int = 40  # voltage feed (the currents settle with L/R)
    tol: float = 2e-3  # steady state: largest period-to-period change of torque, ψ, currents, eddy power
    eddy: bool = True  # eddy currents in magnets, sleeve, wedges, shaft, solid iron
    mesh_scale: float = 1.0  # × the FEMM mesh sizes of the block labels
    ac_method: str = "off"  # AC losses of the stator conductors (resolved): off | transient (C) | hybrid (A) |
    # submodel (B) | iterated (B+), see :mod:`.ac_losses`
    ac_tol: float = 1e-3  # B+: relative change of the loss between two iterations
    ac_max_iter: int = 8

    def key(self) -> tuple:
        """Fingerprint (results of other settings are not reused)."""
        return tuple(sorted(self.__dict__.items()))


@dataclass
class TransientInfo:
    """Transient data of a run (``TransientSweep.transient``)."""

    settings: TransientSettings
    feed: str  # "current" | "voltage" (what the last period ran with)
    speed_rpm: float
    step_deg: float  # time step [deg mech.]
    dt: float  # [s]
    positions: int  # output positions per electrical period
    substeps: int
    log: RunLog  # periods, period-to-period change, converged
    conductors: ConductorData  # σ used [S/m]
    # every time step of the last period (states n_start … n_start + positions·substeps − 1)
    time_s: np.ndarray
    rotor_angle_mech: np.ndarray
    torque: np.ndarray
    flux_linkage: np.ndarray  # (S, 3)
    currents: np.ndarray  # (S, 3)
    voltages: np.ndarray  # (S, 3) phase voltages [V] (current feed: what the currents need, with R and L_end)
    eddy_power: np.ndarray  # (S, len(KINDS)) [W] whole machine
    kinds: tuple = KINDS
    # conductors (eddy-current regions) of the mesh
    cond_elements: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    cond_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    cond_sigma: np.ndarray = field(default_factory=lambda: np.zeros(0))
    j_cond: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # (S, K) element-mean J [A/m²]
    p_cond: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (K,) mean ∫J²/σ dA per element [W/m]
    conductor_info: dict = field(default_factory=dict)
    voltage_peak: float = math.nan  # of the voltage feed [V]
    voltage_angle_deg: float = math.nan
    r_phase: float = 0.0
    l_end: float = 0.0
    connection: str = "star"
    current_feed_periods: int = 0  # periods with current feed before a voltage feed started
    mesh: dict = field(default_factory=dict)
    newton_steps: int = 0
    seconds: float = 0.0
    ac: object = None  # :class:`~torqueforge_transient.ac_losses.AcResult` (resolved conductors)
    p_in: np.ndarray | None = None  # (S,) power into the resolved conductors (method C) [W]
    winding: object = None  # :class:`~torqueforge_transient.ac_winding.WindingDetail` used

    @property
    def eddy_mean(self) -> dict[str, float]:
        """Mean eddy-current loss per region over the period [W] (2D, whole machine)."""
        m = self.eddy_power.mean(axis=0) if len(self.eddy_power) else np.zeros(len(self.kinds))
        return {k: float(v) for k, v in zip(self.kinds, m, strict=True) if v > 0}

    def energy_balance(self, model: FemmModel) -> dict:
        """Mean powers over the period: electrical input Σ i·dψ/dt, mechanical T·ω, eddy currents [W] – the field
        energy returns to its start value, so input = mechanical + eddy (+ the discretisation error)."""
        omega = self.speed_rpm / 60 * 2 * math.pi
        p_mech = float(self.torque.mean() * omega)
        p_eddy = float(self.eddy_power.sum(axis=1).mean())
        out = {"mechanical": p_mech, "eddy": p_eddy, "electrical": math.nan, "error": math.nan}
        if model.excitation.get("mode", "turns_current") == "turns_current":
            dpsi = _periodic_derivative(self.flux_linkage, self.dt)
            p_el = float(np.mean(np.sum(self.currents * dpsi, axis=1)))
            if self.p_in is not None and len(self.p_in) and np.all(np.isfinite(self.p_in)):
                p_el = float(np.mean(self.p_in))  # resolved conductors: what they take from the circuit
            scale = max(abs(p_el), abs(p_mech), p_eddy, 1e-12)
            out |= {"electrical": p_el, "error": (p_el - p_mech - p_eddy) / scale}
        return out


def _periodic_derivative(x: np.ndarray, dt: float) -> np.ndarray:
    """d/dt of samples over one period (spectral: exact for the resolved harmonics)."""
    n = len(x)
    spec = np.fft.rfft(x, axis=0)
    k = np.arange(spec.shape[0])
    w = 2j * math.pi * k / (n * dt)
    if n % 2 == 0:
        w[-1] = 0.0
    return np.fft.irfft(spec * w[:, None], n=n, axis=0)


class TransientSweep(SweepResult):
    """A :class:`SweepResult` of the last (steady-state) period of a transient run; ``transient`` holds the time
    steps, eddy currents and settings. The speed is that of the run (the field depends on it): setting
    ``speed_rpm`` later (live evaluation) is recorded as ``requested_speed_rpm`` and does not change the results."""

    transient: TransientInfo

    @property
    def speed_rpm(self) -> float:
        return self.__dict__["_run_speed"]

    @speed_rpm.setter
    def speed_rpm(self, value: float) -> None:
        if "_run_speed" not in self.__dict__:
            self.__dict__["_run_speed"] = float(value)
        self.__dict__["requested_speed_rpm"] = float(value)

    @property
    def speed_mismatch(self) -> bool:
        return abs(self.__dict__.get("requested_speed_rpm", self.speed_rpm) - self.speed_rpm) > 1e-6 * max(
            1.0, self.speed_rpm)


# ---------------------------------------------------------------------------------------------- project files
PROJECT_CLASSES = {
    "torqueforge_transient.study": ("TransientSweep", "TransientInfo", "TransientSettings"),
    "torqueforge_transient.solver": ("RunLog",),
    "torqueforge_transient.machine": ("ConductorData",),
    "torqueforge_transient.ac_losses": ("AcResult",),
    "torqueforge_transient.ac_winding": ("WindingDetail",),
    "torqueforge.femm.magnet_losses": ("MagnetLayout",),
}


def register_project_classes() -> None:
    """Allow the transient results in TorqueForge project files (``torqueforge.project.RESULT_CLASSES`` is the
    whitelist of the classes a results block may contain). Without this package such a project still opens; only
    its results are dropped (as for any result class the program does not know)."""
    from torqueforge import project

    for module, names in PROJECT_CLASSES.items():
        have = project.RESULT_CLASSES.get(module, ())
        project.RESULT_CLASSES[module] = tuple(dict.fromkeys((*have, *names)))


# ---------------------------------------------------------------------------------------------- run
def conductor_data(*, magnet_sigma_ms_m: float = 0.0, magnet_segments: int = 1, sleeve_sigma_ms_m: float = 0.0,
                   wedge_sigma_ms_m: float = 0.0, shaft_sigma_ms_m: float = DEFAULT_SHAFT_SIGMA,
                   solid_iron: bool = True) -> ConductorData:
    return ConductorData(magnet=magnet_sigma_ms_m * 1e6, magnet_segments=max(1, int(magnet_segments)),
                         sleeve=sleeve_sigma_ms_m * 1e6, wedge=wedge_sigma_ms_m * 1e6, shaft=shaft_sigma_ms_m * 1e6,
                         solid_iron=solid_iron)


def shaft_conductivity(values: dict) -> float:
    """Conductivity of the shaft [MS/m] from the Materials tab: 0 for the non-magnetic (air) shaft, the database
    value for a database solid, else the entered ``shaft_sigma`` (FEMM's 1010 steel)."""
    shaft = values.get("shaft", "Air") or "Air"
    if shaft == "Air":
        return 0.0
    from torqueforge import materials as matdb

    solid = matdb.solids().get(shaft)
    if solid is not None:
        return float(solid.conductivity_ms_m)
    return float(values.get("shaft_sigma", DEFAULT_SHAFT_SIGMA))


def conductor_data_from_materials(values: dict, settings: TransientSettings) -> ConductorData:
    """Conductivities of the Materials tab (the magnet, sleeve and wedge loss data of TorqueForge, the shaft)."""
    from torqueforge.femm.settings import magnet_loss_data, sleeve_loss_data, wedge_loss_data

    if not settings.eddy:
        return ConductorData(solid_iron=False)
    mg, sl, wd = magnet_loss_data(values), sleeve_loss_data(values), wedge_loss_data(values)
    return conductor_data(magnet_sigma_ms_m=mg.conductivity_ms_m, magnet_segments=mg.segments_width,
                          sleeve_sigma_ms_m=sl.conductivity_ms_m, wedge_sigma_ms_m=wd.conductivity_ms_m,
                          shaft_sigma_ms_m=shaft_conductivity(values), solid_iron=True)


def has_eddy_regions(model: FemmModel, cdata: ConductorData) -> bool:
    """The model has a region the conductivities ``cdata`` make conducting."""
    from torqueforge.femm.model import MAGNET_GROUP, SLEEVE_GROUP, WEDGE_GROUP

    from .machine import solid_conductivity

    groups = {lb.group for lb in model.sketch.labels}
    mats = {lb.material for lb in model.sketch.labels}
    return bool((cdata.magnet > 0 and MAGNET_GROUP in groups) or (cdata.sleeve > 0 and SLEEVE_GROUP in groups)
                or (cdata.wedge > 0 and WEDGE_GROUP in groups)
                or (cdata.shaft > 0 and "Shaft" in mats and model.materials.get("Shaft", {}).get("library") != "Air")
                or (cdata.solid_iron and any(solid_conductivity(model.materials.get(n, {})) > 0
                                             for n in ("Rotor iron", "Stator iron") if n in mats)))


def auto_substeps(model: FemmModel, positions: int, cdata: ConductorData) -> int:
    """Time steps per output position: 1 without eddy currents (the transient is then a sequence of magnetostatic
    solutions), else enough for STEPS_PER_HARMONIC steps per period of the slot harmonic seen by the rotor
    (order Q/p of the electrical frequency). BDF2 overestimates the rate of a harmonic resolved by n steps per
    period (5 steps: +31 %); the losses also contain the multiples of the slot harmonic, so the margin is large
    (24 steps per slot harmonic +6 … 11 %, 48 steps +1 … 2.5 %)."""
    if not has_eddy_regions(model, cdata):
        return 1
    order = max(1.0, (model.slots or 0) / max(model.pole_pairs, 1))
    return int(min(MAX_AUTO_SUBSTEPS, max(1, math.ceil(STEPS_PER_HARMONIC * order / positions - 1e-9))))


def run_rotation(model: FemmModel, *, steps_per_60: int = 16, speed_rpm: float = 3000.0, scale: float = 1.0,
                 settings: TransientSettings | None = None, conductors: ConductorData | None = None,
                 r_phase: float = 0.0, connection: str = "star", label: str = "transient",
                 progress: Callable[[str], None] | None = None, should_stop: Callable[[], bool] | None = None,
                 machine: Machine | None = None, winding=None) -> TransientSweep:
    """Transient rotation at ``speed_rpm`` with the currents of the Operating Point (× ``scale``; 0: open circuit)
    or – ``settings.feed`` "voltage…" – the phase voltage. ``steps_per_60`` rotor positions per 60° el. are the
    output positions (× ``settings.substeps`` time steps). Returns the last (steady-state) electrical period.

    ``settings.ac_method`` other than "off": the stator conductors are resolved as ``winding`` (a
    :class:`~torqueforge_transient.ac_winding.WindingDetail`) and their AC losses computed with that method
    (``sweep.transient.ac``)."""
    st = settings or TransientSettings()
    if st.feed not in FEEDS:
        raise ValueError(f"Unknown feed {st.feed!r} (one of {FEEDS}).")
    if st.ac_method not in AC_METHODS:
        raise ValueError(f"Unknown AC-loss method {st.ac_method!r} (one of {AC_METHODS}).")
    if st.ac_method != "off":
        if winding is None:
            raise ValueError("AC losses need the resolved winding (WindingDetail).")
        return _run_ac(model, steps_per_60=steps_per_60, speed_rpm=speed_rpm, scale=scale, st=st,
                       conductors=conductors, r_phase=r_phase, connection=connection, label=label, progress=progress,
                       should_stop=should_stop, winding=winding)
    say = progress or (lambda _m: None)
    t0 = time.perf_counter()
    p = model.pole_pairs
    positions = max(3, round(6 * steps_per_60))
    cdata = conductors if conductors is not None else ConductorData(solid_iron=False)
    if not st.eddy:
        cdata = ConductorData(solid_iron=False)
    substeps = int(st.substeps) if st.substeps and st.substeps > 0 else auto_substeps(model, positions, cdata)
    step_deg = 360.0 / (positions * p * substeps)
    say(f"{label}: meshing (sliding air-gap band)…")
    mach = machine or build_machine(model, step_deg, mesh_scale=st.mesh_scale)
    cond, cinfo = build_conductors(mach, cdata)
    l_end = st.l_end_mh * 1e-3
    feed = Feed("current", scale=scale, r_phase=r_phase, l_end=l_end, connection=connection)
    sim = Simulator(mach, cond, speed_rpm=speed_rpm, step_deg=step_deg, feed=feed)
    say(f"{label}: magnetostatic start solution…")
    sim.start()
    half = model_half_wave(model, scale)
    period, log = run_periods(sim, positions, substeps, min_periods=st.min_periods, max_periods=st.max_periods,
                              tol=st.tol, half_wave=half, progress=progress, should_stop=should_stop, label=label)
    kind = "current"
    u_peak, u_angle = math.nan, math.nan
    cur_periods = 0
    voltage = st.feed != "current" and scale != 0.0
    if voltage:
        if model.excitation.get("mode", "turns_current") != "turns_current":
            raise ValueError("Voltage feed needs the excitation 'turns and current' (Operating Point tab).")
        cur_periods = log.periods
        if st.feed == "voltage_auto":
            phases = np.array([sim.phase_el(round(r.t / sim.dt)) for r in period.records])
            ua = np.array([r.voltages[0] for r in period.records])
            ph = fundamental(ua, phases)
            u_peak, u_angle = abs(ph), math.degrees(math.atan2(ph.imag, ph.real))
        else:
            u_peak, u_angle = float(st.voltage_peak), float(st.voltage_angle_deg)
        say(f"{label}: voltage feed Û = {u_peak:.1f} V, {u_angle:+.1f}° el. …")
        sim.feed = replace(feed, kind="voltage", voltage_peak=u_peak, voltage_angle_deg=u_angle)
        log.converged = False
        period, log = run_periods(sim, positions, substeps, min_periods=st.min_periods,
                                  max_periods=st.max_voltage_periods, tol=st.tol, half_wave=half, progress=progress,
                                  should_stop=should_stop, label=label + " (voltage feed)", log=log)
        kind = "voltage"
    return _sweep(model, mach, sim, cond, cinfo, period, log, st, cdata, positions, substeps, speed_rpm, scale, kind,
                  u_peak, u_angle, r_phase, l_end, connection, cur_periods, time.perf_counter() - t0)


def _run_ac(model, *, steps_per_60, speed_rpm, scale, st, conductors, r_phase, connection, label, progress,
            should_stop, winding) -> TransientSweep:
    """A rotation with resolved stator conductors and their AC losses (``st.ac_method``)."""
    from . import ac_losses as acl

    say = progress or (lambda _m: None)
    t0 = time.perf_counter()
    p = model.pole_pairs
    positions = max(3, round(6 * steps_per_60))
    cdata = conductors if conductors is not None else ConductorData(solid_iron=False)
    if not st.eddy:
        cdata = ConductorData(solid_iron=False)
    wd = winding
    if wd.l_end_phase == 0.0 and st.l_end_mh:
        wd = replace(wd, l_end_phase=st.l_end_mh * 1e-3)
    f1 = speed_rpm / 60.0 * p
    omega = 2 * math.pi * f1
    method = st.ac_method
    if method == "transient":
        cdata = replace(cdata, copper=wd.sigma)
        auto = max(auto_substeps(model, positions, cdata), math.ceil(COPPER_STEPS_PER_PERIOD / positions - 1e-9))
    else:
        cdata = replace(cdata, copper=0.0)
        auto = max(auto_substeps(model, positions, cdata), math.ceil(AC_SAMPLES_PER_PERIOD / positions - 1e-9))
    substeps = int(st.substeps) if st.substeps and st.substeps > 0 else auto
    step_deg = 360.0 / (positions * p * substeps)
    say(f"{label}: meshing with resolved conductors…")
    mach = build_machine(model, step_deg, mesh_scale=st.mesh_scale, winding=wd, f1_hz=f1)
    cond, cinfo = build_conductors(mach, cdata)
    feed = Feed("current", scale=scale, r_phase=0.0 if method == "transient" else r_phase,
                l_end=st.l_end_mh * 1e-3, connection=connection)
    half = model_half_wave(model, scale)
    probe = acl.probe_nodes(mach)

    warm: list = []

    def run(source=None, sub_label=""):
        override = None if source is None else (lambda n: source(n * step_deg_s))
        sim = Simulator(mach, cond, speed_rpm=speed_rpm, step_deg=step_deg, feed=feed,
                        copper_unknowns=cinfo.get("copper_unknowns") if method == "transient" else None,
                        source_override=override, probe=None if method == "transient" else probe,
                        warm=warm if not len(cond) else None, keep_states=method == "iterated" and not len(cond))
        sim.start()
        if not len(cond):  # a sequence of magnetostatic solutions has no memory: the first period is the steady one
            period, log = run_periods(sim, positions, substeps, min_periods=1, max_periods=1, tol=st.tol,
                                      half_wave=False, progress=progress, should_stop=should_stop,
                                      label=label + sub_label)
            log.converged = True
            if period.states:  # Newton start of the next iteration (B+), step by step
                warm[:] = [period.states[(k - round(period.records[0].t / sim.dt)) % len(period.states)]
                           for k in range(len(period.states))]
            return sim, period, log
        period, log = run_periods(sim, positions, substeps, min_periods=st.min_periods, max_periods=st.max_periods,
                                  tol=st.tol, half_wave=half, progress=progress, should_stop=should_stop,
                                  label=label + sub_label)
        return sim, period, log

    step_deg_s = math.radians(step_deg) / (speed_rpm / 60.0 * 2 * math.pi)  # time step [s]
    if st.feed != "current" and scale != 0.0 and method != "transient":
        raise ValueError("AC losses with voltage feed: only with the method C (transient).")
    sim, period, log = run(sub_label=" (resolved conductors)")
    kind, u_peak, u_angle, cur_periods = "current", math.nan, math.nan, 0
    if method == "transient":
        if st.feed != "current" and scale != 0.0:
            cur_periods = log.periods
            if st.feed == "voltage_auto":
                phases = np.array([sim.phase_el(round(r.t / sim.dt)) for r in period.records])
                ph = fundamental(np.array([r.voltages[0] for r in period.records]), phases)
                u_peak, u_angle = abs(ph), math.degrees(math.atan2(ph.imag, ph.real))
            else:
                u_peak, u_angle = float(st.voltage_peak), float(st.voltage_angle_deg)
            say(f"{label}: voltage feed Û = {u_peak:.1f} V, {u_angle:+.1f}° el. …")
            sim.feed = replace(feed, kind="voltage", voltage_peak=u_peak, voltage_angle_deg=u_angle)
            log.converged = False
            period, log = run_periods(sim, positions, substeps, min_periods=st.min_periods,
                                      max_periods=st.max_voltage_periods, tol=st.tol, half_wave=half,
                                      progress=progress, should_stop=should_stop, label=label + " (voltage feed)",
                                      log=log)
            kind = "voltage"
        ac = acl.from_transient(mach, cond, cinfo, period, time.perf_counter() - t0)
    else:
        first = acl.global_from_period(mach, period, omega, probe)
        if method == "hybrid":
            ac = acl.hybrid(mach, first)
        elif method == "submodel":
            ac = acl.submodel(mach, first)
        else:
            state = {}

            def run_global(source):
                s_, per_, log_ = run(source, sub_label=" (B+ iteration)")
                state["last"] = (s_, per_, log_)
                return acl.global_from_period(mach, per_, omega, probe), None

            ac, _ = acl.iterated(mach, run_global, first, tol=st.ac_tol, max_iter=st.ac_max_iter, say=say)
            if "last" in state:
                sim, period, log = state["last"]
        ac.seconds = time.perf_counter() - t0
    sw = _sweep(model, mach, sim, cond, cinfo, period, log, st, cdata, positions, substeps, speed_rpm, scale, kind,
                u_peak, u_angle, r_phase, st.l_end_mh * 1e-3, connection, cur_periods, time.perf_counter() - t0)
    sw.transient.ac = ac
    sw.transient.winding = wd
    if method == "transient":
        sw.transient.p_in = np.array([r.p_in for r in period.records])
    return sw


def _sweep(model, mach: Machine, sim: Simulator, cond, cinfo, period, log, st, cdata, positions, substeps, speed_rpm,
           scale, kind, u_peak, u_angle, r_phase, l_end, connection, cur_periods, seconds) -> TransientSweep:
    recs = period.records
    out_recs = recs[::substeps]
    outs = period.outputs
    base_out = outs[0]
    r0 = out_recs[0]
    sym = model.symmetry
    groups, tri = mach.groups, mach.tri
    nodes0 = mach.nodes_mm
    ang, br, bt = sim.gap_field(base_out.a_nodes.astype(float))
    base = FemmResult(
        torque_nm=float(r0.torque), flux_linkage=[float(x) for x in r0.psi],
        flux_linkage_per_turn=model.excitation.get("mode", "turns_current") == "current_density",
        gap_angle_deg=ang, gap_br=br, gap_bt=bt,
        nodes=rotate_rotor_nodes(nodes0, tri, groups, r0.rotor_angle), elements=tri, element_groups=groups,
        b_elements=np.hypot(base_out.b_vec[:, 0], base_out.b_vec[:, 1]), n_elements=len(tri),
        solve_seconds=seconds, fem_file="", model=model,
        info={"symmetry": sym.description, "phases": PHASE_NAMES, "solver": "transient", "mesh": mach.info},
        nodes_unrotated=nodes0, element_areas=mach.geo.area / MM**2, element_centroids=mach.geo.centroid / MM,
        b_vectors=base_out.b_vec, a_elements=base_out.a_el, h_vectors=base_out.h_vec, mu_elements=base_out.mu,
        j_elements=base_out.j_el,
        field_flux_linkage=None if mach.coils.field_psi is None else float(r0.psi_field))
    has_field = mach.coils.field_psi is not None
    info = TransientInfo(
        settings=st, feed=kind, speed_rpm=speed_rpm, step_deg=sim.step_deg, dt=sim.dt, positions=positions,
        substeps=substeps, log=log, conductors=cdata,
        time_s=np.array([r.t for r in recs]), rotor_angle_mech=np.array([r.rotor_angle for r in recs]),
        torque=np.array([r.torque for r in recs]), flux_linkage=np.array([r.psi for r in recs]),
        currents=np.array([r.currents for r in recs]), voltages=np.array([r.voltages for r in recs]),
        eddy_power=np.array([r.eddy_power for r in recs]), kinds=KINDS,
        cond_elements=cond.elements, cond_kind=cond.kind, cond_sigma=cond.sigma,
        j_cond=np.array(period.j_cond) if len(cond) else np.zeros((len(recs), 0)),
        p_cond=(period.p_cond / len(recs)) if period.p_cond is not None else np.zeros(len(cond)),
        conductor_info=cinfo, voltage_peak=u_peak, voltage_angle_deg=u_angle, r_phase=r_phase, l_end=l_end,
        connection=connection, current_feed_periods=cur_periods, mesh=mach.info, newton_steps=sim.newton_total,
        seconds=seconds)
    sw = TransientSweep(
        base=base,
        angle_el=np.arange(positions) * 360.0 / positions,
        rotor_angle_mech=np.array([r.rotor_angle for r in out_recs]),
        torque=np.array([r.torque for r in out_recs]),
        flux_linkage=np.array([r.psi for r in out_recs]),
        currents=np.array([r.currents for r in out_recs]),
        current_unit=sim.current_unit,
        b_steps=[np.hypot(o.b_vec[:, 0], o.b_vec[:, 1]) for o in outs],
        b_vec_steps=[o.b_vec for o in outs],
        span_el=360.0,
        speed_rpm=speed_rpm,
        solve_seconds=seconds,
        a_steps=[o.a_el for o in outs],
        field_flux_linkage=np.array([r.psi_field for r in out_recs]) if has_field else None,
        h_vec_steps=[o.h_vec for o in outs],
        j_steps=[o.j_el for o in outs],
        connection=connection,
    )
    sw.transient = info
    return sw
