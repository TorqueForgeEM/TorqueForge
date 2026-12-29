"""Send a :class:`FemmModel` to FEMM 5, solve it and extract the results."""

from __future__ import annotations

import collections
import copy
import dataclasses
import itertools
import math
import os
import socket
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..waveform import waveform_of
from ..winding import PHASE_NAMES
from .model import (
    DEFAULT_SOLVER,
    MAGNET_GROUP,
    OUTER_SIDE_SUFFIX,
    ROTOR_GROUPS,
    SLEEVE_GROUP,
    FemmModel,
    phase_current_factors,
)


@dataclass
class FemmResult:
    torque_nm: float
    flux_linkage: list[float]  # per phase [Wb] (per turn of one coil side for J excitation)
    flux_linkage_per_turn: bool
    gap_angle_deg: np.ndarray
    gap_br: np.ndarray
    gap_bt: np.ndarray
    nodes: np.ndarray  # (N, 2) mm, rotor nodes already rotated to the rotor position
    elements: np.ndarray  # (M, 3) 0-based node indices
    element_groups: np.ndarray
    b_elements: np.ndarray  # (M,) |B| [T]
    n_elements: int
    solve_seconds: float
    fem_file: str
    model: FemmModel
    info: dict = field(default_factory=dict)
    nodes_unrotated: np.ndarray | None = None  # mesh nodes as solved (rotor at 0°)
    element_areas: np.ndarray | None = None  # [mm²]
    element_centroids: np.ndarray | None = None  # (M, 2) [mm], rotor at 0°
    b_vectors: np.ndarray | None = None  # (M, 2) (B_x, B_y) per element [T]
    a_elements: np.ndarray | None = None  # (M,) vector potential A_z per element [Wb/m] (flux lines)
    h_vectors: np.ndarray | None = None  # (M, 2) (H_x, H_y) per element [A/m]
    mu_elements: np.ndarray | None = None  # (M,) relative permeability per element (secant B/μ0H in steel)
    j_elements: np.ndarray | None = None  # (M,) current density J_z per element [A/mm²]
    field_flux_linkage: float | None = None  # flux linkage of the whole field winding [Wb] (EESM)


AUTO_MAX_INSTANCES = 20  # automatic number of parallel FEMM processes (capped by the CPU count)
MAX_RESTARTS = 1  # new FEMM processes per instance after its process ended during a run
MAX_JOB_CRASHES = 2  # a solution whose FEMM process ended this often is not tried again (it makes FEMM crash)
_PORT_LOCK = threading.Lock()


class FemmLostError(ConnectionError):
    """FEMM processes ended during a run (crashed, killed, out of memory, closed) and the others could not finish it."""


def instance_lost(e: BaseException) -> bool:
    """``e`` says the FEMM process of a session ended: the connection was reset or closed (WinError 10053/10054,
    broken pipe) or pyfemm lost it."""
    if isinstance(e, ConnectionError):
        return True
    if isinstance(e, OSError) and getattr(e, "winerror", None) in (10053, 10054, 10057, 10058):
        return True
    return isinstance(e, RuntimeError) and str(e).startswith(("Connection to FEMM lost", "Not connected to FEMM"))
_STUDY_IDS = itertools.count(1)
_USED_PORTS: set[int] = set()


def _free_port() -> int:
    """A free local TCP port, never handed out twice (sessions may start in parallel threads)."""
    with _PORT_LOCK:
        while True:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            if port not in _USED_PORTS:
                _USED_PORTS.add(port)
                return port


def open_session(headless: bool = True, solver: str = DEFAULT_SOLVER):
    """A field-solver session: a FEMM process (``solver`` "femm") or TorqueForge's own solver ("own"), which takes the
    same commands and gives the same results (:mod:`torqueforge.femm.own`)."""
    if solver == "own":
        from .own import OwnSession, available

        if not available():
            raise RuntimeError("TorqueForge's own field solver does not run on this computer: its library tfcore.dll is "
                               "missing, or the processor has no AVX2. Choose FEMM 5 as the field solver (FEMM tab).")
        return OwnSession()
    if solver != "femm":
        raise ValueError(f"Unknown field solver '{solver}'.")
    from .locate import find_femm_dir, load_pyfemm

    femm = load_pyfemm()
    port = _free_port()
    try:
        return femm.FemmSession(port=port, headless=headless)
    except (RuntimeError, OSError) as e:
        # FEMM found but not answering (pyfemm: "FEMM launched but TCP connection failed") or not startable: say where
        # FEMM is and what usually causes it; a FEMM that is not found at all keeps pyfemm's own (clear) message
        if isinstance(e, RuntimeError) and "TCP connection failed" not in str(e):
            raise
        folder = find_femm_dir() or os.environ.get("FEMM_DIR") or "not found"
        what = ("was started but did not answer on its local TCP port" if isinstance(e, RuntimeError)
                else "could not be started")
        raise RuntimeError(
            f"FEMM {what} (port {port}, FEMM folder: {folder}; detail: {e}). A firewall or virus scanner may block "
            f"FEMM's local TCP connection (127.0.0.1) or the FEMM program itself, or FEMM crashes when it starts – try "
            f"starting femm_gui.exe in that folder by hand.") from e


def default_workdir() -> str:
    """Folder of FEMM's model and solution files: ``%TEMP%\\torqueforge`` – another one if that name is taken by a
    file or cannot be created."""
    base = tempfile.gettempdir()
    tried = []
    for d in (os.path.join(base, "torqueforge"), os.path.join(base, "torqueforge_files"),
              os.path.join(os.path.expanduser("~"), ".torqueforge", "work")):
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as e:
            tried.append(f"{d} ({e.strerror or e})")
            continue
        if os.path.isdir(d):
            return d
    raise RuntimeError("No work folder for the FEMM files can be created: " + "; ".join(tried))


def work_folder(workdir: str | None) -> str:
    """``workdir`` (created if it does not exist) or the default work folder."""
    if not workdir:
        return default_workdir()
    try:
        os.makedirs(workdir, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"The work folder for the FEMM files cannot be created: {workdir} ({e.strerror or e}).") \
            from e
    return workdir


def main_fem_path(workdir: str) -> str:
    """Model file of the main FEMM instance. Unique per process: several TorqueForge programs (or scripts)
    may run at the same time with the same work folder and would otherwise load each other's solution."""
    return os.path.join(workdir, f"torqueforge_model_{os.getpid()}.fem").replace("\\", "/")


LAM_FILL_PROP = 8  # mi_modifymaterial property number of the lamination fill factor


def write_model(f, model: FemmModel) -> None:
    """Draw the model into an open FEMM session (new magnetics document)."""
    f.newdocument(0)
    f.mi_probdef(0, "millimeters", "planar", model.precision, model.depth_mm, model.min_angle)

    # Materials: library entries are fetched and renamed so several roles can share one entry
    lib_items = [(n, s) for n, s in model.materials.items() if "library" in s]
    lib_items.sort(key=lambda it: it[0] == "Air")  # keep the plain "Air" entry for last
    for name, spec in lib_items:
        f.mi_getmaterial(spec["library"])
        if name != spec["library"]:
            f.mi_modifymaterial(spec["library"], 0, name)
        if "lam_fill" in spec:  # stacking factor of the lamination (replaces the library's fill factor)
            f.mi_modifymaterial(name, LAM_FILL_PROP, float(spec["lam_fill"]))
        if spec.get("h_scale", 1.0) != 1.0:  # calibration k_H: the polarisation J needs k_H times the field (as
            # the database curves and the B–H view: materials.calibrated_curve – μ0·H not scaled)
            from .materials import calibrated_curve, library

            lib = library().get(spec["library"])
            if lib is None or not lib.nonlinear:
                raise ValueError(f"B–H calibration: no B–H curve of '{spec['library']}' in the FEMM library.")
            f.mi_clearbhpoints(name)
            h_cal, b_cal = calibrated_curve(lib.h, lib.b, float(spec["h_scale"]))
            for b, h in zip(b_cal, h_cal, strict=True):
                f.mi_addbhpoint(name, float(b), float(h))
    for name, spec in model.materials.items():
        if "curve" in spec:  # material database: B–H curve (H × k_H of the calibration)
            from .materials import spec_curve

            f.mi_addmaterial(name, 1, 1, 0, 0, 0, 0, 0, float(spec.get("lam_fill", 1.0)), 0, 0, 0)
            h, b = spec_curve(spec)
            for bi, hi in zip(b[1:], h[1:], strict=True):
                f.mi_addbhpoint(name, float(bi), float(hi))
        elif "library" not in spec:
            f.mi_addmaterial(name, spec["mu"], spec["mu"], spec["Hc"], spec["J"], 0, 0, 0,
                             float(spec.get("lam_fill", 1.0)), 0, 0, 0)

    for name, b in model.boundaries.items():
        f.mi_addboundprop(name, 0, 0, 0, 0, 0, 0, 0, 0, b["format"], b.get("ia", 0.0), b.get("oa", 0.0))

    sk = model.sketch
    for x, y in sk.nodes:
        f.mi_addnode(x, y)
    for s in sk.segments:
        f.mi_addsegment(s.a[0], s.a[1], s.b[0], s.b[1])
    for a in sk.arcs:
        f.mi_addarc(a.a[0], a.a[1], a.b[0], a.b[1], a.angle_deg, a.max_seg_deg)

    for s in sk.segments:
        if s.boundary or s.group:
            mx, my = (s.a[0] + s.b[0]) / 2, (s.a[1] + s.b[1]) / 2
            f.mi_selectsegment(mx, my)
            f.mi_setsegmentprop(s.boundary, 0, 1, 0, s.group)
            f.mi_clearselected()
    for a in sk.arcs:
        mx, my = a.midpoint
        f.mi_selectarcsegment(mx, my)
        f.mi_setarcsegmentprop(a.max_seg_deg, a.boundary, 0, a.group)
        f.mi_clearselected()

    for lb in sk.labels:
        f.mi_addblocklabel(lb.x, lb.y)
        f.mi_selectlabel(lb.x, lb.y)
        automesh = 1 if lb.mesh_size <= 0 else 0
        f.mi_setblockprop(lb.material, automesh, lb.mesh_size, lb.circuit, lb.magdir, lb.group, lb.turns)
        f.mi_clearselected()


_CASE_SEQ = itertools.count(1)  # order of the demagnetisation case solutions


def dq_angle(model: FemmModel, rotor_angle_mech) -> np.ndarray:
    """Angle of the rotor d-axis (centre of the first pole) seen from the phase-A axis [deg el.] – a hybrid excitation:
    the axis of the field winding and of its magnets, which aid it."""
    return model.pole_pairs * np.asarray(rotor_angle_mech) + 90.0 - model.a_axis_el


def rotor_at_dq_angle(model: FemmModel, theta_el: float | None) -> float:
    """Rotor angle [° mech.] at which the d-axis is ``theta_el`` [° el.] from the phase-A axis (inverse of
    :func:`dq_angle`); None: the rotor angle of the model (FEMM tab)."""
    if theta_el is None:
        return model.rotor_angle_deg
    return (float(theta_el) - 90.0 + model.a_axis_el) / model.pole_pairs


def _position_values(points: list, pick, shape: tuple) -> dict:
    """ψ_d, ψ_q, the torque (and ψ_f of a field winding) of a flux map at every rotor position of its rotation (the
    reduced results of ``_map_point_jobs`` carry them as a third item): the fields ``theta_el``, ``psi_d_pos``,
    ``psi_q_pos``, ``torque_pos`` (``psi_f_pos``) of the map (grid shape + positions) and ``psi_f`` (the mean). A fixed
    rotor position: only ``psi_f`` (the last item of every result) where the field winding's flux linkage was read."""
    theta = getattr(pick, "theta_el", None)
    field = bool(getattr(pick, "field_psi", False))
    if not points:
        return {}
    if theta is None:
        if not field or points[0][-1] is None:
            return {}
        return {"psi_f": np.array([float(x[-1]) for x in points]).reshape(shape)}
    if len(points[0]) < 3:
        return {}
    rows = 4 if field else 3
    pos = np.stack([np.asarray(x[2], dtype=float) for x in points]).reshape(*shape, rows, len(theta))
    out = {"theta_el": np.asarray(theta, dtype=float), "psi_d_pos": pos[..., 0, :], "psi_q_pos": pos[..., 1, :],
           "torque_pos": pos[..., 2, :]}
    if field:
        out |= {"psi_f_pos": pos[..., 3, :], "psi_f": pos[..., 3, :].mean(axis=-1)}
    return out


def _edge_fields(edge) -> dict:
    """The fields of a ``torqueforge_transient.ac_femm.FemmEdge`` as plain arrays (what a project file holds)."""
    return {"node_ids": edge.node_ids, "nodes_mm": edge.nodes_mm, "element": edge.element, "offset_m": edge.offset_m,
            "segments": edge.segments}


def femm_instances(requested: int, solutions: int) -> int:
    """Number of FEMM processes for a run: ``requested`` (0 = automatic), never more than solutions."""
    n = requested if requested > 0 else max(1, min(AUTO_MAX_INSTANCES, (os.cpu_count() or 2) - 1))
    return max(1, min(n, solutions))


@dataclass
class _Job:
    """One magnetostatic solution: rotor position [° mech.], phase angle of the currents [° el.],
    scale of the phase-current amplitude and of the field current, and what to read back:
    ``tp`` torque + ψ_abc, ``tpb`` additionally B per element, ``full`` a complete :class:`FemmResult`."""

    rotor: float
    phase: float
    scale: float = 1.0
    field: float = 1.0
    extract: str = "tp"
    text: str = ""
    # Jobs sharing a ``reduce`` callable form a group: when the last one is solved, the group's results
    # (in job order) are replaced by ``reduce(results)`` – stored at the group's first job, the others
    # are released. Keeps memory small for large batches (e.g. B fields of loss-map rotations).
    reduce: Callable | None = None
    # ``(keeper, point)``: a point of a map analysis solved by this job alone – its field is kept if it is one of the
    # characteristic points (see _FieldKeeper)
    keep: tuple | None = None
    # also the flux linkage of the field winding (EESM, HESM): appended as the last item of the result
    field_psi: bool = False
    # the currents follow the waveform of the single operating point (``FemmStudy.wave``), not the sinusoid
    wave: bool = False


class _Instance:
    """One FEMM process with the model drawn, solving into its own .fem file."""

    def __init__(self, study: FemmStudy, index: int, session=None):
        self.study, self.index, self.f = study, index, session
        stem, ext = os.path.splitext(study.fem)
        # helper files are unique per study: a FEMM process of a previous study may still be closing
        self.fem = study.fem if index == 0 else f"{stem}_{os.getpid()}_{study.uid}_{index}{ext}"
        self.dead = False  # its FEMM process ended and could not be restarted: takes no more jobs
        self.restarts = 0

    def start(self) -> None:
        if self.f is None:  # helpers start in their own thread, overlapping with the first solutions
            # (the main instance only after its process ended: again with a window if it had one)
            self.f = open_session(getattr(self.study, "headless", True) if self.index == 0 else True,
                                  getattr(self.study, "solver", "femm"))
            write_model(self.f, self.study.model)

    def discard(self) -> None:
        """Drop the session of an ended FEMM process: close the connection, end the process if it still runs."""
        f, self.f = self.f, None
        if f is None:
            return
        proc = getattr(f, "_proc", None)
        try:
            f.close()
        except Exception:  # noqa: BLE001,S110 – the connection is gone already
            pass
        try:
            if proc is not None and proc.poll() is None:
                proc.kill()
        except OSError:
            pass

    def restart(self) -> bool:
        """A new FEMM process (model drawn again) after this instance's process ended – once per instance. True if
        it runs."""
        if self.restarts >= MAX_RESTARTS:
            return False
        self.restarts += 1
        self.discard()
        try:
            self.start()
        except Exception:  # noqa: BLE001 – the instance stays out; the others go on
            self.discard()
            return False
        return True

    def close(self) -> None:
        if self.f is not None:
            try:
                self.f.close()
            finally:
                self.f = None
        if self.index > 0:  # temporary model and solution files of the helper instances
            for path in (self.fem, os.path.splitext(self.fem)[0] + ".ans"):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def solve(self, job: _Job):
        s, f, m = self.study, self.f, self.study.model
        for age in m.ages:  # rotor position: inner angle (rotor inside the AGE) or outer angle
            f.mi_modifyboundprop(age["name"], 10 if age["rotor_inside"] else 11, job.rotor)
        for name, j in s.current_densities(job.phase, job.scale, job.field, job.wave).items():
            f.mi_modifymaterial(name, 4, j)
        f.mi_saveas(self.fem)
        f.mi_analyze(1)
        f.mi_loadsolution()
        if job.extract == "full":
            if hasattr(f, "write_file"):  # own solver: the model file, to be opened in FEMM
                f.write_file()
            return _extract(f, m, self.fem, 0.0)
        if job.field_psi:  # (the field winding's flux linkage as the last item)
            return self._solve_parts(job, f, m) + (_field_psi(f, m),)
        return self._solve_parts(job, f, m)

    def _solve_parts(self, job: _Job, f, m):
        torque, psi = _torque_psi(f, m)
        if job.keep is not None and job.keep[0].wants(job.keep[1], torque):  # a characteristic point: keep its field
            job.keep[0].offer(job.keep[1], torque, read_b_vectors(f), read_a_elements(f))
        if job.extract == "tpba":  # rotation: also A (flux lines) and the field flux linkage (H, J follow from B)
            # (double rotor: the torque of every air gap as well)
            return (torque, psi, read_b_vectors(f), read_a_elements(f), _field_psi(f, m)) + (
                (_gap_torques(f, m),) if len(m.ages) > 1 else ())
        if job.extract == "tpbA":  # loss map with magnets or a sleeve: B and A (eddy currents)
            return torque, psi, read_b_vectors(f), read_a_elements(f)
        return (torque, psi, read_b_vectors(f)) if job.extract == "tpb" else (torque, psi)


class FemmStudy:
    """FEMM sessions with the model drawn once; several analyses run on them. Between solutions only
    the air-gap element angle (rotor position) and the coil current densities change.

    With ``instances`` > 1 the solutions are spread over several FEMM processes: instance 0 is opened
    right away (it is the session handed back to the caller), the others start in parallel threads
    and join as soon as they are ready. All instances take jobs from one shared queue, so faster ones
    simply solve more; the mesh is identical in every instance (same geometry, deterministic mesher).
    """

    def __init__(self, model: FemmModel, *, headless: bool = True, workdir: str | None = None, session=None,
                 progress: Callable[[str], None] | None = None, should_stop: Callable[[], bool] | None = None,
                 instances: int = 1, part_progress: Callable[[str, int, int], None] | None = None,
                 solver: str = DEFAULT_SOLVER):
        self.model = model
        self.solver = solver  # "femm" or "own" (:func:`open_session`)
        self.say = progress or (lambda _msg: None)
        # progress per analysis for the GUI (part, solutions done, solutions known so far): only reported, nothing of
        # the solutions depends on it. ``part``: the analysis of the batches that are not named (demagnetisation)
        self.part_progress = part_progress
        self.part: str | None = None
        self._part_counts: dict[str, list[int]] = {}
        self._part_lock = threading.Lock()
        self.should_stop = should_stop or (lambda: False)
        self.headless = headless
        self.fem = main_fem_path(work_folder(workdir))
        exc = model.excitation
        self.phi0 = float(exc.get("phase_angle", 0.0))
        self.turns_mode = exc.get("mode", "turns_current") == "turns_current"
        # two currents: the drive limit Î_max – the reference ("amplitude", scale 1) of the maps, the angle sweep and
        # the demagnetisation check – and the single operating point (rotation, single position) at op_scale of it
        op = float(exc["current_peak"] if self.turns_mode else exc["J_peak"])
        ref = float(exc.get("current_limit") or op) if self.turns_mode else op
        self.amplitude = ref
        self.op_scale = op / ref if ref > 0 else 0.0
        self.current_unit = "A" if self.turns_mode else "A/mm²"
        # the current waveform of the single operating point (None: sinusoidal) – the maps stay sinusoidal
        self.wave = waveform_of(exc.get("waveform"))
        self.coil_mats = [name for name in model.materials if name.startswith("Coil ")]
        # source current density per unit of the current (A or A/mm²) – also with no current at the operating point
        area = float(exc.get("coil_side_area_mm2") or 1.0)
        per_unit = (float(exc.get("turns_per_side", 1.0)) / max(int(exc.get("parallel_paths", 1)), 1) / area
                    if self.turns_mode else 1.0)
        self.j_unit = float(exc["J_peak"]) / op if op > 0 else per_unit
        outer = exc.get("coil_side_area_outer_mm2")
        self.j_unit_outer = (self.j_unit * area / float(outer)) if outer else 0.0
        # EESM field winding: the drive limit I_f,max is the reference (field scale 1: the highest map level), the
        # field current of the operating point at op_field of it. The field scale of the maps spans
        # I_f,min / I_f,max … 1 (a HESM may have I_f,min < 0); the reference of a HESM is the magnitude.
        fe = model.field_excitation
        self.hybrid = bool(fe) and any(lb.group == MAGNET_GROUP for lb in model.sketch.labels)
        f_op = float(fe["value"]) if fe else None
        f_ref = float(fe.get("limit") or f_op or 0.0) if fe else None
        if self.hybrid and f_ref is not None:
            f_ref = abs(f_ref)
        self.field_value = f_ref
        self.op_field = (f_op / f_ref) if fe and f_ref else 1.0
        self.field_mats = field_units(model)
        self.field_j = float(fe.get("J", 0.0))
        self.field_unit = fe.get("unit", "")
        self.uid = next(_STUDY_IDS)
        self._local = threading.local()  # instance used by the current worker thread
        self._mesh: dict | None = None
        self._mesh_lock = threading.Lock()
        self._field_base: FemmResult | None = None  # mesh of the kept field pictures (shared by all analyses)
        self.say("Starting FEMM…" if solver == "femm" else "Starting the field solver…")
        f = session or open_session(headless, solver)
        self.say("Drawing model…")
        write_model(f, model)
        self.instances = [_Instance(self, 0, f)] + [_Instance(self, i) for i in range(1, max(1, instances))]

    @property
    def ref_field(self) -> float:
        """Field scale (i_f / I_f,max) of the parts solved at one field level – the current angle sweep of an EESM, a
        map with a single level: I_f,max."""
        return 1.0

    @staticmethod
    def top_field(fractions) -> float:
        """The reference level among ``fractions`` (i_f / I_f,max): the strongest excitation, the highest field current
        (a hybrid excitation: its magnets aid the field winding)."""
        return float(max(fractions))

    @property
    def f(self):
        """The main FEMM session (instance 0)."""
        return self.instances[0].f

    def close_helpers(self) -> None:
        for inst in self.instances[1:]:
            inst.close()

    def close(self) -> None:
        self.close_helpers()
        self.instances[0].close()

    def phase_factors(self, phase: float, wave: bool = False) -> list[float]:
        """The three phase currents [p.u. of the amplitude] at the phase angle [° el.]: the sinusoid, or with ``wave``
        the current waveform of the single operating point."""
        w = getattr(self, "wave", None)
        return w.factors(phase) if wave and w is not None else phase_current_factors(phase)

    def current_densities(self, phase: float, scale: float = 1.0, field: float = 1.0,
                          wave: bool = False) -> dict[str, float]:
        """Source current density [A/mm²] of every coil material at the phase angle [° el.] of the currents,
        the scale of the phase-current amplitude and of the field current (``wave``: the current waveform of the
        single operating point instead of the sinusoid)."""
        factors = self.phase_factors(phase, wave)
        j = self.j_unit * self.amplitude * scale
        j_outer = self.j_unit_outer * self.amplitude * scale  # outer slots of a double-rotor stator
        out = {}
        for name in self.coil_mats:  # "Coil A+" etc., "Coil A+ o" on the outer side of a double-rotor stator
            ph, sign = "ABC".index(name[5]), (1 if name[6] == "+" else -1)
            out[name] = sign * (j_outer if name.endswith(OUTER_SIDE_SUFFIX) else j) * factors[ph]
        for name, j_unit in self.field_mats.items():  # "Field +", "Field -" (double rotor: "Field o+", "Field o-")
            out[name] = j_unit * (self.field_value or 0.0) * field
        return out

    def j_elements(self, groups: np.ndarray, phase: float, scale: float = 1.0, field: float = 1.0,
                   wave: bool = False) -> np.ndarray:
        """Current density J_z per element [A/mm²] – magnetostatic: the source current density of its coil
        (what FEMM returns as J_source + J_eddy), zero outside the coils."""
        from .model import FIELD_GROUPS

        mats = {cs.group: cs.material for cs in self.model.coil_sides}
        for suffix, (g_pos, g_neg) in FIELD_GROUPS.items():
            mats |= {g_pos: f"Field {suffix}+", g_neg: f"Field {suffix}-"}
        dens = self.current_densities(phase, scale, field, wave)
        out = np.zeros(len(groups), dtype=np.float32)
        for group, name in mats.items():
            if name in dens:
                out[groups == group] = dens[name]
        return out

    def _tag(self, result):
        """Attach the field current (EESM) to a result: the operating point's for a single position or a rotation,
        else the reference level I_f,max (a map over several levels, a sweep per field level set their own)."""
        if self.field_value is not None and getattr(result, "field_levels", None) is None:  # (HESM sweep: its own)
            op = isinstance(result, (FemmResult, SweepResult))
            result.field_current = self.field_value * (self.op_field if op else self.ref_field)
            result.field_unit = self.field_unit
        return result

    # ------------------------------------------------------------------ job execution
    def _count_parts(self, owners: list) -> None:
        """The solutions of a new batch counted for the analyses they belong to (``owners``: per job) and reported."""
        if getattr(self, "part_progress", None) is None:
            return
        with self._part_lock:
            for name in owners:
                if name is not None:
                    self._part_counts.setdefault(name, [0, 0])[1] += 1
            report = [(name, *self._part_counts[name]) for name in dict.fromkeys(owners) if name is not None]
        for name, done, total in report:
            self.part_progress(name, done, total)

    def _part_done(self, name: str | None) -> None:
        """One solution of the analysis ``name`` done: reported (GUI progress per analysis)."""
        if getattr(self, "part_progress", None) is None or name is None:
            return
        with self._part_lock:
            count = self._part_counts.setdefault(name, [0, 0])
            count[0] += 1
            done, total = count
        self.part_progress(name, done, total)

    def _run(self, jobs: list[_Job], label: str = "Solving", times: list | None = None,
             owners: list | None = None) -> list:
        """Solve ``jobs`` on the FEMM instances (shared queue); results in job order. ``times``: the FEMM time of
        every job [s] is written into it (its solution and the reduction of its group, if it completes one).

        A FEMM process that ends during the run (crash, killed, out of memory, closed: :func:`instance_lost`) loses
        only the solution it was working on: that job goes back to the queue and is solved again from scratch, the
        instance gets a new FEMM process once (:data:`MAX_RESTARTS`), else it drops out and the others take its jobs.
        The run fails only when every instance has ended or one solution ended FEMM :data:`MAX_JOB_CRASHES` times."""
        results: list = [None] * len(jobs)
        if not jobs:
            return results
        owners = owners if owners is not None else [getattr(self, "part", None)] * len(jobs)
        self._count_parts(owners)
        live = [inst for inst in self.instances if not inst.dead]
        if not live:
            raise FemmLostError("Every FEMM process of this run has ended – run the analyses again.")
        insts = live[:min(len(live), len(jobs))]
        cond, stop, errors, lost = threading.Condition(), threading.Event(), [], []
        pending = collections.deque(range(len(jobs)))  # jobs not solved yet (a job of an ended instance comes back)
        state = {"done": 0, "busy": 0}
        crashes: dict[int, int] = {}
        members: dict = {}
        for i, j in enumerate(jobs):
            if j.reduce is not None:
                members.setdefault(j.reduce, []).append(i)
        remaining = {g: len(ix) for g, ix in members.items()}
        t0 = time.perf_counter()
        n_txt = (f" on {len(insts)} " + ("FEMM instances" if getattr(self, "solver", "femm") == "femm" else "threads")
                 if len(insts) > 1 else "")

        def take() -> int | None:
            """The next job; waits while the queue is empty but jobs are still being solved (one may come back)."""
            with cond:
                while not stop.is_set():
                    if self.should_stop():
                        stop.set()
                        break
                    if pending:
                        state["busy"] += 1
                        return pending.popleft()
                    if state["busy"] == 0:
                        break
                    cond.wait(0.1)
                cond.notify_all()
                return None

        def put_back(i: int, e: BaseException) -> bool:
            """Job ``i`` lost its FEMM process: back to the queue (True), or False if it did so too often."""
            with cond:
                state["busy"] -= 1
                lost.append(e)
                crashes[i] = crashes.get(i, 0) + 1
                again = crashes[i] < MAX_JOB_CRASHES
                if again:
                    pending.appendleft(i)
                cond.notify_all()
                return again

        def worker(inst: _Instance) -> None:
            self._local.inst = inst
            try:
                try:
                    inst.start()
                except Exception as e:  # a helper that does not start: the others take its jobs
                    if len(insts) == 1:
                        raise
                    inst.dead = True
                    lost.append(e)
                    inst.discard()
                    self.say(f"{label}: FEMM instance {inst.index + 1} did not start ({e}) – the others go on")
                    return
                while True:
                    i = take()
                    if i is None:
                        break
                    t1 = time.perf_counter()
                    try:
                        r = inst.solve(jobs[i])
                    except Exception as e:
                        if not instance_lost(e):
                            raise
                        if self.should_stop():  # cancelled (a hung FEMM may have been ended for it): no restart
                            stop.set()
                            break
                        if not put_back(i, e):
                            raise FemmLostError(
                                f"FEMM ended {MAX_JOB_CRASHES} times while solving '{jobs[i].text}' (crashed, killed "
                                f"or closed) – the run was stopped. Last error: {e}") from e
                        if inst.restart():
                            self.say(f"{label}: FEMM instance {inst.index + 1} ended ({e}) – restarted, its solution "
                                     f"is solved again")
                            continue
                        inst.dead = True
                        self.say(f"{label}: FEMM instance {inst.index + 1} ended ({e}) – its solutions go to the "
                                 f"others")
                        break
                    results[i] = r
                    g, last = jobs[i].reduce, False
                    if g is not None:
                        with cond:
                            remaining[g] -= 1
                            last = remaining[g] == 0
                    if last:  # whole group solved: reduce it (in this worker thread)
                        ix = members[g]
                        results[ix[0]] = g([results[k] for k in ix])
                        for k in ix[1:]:
                            results[k] = None
                    if times is not None:
                        times[i] = time.perf_counter() - t1
                    with cond:
                        state["busy"] -= 1
                        state["done"] += 1
                        k = state["done"]
                        cond.notify_all()
                    left = (time.perf_counter() - t0) / k * (len(jobs) - k)
                    self._part_done(owners[i])
                    self.say(f"{label}: {k}/{len(jobs)} solutions{n_txt} – {jobs[i].text} (≈ {left:.0f} s left)")
            except BaseException as e:  # noqa: BLE001 – re-raised in the calling thread
                with cond:
                    errors.append(e)
                    stop.set()
                    cond.notify_all()

        if len(insts) == 1:
            worker(insts[0])
        else:
            threads = [threading.Thread(target=worker, args=(inst,), daemon=True) for inst in insts]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        if errors:
            raise errors[0]
        if self.should_stop():
            raise RuntimeError("Cancelled.")
        if pending:  # every instance ended with jobs left
            cause = lost[-1] if lost else None
            raise FemmLostError(f"Every FEMM process of this run ended ({len(insts)} of {len(insts)}: crashed, killed, "
                                f"out of memory or closed) – {len(pending)} of {len(jobs)} solutions are missing. Last "
                                f"error: {cause}") from cause
        return results

    def execute(self, parts: list, label: str = "Solving", names: list | None = None) -> list:
        """Run several analyses as one batch (no idle instances between them). ``parts`` are
        ``(jobs, assemble)`` pairs from the ``*_jobs`` methods; returns the assembled results. ``names``: the analysis
        of every part (its progress reported to ``part_progress``; default: ``self.part``).

        The FEMM time handed to each part (its ``solve_seconds``) is its share of the batch's wall-clock time, in
        proportion to the FEMM time of its own solutions (summed over the instances that solved them): the parts'
        times add up to the batch's wall-clock time, and a part run alone gets all of it."""
        jobs = [j for js, _ in parts for j in js]
        owners = ([n for (js, _), n in zip(parts, names, strict=True) for _j in js] if names is not None
                  else None)
        times = [0.0] * len(jobs)
        t0 = time.perf_counter()
        flat = self._run(jobs, label, times, owners)
        seconds = time.perf_counter() - t0
        own, k = [], 0
        for js, _ in parts:
            own.append(sum(times[k:k + len(js)]))
            k += len(js)
        total = sum(own)
        out, k = [], 0
        for (js, assemble), t in zip(parts, own, strict=True):
            out.append(assemble(flat[k:k + len(js)], seconds * t / total if total > 0 else seconds / len(parts)))
            k += len(js)
        return out

    # ------------------------------------------------------------------ analyses as jobs
    def static_jobs(self):
        def assemble(r, seconds):
            r[0].solve_seconds = seconds
            self.field_base(r[0])  # (the mesh of the field pictures, if none is set yet)
            return r[0]

        return [_Job(self.model.rotor_angle_deg, self.phi0, self.op_scale, self.op_field, extract="full",
                     text="single position", wave=True)], assemble

    def _half(self, half: bool, n: int) -> bool:
        """Solve only the first half of a full-period sweep of ``n`` positions (rest by half-wave symmetry)."""
        return half and self.model.half_wave and n % 2 == 0

    def rotation_jobs(self, span_el: float = 60.0, steps_per_60: int = 16, speed_rpm: float = 3000.0,
                      half: bool = False, scale: float = 1.0, label: str = "rotation"):
        """Rotate the rotor over ``span_el`` electrical degrees with the currents advancing synchronously.
        ``half``: a full period of a half-wave symmetric machine is solved over its first half only.
        ``scale``: of the stator current amplitude – 0 for the open circuit (the field current stays)."""
        m = self.model
        p = m.pole_pairs
        n = max(1, round(steps_per_60 * span_el / 60.0))
        angle_el = np.arange(n) * span_el / n  # end point excluded: the sweep is periodic
        eff = scale * self.op_scale  # the current of the operating point (open circuit: none)
        wave = getattr(self, "wave", None) is not None and eff != 0  # the current waveform of the operating point
        if wave and span_el < 359 and not self.wave.sixth_symmetric:
            raise ValueError("The current waveform has no 1/6-period symmetry: rotate over a full electrical period.")
        # (the second half by symmetry: a half-wave symmetric field – and current waveform)
        half = span_el > 359 and self._half(half, n) and (not wave or self.wave.half_wave_symmetric)
        jobs = [_Job(m.rotor_angle_deg + d / p, self.phi0 + d, eff, self.op_field,
                     extract="full" if k == 0 else "tpba", text=f"{label} {d:.1f}° el.", wave=wave)
                for k, d in enumerate(angle_el[:n // 2 if half else n])]

        def assemble(r, seconds):
            base = r[0]
            steps = [(base.torque_nm, base.flux_linkage, base.b_vectors, base.a_elements, base.field_flux_linkage)]
            steps += [x[:5] for x in r[1:]]
            if any(len(s[2]) != len(base.b_vectors) for s in steps):
                raise RuntimeError("The FEMM instances meshed the model differently – run with one instance.")
            if half:  # θ + 180° el.: stator field negative, rotor field (rotor frame) and torque the same
                sign = np.where(np.isin(base.element_groups, ROTOR_GROUPS), 1.0, -1.0).astype(np.float32)
                flip = lambda v, s=sign: None if v is None else v * (s[:, None] if v.ndim == 2 else s)
                steps += [(t, -np.asarray(psi), flip(b), flip(a), psi_f) for t, psi, b, a, psi_f in steps]
            h_of = _HFromB(m, base)
            base.solve_seconds = seconds
            if scale == 1.0:
                self.field_base(base)  # (the mesh of the field pictures, if none is set yet)
            gaps = base.info.get("gap_torques")  # double rotor: the torque of every air gap at every position
            if gaps is not None and all(len(x) > 5 for x in r[1:]):
                gaps = [list(gaps)] + [list(x[5]) for x in r[1:]]
                gaps = np.array(gaps + gaps if half else gaps)  # (θ + 180° el.: the same torques)
            else:
                gaps = None
            out = SweepResult(
                base=base,
                angle_el=angle_el,
                rotor_angle_mech=m.rotor_angle_deg + angle_el / p,
                torque=np.array([s[0] for s in steps]),
                flux_linkage=np.array([s[1] for s in steps]),
                currents=np.array([[eff * self.amplitude * c for c in self.phase_factors(self.phi0 + d, wave)]
                                   for d in angle_el]),
                current_unit=self.current_unit,
                b_steps=[np.hypot(s[2][:, 0], s[2][:, 1]) for s in steps],
                b_vec_steps=[s[2] for s in steps],
                a_steps=[s[3] for s in steps],
                field_flux_linkage=(None if base.field_flux_linkage is None else np.array([s[4] for s in steps])),
                # H and J only at the first position from FEMM (≈ 0.4 s of point queries each), the others from B
                h_vec_steps=[base.h_vectors] + [h_of(s[2]) for s in steps[1:]],
                j_steps=[base.j_elements] + [self.j_elements(base.element_groups, self.phi0 + d, eff, self.op_field,
                                                             wave) for d in angle_el[1:]],
                span_el=span_el,
                speed_rpm=speed_rpm,
                solve_seconds=seconds,
            )
            if gaps is not None:
                out.gap_torques = gaps  # (N positions, air gaps: the inner first) [Nm]
            return out

        return jobs, assemble

    def _check_current(self) -> None:
        if self.amplitude <= 0:
            raise ValueError("Flux maps, loss maps and the torque–speed envelope need a maximum current "
                             "Î_max > 0 (Operating Point › Drive Limits).")

    def _map_point_jobs(self, points, field: float, span_el: float, steps_per_60: int, half: bool,
                        keeper: _FieldKeeper | None = None, start_el: float | None = None):
        """Jobs of flux-map grid points ``(γ [° el.], current scale, text)``: one solution at the rotor position of
        the model (``span_el`` = 0), or a rotation over ``span_el`` electrical degrees with the current vector fixed
        in the rotor frame, reduced to the mean torque and the mean ψ_d, ψ_q (returned as the ψ_abc that give them
        at the start position). Returns ``(jobs, pick)``: ``pick(results)`` gives one ``(torque, ψ_abc)`` per point.
        ``keeper``: keeps the fields of the characteristic points (a rotation: of its first position). ``start_el``:
        the (start) position as d-axis angle from the phase-A axis [° el.] instead of the rotor angle of the model."""
        from .analysis import park

        m = self.model
        th = rotor_at_dq_angle(m, start_el)
        theta0 = float(dq_angle(m, th))

        fpsi = bool(m.field_excitation)  # a field winding: its flux linkage is read too (simulation model, EESM)

        def point(k, g, scale):
            return _Point(k, *_dq_current(scale * self.amplitude, g), th, theta0 + 90.0 + g, scale, field)

        if span_el <= 0:
            jobs = [_Job(th, theta0 + 90.0 + g, scale, field, text=text, field_psi=fpsi,
                         keep=None if keeper is None else (keeper, point(k, g, scale)))
                    for k, (g, scale, text) in enumerate(points)]
            pick = (lambda r: r)
            pick.field_psi = fpsi
            return jobs, pick
        n = max(1, round(steps_per_60 * span_el / 60.0))
        solved = n // 2 if span_el > 359 and self._half(half, n) else n  # half-wave: the dq values repeat
        steps = np.arange(solved) * span_el / n
        rotor = th + steps / m.pole_pairs
        theta = dq_angle(m, rotor)
        t0, k = math.radians(theta0), 2 * math.pi / 3

        def reducer(r, pt):
            psi_d, psi_q = park(np.array([x[1] for x in r]), theta)
            t_pos = np.array([float(x[0]) for x in r])
            d, q = float(psi_d.mean()), float(psi_q.mean())
            abc = [d * math.cos(t0 - s) - q * math.sin(t0 - s) for s in (0.0, k, -k)]  # inverse Park at theta0
            torque = float(t_pos.mean())
            if keeper is not None and len(r[0]) > 3 and keeper.wants(pt, torque):  # field of the first position
                keeper.offer(pt, torque, r[0][2], r[0][3], {"mean_torque": True})
            reps = n // solved  # half-wave: ψ_d, ψ_q, the torque and ψ_f at θ + 180° el. are those at θ
            rows = [psi_d, psi_q, t_pos] + ([np.array([float(x[-1]) for x in r])] if fpsi else [])
            return torque, abc, np.stack([np.tile(row, reps) for row in rows])

        jobs = []
        for n_pt, (g, scale, text) in enumerate(points):
            pt = point(n_pt, g, scale)
            red = (lambda r, red=reducer, pt=pt: red(r, pt))  # one callable per point = one group
            # the first position also reads B and A: the field picture if the point is a characteristic one
            jobs += [_Job(rotor[i], theta[i] + 90.0 + g, scale, field, text=f"{text} ({i + 1}/{solved})", reduce=red,
                          extract="tpbA" if keeper is not None and i == 0 else "tp", field_psi=fpsi)
                     for i in range(solved)]
        pick = (lambda r: [r[i * solved] for i in range(len(points))])
        pick.theta_el = theta0 + np.arange(n) * span_el / n  # d-axis angle of every position (all n) [° el.]
        pick.field_psi = fpsi
        return jobs, pick

    def flux_map_jobs(self, id_fractions, iq_fractions, field: float | None = None, span_el: float = 0.0,
                      steps_per_60: int = 6, half: bool = False, keeper: _FieldKeeper | None = None,
                      start_el: float | None = None):
        """Flux maps on the grid i_d = id_fractions·Î, i_q = iq_fractions·Î (Î = excitation amplitude) at the fixed
        rotor position (``span_el`` = 0: one magnetostatic solution per point) or averaged over a rotation of
        ``span_el`` electrical degrees (see ``_map_point_jobs``; ``start_el``: its start position as d-axis angle)."""
        from .analysis import park
        from .fluxmap import FluxMapResult

        self._check_current()
        m = self.model
        th = rotor_at_dq_angle(m, start_el)
        theta = float(dq_angle(m, th))
        i_d = self.amplitude * np.asarray(sorted(id_fractions), dtype=float)
        i_q = self.amplitude * np.asarray(sorted(iq_fractions), dtype=float)
        shape = (len(i_d), len(i_q))
        points = []
        for d in i_d:
            for q in i_q:
                amp = math.hypot(d, q)
                gamma = math.degrees(math.atan2(-d, q)) if amp > 0 else 0.0
                points.append((gamma, amp / self.amplitude,
                               f"flux map i_d = {d:.4g}, i_q = {q:.4g} {self.current_unit}"))
        field = self.ref_field if field is None else field  # (one level: I_f,max)
        own = keeper is None  # (an EESM map level shares the keeper of all levels)
        keeper = _FieldKeeper(self, field) if own else keeper
        jobs, pick = self._map_point_jobs(points, field, span_el, steps_per_60, half, keeper, start_el)

        def assemble(r, seconds):
            r = pick(r)
            torque = np.array([x[0] for x in r]).reshape(shape)
            psi = np.array([x[1] for x in r])
            psi_d, psi_q = park(psi, np.full(len(psi), theta))
            pos = _position_values(r, pick, shape)
            return FluxMapResult(
                model=m, rotor_angle_mech=th, current_unit=self.current_unit, i_d=i_d, i_q=i_q,
                psi_d=psi_d.reshape(shape), psi_q=psi_q.reshape(shape), torque=torque, psi_abc=psi.reshape(*shape, 3),
                flux_linkage_per_turn=not self.turns_mode, solve_seconds=seconds, i_rated=self.amplitude,
                rotor_span_el=float(span_el), fields=keeper.result() if own else None, **pos,
            )

        return jobs, assemble

    def flux_map_polar_jobs(self, current_fractions, gammas, field: float | None = None, span_el: float = 0.0,
                            steps_per_60: int = 6, half: bool = False, keeper: _FieldKeeper | None = None,
                            start_el: float | None = None):
        """Flux maps on the polar grid I = current_fractions·Î × γ = gammas [° el.]; the no-load point
        (I = 0) is solved once and shared by all angles. ``span_el``: averaged over a rotation (``flux_map_jobs``)."""
        from .analysis import park
        from .fluxmap import PolarFluxMap

        self._check_current()
        m = self.model
        th = rotor_at_dq_angle(m, start_el)
        theta = float(dq_angle(m, th))
        currents = self.amplitude * np.asarray(sorted(current_fractions), dtype=float)
        gammas = np.asarray(sorted(gammas), dtype=float)
        shape = (len(currents), len(gammas))
        loaded = [a for a, i in enumerate(currents) if i > 0]
        no_load = len(loaded) < len(currents)
        points = [(0.0, 0.0, "flux map, no load")] if no_load else []
        points += [(g, currents[a] / self.amplitude, f"flux map Î = {currents[a]:.4g} {self.current_unit}, γ = {g:.1f}°")
                   for a in loaded for g in gammas]
        field = self.ref_field if field is None else field
        own = keeper is None
        keeper = _FieldKeeper(self, field) if own else keeper
        jobs, pick = self._map_point_jobs(points, field, span_el, steps_per_60, half, keeper, start_el)

        def assemble(r, seconds):
            r = pick(r)
            torque, psi = np.zeros(shape), np.zeros((*shape, 3))
            grid = [None] * (shape[0] * shape[1])  # the result of every grid point, row by row
            k = 0
            if no_load:
                for a in set(range(len(currents))) - set(loaded):
                    for b in range(len(gammas)):
                        grid[a * shape[1] + b] = r[0]
                k = 1
            for a in loaded:
                for b in range(len(gammas)):
                    grid[a * shape[1] + b] = r[k]
                    k += 1
            for j, x in enumerate(grid):
                torque.flat[j], psi.reshape(-1, 3)[j] = x[0], x[1]
            psi_d, psi_q = park(psi.reshape(-1, 3), np.full(shape[0] * shape[1], theta))
            pos = _position_values(grid, pick, shape)
            return PolarFluxMap(
                model=m, rotor_angle_mech=th, current_unit=self.current_unit, currents=currents, gammas=gammas,
                psi_d=psi_d.reshape(shape), psi_q=psi_q.reshape(shape), torque=torque, psi_abc=psi,
                flux_linkage_per_turn=not self.turns_mode, solve_seconds=seconds, i_rated=self.amplitude,
                rotor_span_el=float(span_el), fields=keeper.result() if own else None, **pos,
            )

        return jobs, assemble

    def flux_map_field_jobs(self, field_fractions, grid: str, *axes, **rotation):
        """EESM, HESM: one flux map (``grid`` "polar" with axes (current_fractions, gammas) or "dq" with
        (id_fractions, iq_fractions)) per field current i_f = field_fractions·I_f (I_f,min / I_f,max … 1); ``rotation``:
        span_el, steps_per_60, half of the averaging (``flux_map_jobs``)."""
        from .fluxmap import FieldFluxMaps

        fractions = np.asarray(sorted(field_fractions), dtype=float)
        make = self.flux_map_polar_jobs if grid == "polar" else self.flux_map_jobs
        keeper = _FieldKeeper(self, self.top_field(fractions))  # the fields at the strongest excitation
        parts = [make(*axes, field=frac, keeper=keeper, **rotation) for frac in fractions]
        for frac, (js, _) in zip(fractions, parts, strict=True):
            for j in js:
                j.text = f"i_f = {frac * self.field_value:.4g} {self.field_unit}, {j.text}"

        def assemble(r, seconds):
            maps, k = [], 0
            for frac, (js, asm) in zip(fractions, parts, strict=True):
                fm = asm(r[k:k + len(js)], seconds)
                fm.field_current, fm.field_unit = frac * self.field_value, self.field_unit
                maps.append(fm)
                k += len(js)
            return FieldFluxMaps(maps=maps, i_f=fractions * self.field_value, field_unit=self.field_unit,
                                 fields=keeper.result())

        return [j for js, _ in parts for j in js], assemble

    def current_angle_sweep_jobs(self, gammas, field_fractions=None):
        """Current angle γ swept at the excitation amplitude Î plus one no-load solution (fast basis of
        the torque-speed estimate), at the reference field level (``ref_field``: I_f,max). ``field_fractions`` (hybrid
        excitation: i_f / I_f,max over −1 … 1): one sweep per field level – the result is the sweep at the
        reference level, with every level in ``field_levels`` (:class:`FieldFluxMaps` of the sweeps, the torque–speed
        estimate interpolates the fluxes along i_f)."""
        from .analysis import park
        from .fluxmap import CurrentAngleSweep, FieldFluxMaps

        self._check_current()
        m = self.model
        th = m.rotor_angle_deg
        theta = float(dq_angle(m, th))
        gammas = np.asarray(sorted(gammas), dtype=float)
        levels = (np.asarray(sorted(field_fractions), dtype=float)
                  if field_fractions is not None and len(field_fractions) > 1 and self.field_value else None)
        fracs = levels if levels is not None else np.array([self.ref_field])
        top = self.top_field(fracs)
        keeper = _FieldKeeper(self, top)
        jobs = []
        for frac in fracs:
            pt = lambda k, g, scale, frac=frac: (keeper, _Point(k, *_dq_current(scale * self.amplitude, g), th,
                                                                theta + 90.0 + g, scale, frac))
            txt = f"i_f = {frac * self.field_value:.4g} {self.field_unit}, " if levels is not None else ""
            jobs += [_Job(th, theta + 90.0, 0.0, frac, text=f"angle sweep, {txt}no load", keep=pt(0, 0.0, 0.0))]
            jobs += [_Job(th, theta + 90.0 + g, 1.0, frac, text=f"angle sweep {txt}γ = {g:.1f}°",
                          keep=pt(k + 1, g, 1.0)) for k, g in enumerate(gammas)]
        n = len(gammas) + 1

        def one(r, seconds, fields=None):
            torque = np.array([x[0] for x in r])
            psi = np.array([x[1] for x in r])
            psi_d, psi_q = park(psi, np.full(len(psi), theta))
            return CurrentAngleSweep(
                model=m, rotor_angle_mech=th, current_unit=self.current_unit, gammas=gammas, psi_d=psi_d[1:],
                psi_q=psi_q[1:], torque=torque[1:], psi_abc=psi[1:], psi_d0=float(psi_d[0]),
                psi_q0=float(psi_q[0]), torque0=float(torque[0]), flux_linkage_per_turn=not self.turns_mode,
                solve_seconds=seconds, i_rated=self.amplitude, fields=fields,
            )

        def assemble(r, seconds):
            if levels is None:
                return one(r, seconds, keeper.result())
            sweeps = [one(r[i * n:(i + 1) * n], seconds) for i in range(len(fracs))]
            for s, frac in zip(sweeps, fracs, strict=True):
                s.field_current, s.field_unit = frac * self.field_value, self.field_unit
            main = one(r[int(np.argmin(np.abs(fracs - top))) * n:][:n], seconds, keeper.result())
            main.field_levels = FieldFluxMaps(maps=sweeps, i_f=fracs * self.field_value, field_unit=self.field_unit)
            main.field_current, main.field_unit = top * self.field_value, self.field_unit
            return main

        return jobs, assemble

    def field_base(self, candidate: FemmResult | None = None) -> FemmResult:
        """The full result whose mesh the field pictures of every analysis of this study share (stored once in a
        project file): ``candidate`` if none is set yet, else read from the FEMM instance of the calling worker thread
        (with whatever solution it has loaded – only the mesh and the material data of the elements are used)."""
        with self._mesh_lock:
            if self._field_base is None:
                if candidate is None:
                    inst = self._local.inst
                    candidate = _extract(inst.f, self.model, inst.fem, 0.0)
                self._field_base = candidate
            return self._field_base

    def mesh_info(self) -> dict:
        """Element groups, areas [mm²] and centroids of the mesh (identical in every instance); read
        once from the instance of the calling worker thread."""
        with self._mesh_lock:
            if self._mesh is None:
                f = self._local.inst.f
                elems = fast_table(f, "mo_getallelements()", 7)
                if elems is None:
                    elems = np.array(f.mo_getallelements(), dtype=float)
                nodes = fast_table(f, "mo_getallnodes()", 2)
                if nodes is None:
                    nodes = np.array(f.mo_getallnodes(), dtype=float)
                self._mesh = {"groups": elems[:, 6].astype(int), "areas": elems[:, 5].copy(),
                              "centroids": elems[:, 3:5].copy(), "nodes": nodes,
                              "elements": elems[:, :3].astype(np.int64) - 1}
            return self._mesh

    def loss_map_jobs(self, current_fractions, gammas, positions: int, field_fractions=None, alpha: float = 2.0,
                      half: bool = False, flux_only: bool = False, span_el: float = 360.0):
        """Loss map: for every current point (polar grid I × γ, EESM also × field level) one rotation over
        a full electrical period with the current vector fixed in the rotor frame. Each point is reduced
        right after its last position to the mean torque, mean ψ_d/ψ_q and the iron-loss integrals.
        ``half``: a half-wave symmetric machine is solved over the first half of the period only.
        ``flux_only`` (Ultra fast): torque and flux linkages only – no field read, no loss integrals (zero), no
        field pictures; ``span_el`` (flux only): the ``positions`` spread over this many electrical degrees (60: one
        sixth of the period, over which the dq values of a three-phase machine repeat)."""
        from .analysis import park
        from .efficiency import LossMapResult
        from .losses import iron_regions, loss_integrals
        from .magnet_losses import magnet_integrals, magnet_layout, rotor_periodic
        from .sleeve import sleeve_integral, sleeve_layout
        from .wedge import has_wedges, wedge_layout

        self._check_current()
        m = self.model
        p = m.pole_pairs
        th0 = m.rotor_angle_deg
        currents = self.amplitude * np.asarray(sorted(current_fractions), dtype=float)
        gammas = np.asarray(sorted(gammas), dtype=float)
        has_field = field_fractions is not None and len(field_fractions) > 1 and bool(self.field_value)
        fracs = np.asarray(sorted(field_fractions), dtype=float) if has_field else np.array([self.ref_field])
        span = float(span_el) if flux_only else 360.0
        solved = positions // 2 if span > 359 and self._half(half, positions) else positions
        steps = np.arange(solved) * span / positions  # electrical degrees travelled
        rotor = th0 + steps / p
        theta = dq_angle(m, rotor)  # d-axis seen from phase A at every position
        reps = m.symmetry.repeats
        has_magnets = any(lb.group == MAGNET_GROUP for lb in m.sketch.labels)
        has_sleeve = any(lb.group == SLEEVE_GROUP for lb in m.sketch.labels)
        has_wedge = has_wedges(m)
        magnets = {}  # magnet / sleeve / wedge layout of the mesh (computed once)
        keeper = None if flux_only else _FieldKeeper(self, self.top_field(fracs), positions)  # (strongest excitation)
        if flux_only:
            has_magnets = has_sleeve = has_wedge = False  # (no loss integrals of the magnets, sleeve, wedges)

        def sleeve_s(r, mesh):
            """Sleeve loss integral of one point (whole machine, σ = 1, 1 Hz), None if A is unavailable."""
            if "sleeve" not in magnets:
                magnets["sleeve"] = sleeve_layout(m, mesh["groups"], mesh["centroids"], mesh["areas"])
            lay = magnets["sleeve"]
            if lay is None or any(len(x) < 4 or x[3] is None for x in r):
                return None
            a = np.stack([np.asarray(x[3])[lay.elements] for x in r]).astype(float)
            if solved < positions:  # second half: the rotor field (rotor frame) repeats
                a = np.concatenate([a, a])
            return sleeve_integral(a, lay, mesh["areas"][lay.elements] * 1e-6, m, rotor_periodic(m))

        def magnet_s(r, mesh):
            """Magnet loss integrals (pieces × segment counts) of one point, None if A is unavailable."""
            if "layout" not in magnets:
                magnets["layout"] = magnet_layout(m, mesh["groups"], mesh["centroids"])
            lay = magnets["layout"]
            if lay is None or any(len(x) < 4 or x[3] is None for x in r):
                return None
            a = np.stack([np.asarray(x[3])[lay.elements] for x in r]).astype(float)
            if solved < positions:  # second half: the rotor field (rotor frame) repeats
                a = np.concatenate([a, a])
            return magnet_integrals(a, lay, mesh["areas"][lay.elements] * 1e-6, periodic=rotor_periodic(m))

        def wedge_s(r, mesh):
            """Wedge loss integrals (wedges × 1 × width modes) of one point, None if A is unavailable."""
            if "wedges" not in magnets:
                magnets["wedges"] = wedge_layout(m, mesh["groups"], mesh["centroids"])
            lay = magnets["wedges"]
            if lay is None or any(len(x) < 4 or x[3] is None for x in r):
                return None
            a = np.stack([np.asarray(x[3])[lay.elements] for x in r]).astype(float)
            if solved < positions:  # second half: the rotor field (rotor frame) repeats
                a = np.concatenate([a, a])
            return magnet_integrals(a, lay, mesh["areas"][lay.elements] * 1e-6, nc_max=1, periodic=rotor_periodic(m))

        def slot_edge(r, mesh):
            """A_z on the slot outlines at every solved position of one point (float32), None without them – the
            field of the AC winding losses from FEMM (torqueforge_transient.ac_femm)."""
            if "ac_edge" not in magnets:
                try:
                    from torqueforge_transient.ac_femm import FemmEdge, FemmMesh

                    magnets["ac_edge"] = FemmEdge.of(m, FemmMesh(mesh["nodes"], mesh["elements"], mesh["groups"]))
                except Exception:  # noqa: BLE001 – no resolvable slots (or the package missing): no AC from FEMM
                    magnets["ac_edge"] = None
            edge = magnets["ac_edge"]
            if edge is None or any(len(x) < 4 or x[3] is None for x in r):
                return None
            return edge.values(np.stack([x[3] for x in r]), np.stack([x[2] for x in r])).astype(np.float32)

        def reducer(r, pt):
            if flux_only:
                torque = np.array([x[0] for x in r])
                psi_d, psi_q = park(np.array([x[1] for x in r]), theta[:len(r)])
                return {"torque": float(torque.mean()), "ripple": float(torque.max() - torque.min()),
                        "steps": torque, "psi_d": float(psi_d.mean()), "psi_q": float(psi_q.mean()),
                        "S": np.zeros((3, 3)), "S_pm": None, "S_sl": None, "S_wd": None, "edge": None}
            mesh = self.mesh_info()
            iron, region = iron_regions(m, mesh["groups"], mesh["centroids"])
            vol = mesh["areas"][iron] * 1e-6 * m.depth_mm * 1e-3 * reps  # full machine [m³]
            b = np.stack([x[2][iron] for x in r]).astype(float)  # (N, M_iron, 2)
            if solved < positions:  # second half: stator field negative, rotor field (rotor frame) the same
                b = np.concatenate([b, b * np.where(region == 2, 1.0, -1.0)[None, :, None]])
            torque = np.array([x[0] for x in r])
            psi_d, psi_q = park(np.array([x[1] for x in r]), theta)
            if keeper.wants(pt, float(torque.mean())):  # a characteristic point: its field and |B| over the period
                # (a half-wave solved period: |B| of the second half repeats that of the first one element by element)
                bm = np.stack([np.hypot(x[2][:, 0], x[2][:, 1]) for x in r])
                keeper.offer(pt, float(torque.mean()), r[0][2], r[0][3] if len(r[0]) > 3 else None,
                             {"mean_torque": True, "b_mean": bm.mean(axis=0).astype(np.float32),
                              "b_max": bm.max(axis=0).astype(np.float32)})
            return {"torque": float(torque.mean()), "ripple": float(torque.max() - torque.min()), "steps": torque,
                    "psi_d": float(psi_d.mean()), "psi_q": float(psi_q.mean()),
                    "S": loss_integrals(b, vol, region, alpha, rotor_periodic(m)),
                    "S_pm": magnet_s(r, mesh) if has_magnets else None,
                    "S_sl": sleeve_s(r, mesh) if has_sleeve else None,
                    "S_wd": wedge_s(r, mesh) if has_wedge else None,
                    "edge": slot_edge(r, mesh)}

        points = []  # (field index, current index or None for no load, gamma index)
        jobs = []
        loaded = [a for a, i in enumerate(currents) if i > 0]
        for fi, frac in enumerate(fracs):
            pts = ([(fi, None, 0)] if len(loaded) < len(currents) else []) + [(fi, a, b) for a in loaded
                                                                                for b in range(len(gammas))]
            for pt in pts:
                _, a, b = pt
                scale = 0.0 if a is None else currents[a] / self.amplitude
                gamma = 0.0 if a is None else gammas[b]
                kp = _Point(len(points), *_dq_current(scale * self.amplitude, gamma), rotor[0],
                            theta[0] + 90.0 + gamma, scale, frac)
                red = (lambda r, red=reducer, kp=kp: red(r, kp))  # one callable per point = one group
                txt = "no load" if a is None else f"Î = {currents[a]:.4g} {self.current_unit}, γ = {gamma:.1f}°"
                if has_field:
                    txt = f"i_f = {frac * self.field_value:.4g} {self.field_unit}, {txt}"
                # every position reads A as well (a few ms): the slot outlines of the AC winding losses, the
                # magnet / sleeve / wedge losses, the flux lines of a field picture (Ultra fast: torque, ψ only)
                jobs += [_Job(rotor[k], theta[k] + 90.0 + gamma, scale, frac, extract="tp" if flux_only else "tpbA",
                              text=f"loss map {txt} ({k + 1}/{solved})", reduce=red)
                         for k in range(solved)]
                points.append(pt)

        def assemble(r, seconds):
            shape = (len(fracs), len(currents), len(gammas))
            out = {k: np.zeros(shape) for k in ("torque", "ripple", "psi_d", "psi_q")}
            steps = np.zeros((*shape, solved))
            integ = np.zeros((*shape, 3, 3))
            s_pm = [r[n_pt * solved]["S_pm"] for n_pt in range(len(points))]
            pm = None if any(x is None for x in s_pm) or not s_pm else np.zeros((*shape, *s_pm[0].shape))
            s_sl = [r[n_pt * solved]["S_sl"] for n_pt in range(len(points))]
            sl = None if any(x is None for x in s_sl) or not s_sl else np.zeros(shape)
            s_wd = [r[n_pt * solved]["S_wd"] for n_pt in range(len(points))]
            wd = None if any(x is None for x in s_wd) or not s_wd else np.zeros((*shape, *s_wd[0].shape))
            s_ed = [r[n_pt * solved]["edge"] for n_pt in range(len(points))]
            ed = (None if any(x is None for x in s_ed) or not s_ed
                  else np.zeros((1, *shape, *s_ed[0].shape), dtype=np.float32))
            for n_pt, (fi, a, b) in enumerate(points):
                res = r[n_pt * solved]
                rows = [a] if a is not None else [i for i in range(len(currents)) if i not in loaded]
                cols = [b] if a is not None else range(len(gammas))
                for ai in rows:
                    for bi in cols:
                        for k, arr in out.items():
                            arr[fi, ai, bi] = res[k]
                        steps[fi, ai, bi] = res["steps"]
                        integ[fi, ai, bi] = res["S"]
                        if pm is not None:
                            pm[fi, ai, bi] = res["S_pm"]
                        if sl is not None:
                            sl[fi, ai, bi] = res["S_sl"]
                        if wd is not None:
                            wd[fi, ai, bi] = res["S_wd"]
                        if ed is not None:
                            ed[0, fi, ai, bi] = res["edge"]
            return LossMapResult(
                model=m, rotor_angle_mech=th0, current_unit=self.current_unit, currents=currents, gammas=gammas,
                # EESM with a single level: i_f fixed at I_f (its field copper loss still counts)
                i_f=fracs * self.field_value if self.field_value else np.array([math.nan]),
                field_unit=self.field_unit if self.field_value else "", torque=out["torque"],
                torque_ripple=out["ripple"],
                psi_d=out["psi_d"], psi_q=out["psi_q"], integrals=integ, alpha=alpha, positions=positions,
                i_rated=self.amplitude, flux_linkage_per_turn=not self.turns_mode, solve_seconds=seconds,
                magnet_integrals=pm, magnet_widths=None if pm is None else magnets["layout"].width_mm,
                sleeve_integrals=sl,
                wedge_integrals=wd, wedge_widths=None if wd is None else magnets["wedges"].width_mm,
                fields=None if keeper is None else keeper.result(), torque_steps=steps, flux_only=flux_only,
                slot_edge=ed,
                slot_edge_mesh=None if ed is None else _edge_fields(magnets["ac_edge"]),
            )

        return jobs, assemble

    def magnet_field_data(self) -> dict:
        """Magnet elements of the mesh with their magnetisation direction, and μr, H_c of the magnet material."""
        from .demag import magnet_directions
        from .materials import library

        if getattr(self, "_magnet_data", None) is None:
            mesh = self.mesh_info()
            idx, m_hat, piece = magnet_directions(self.model, mesh["groups"], mesh["centroids"])
            spec = self.model.materials.get("Magnet", {})
            if "Hc" in spec:
                mu_r, hc = float(spec["mu"]), float(spec["Hc"])
            else:  # library grade
                lib = library().get(spec.get("library", ""))
                mu_r, hc = (lib.mu_r, lib.hc) if lib is not None else (1.05, 0.0)
            self._magnet_data = {"elements": idx, "m_hat": m_hat, "piece": piece, "mu_r": mu_r, "hc": hc,
                                 "areas": mesh["areas"][idx]}
        return self._magnet_data

    def demag_jobs(self, name: str, i_d: float, i_q: float, rotor_angles, full_first: bool = False,
                   keeper: _FieldKeeper | None = None, field: float | None = None):
        """:meth:`_demag_case_jobs`, with a skewed rotor for every slice (its positions join the case: see
        :mod:`.skew`; the first slice keeps the full result, every slice its field – its own keeper)."""
        from . import skew

        if len(skew.offsets(self.model)) < 2:
            return self._demag_case_jobs(name, i_d, i_q, rotor_angles, full_first, keeper, field)
        calls = iter(range(len(skew.offsets(self.model))))

        def make():
            k = next(calls)
            return self._demag_case_jobs(name, i_d, i_q, rotor_angles, full_first and k == 0,
                                         None if keeper is None else keeper.slice_keeper(k), field)

        return skew.skewed(self.model, make, skew.combine_demag)

    def _demag_case_jobs(self, name: str, i_d: float, i_q: float, rotor_angles, full_first: bool = False,
                         keeper: _FieldKeeper | None = None, field: float | None = None):
        """One load case of the demagnetisation check: the current vector (i_d, i_q) fixed in the rotor frame at the
        rotor positions ``rotor_angles`` [deg mech.]; reduced to H along the magnetisation of every magnet element
        and position. ``full_first``: the first position as a full result (mesh for the field view). ``keeper``:
        keeps the field of the first position (B and A read there). ``field``: i_f / I_f,max (default: the field
        level of the check, ``demag_field`` – a hybrid excitation its more demagnetising end, see :func:`_run_demag`;
        else ``ref_field``)."""
        from .analysis import park
        from .demag import DemagCase, h_parallel

        m = self.model
        rot = np.asarray(rotor_angles, dtype=float)
        theta = dq_angle(m, rot)
        amp = math.hypot(i_d, i_q)
        gamma = math.degrees(math.atan2(-i_d, i_q)) if amp > 0 else 0.0
        scale = amp / self.amplitude if self.amplitude > 0 else 0.0
        if field is None:
            field = getattr(self, "demag_field", None)
        field = self.ref_field if field is None else float(field)
        label = {"noload": "no load", "overcurrent": "overcurrent", "short_circuit": "short circuit",
                 "q_axis": "q-axis", "own": "custom operating point"}.get(name, name)
        hybrid = getattr(self, "hybrid", False) and bool(self.field_value)
        if hybrid:  # (the cases are solved at both ends of the field current range: named with theirs)
            label += f", i_f = {field * self.field_value:.4g} {self.field_unit}"

        def reducer(r):
            md = self.magnet_field_data()
            bs = [x.b_vectors if isinstance(x, FemmResult) else x[2] for x in r]
            hpar = np.stack([h_parallel(np.asarray(b, dtype=float)[md["elements"]], md["m_hat"], md["mu_r"], md["hc"])
                             for b in bs]).astype(np.float32)
            psi = np.array([x.flux_linkage if isinstance(x, FemmResult) else x[1] for x in r])
            torque = np.array([x.torque_nm if isinstance(x, FemmResult) else x[0] for x in r])
            psi_d, psi_q = park(psi, theta)
            case = DemagCase(name=name, i_d=float(i_d), i_q=float(i_q), hpar=hpar, psi_d=float(psi_d.mean()),
                             psi_q=float(psi_q.mean()), torque=float(torque.mean()))
            if keeper is not None:
                full = r[0] if isinstance(r[0], FemmResult) else None
                if full is not None:
                    keeper.set_base(full)
                keeper.offer(pt, float(torque[0]), bs[0], full.a_elements if full is not None else r[0][3])
            return (case, r[0] if isinstance(r[0], FemmResult) else None)

        order = ("noload", "overcurrent", "q_axis", "short_circuit", "own")
        # (a hybrid excitation: the field picture of every case at every field level it was solved at)
        idx = (order.index(name) if name in order else len(order)) + (10 * (2 + round(field)) if hybrid else 0)
        pt = _Point(idx, float(i_d), float(i_q), float(rot[0]), float(theta[0]) + 90.0 + gamma, scale, field,
                    label=label[:1].upper() + label[1:], seq=next(_CASE_SEQ))
        red = (lambda r, red=reducer: red(r))  # one callable per case = one group
        first = "full" if full_first else ("tpba" if keeper is not None else "tpb")
        jobs = [_Job(rot[k], theta[k] + 90.0 + gamma, scale, field, extract=first if k == 0 else "tpb",
                     text=f"demagnetisation: {label} ({k + 1}/{len(rot)})", reduce=red) for k in range(len(rot))]
        return jobs, (lambda r, seconds: r[0])

    # ------------------------------------------------------------------ single analyses
    def static(self) -> FemmResult:
        return self.execute([self.static_jobs()], "Static solution")[0]

    def rotation(self, span_el: float = 60.0, steps_per_60: int = 16, speed_rpm: float = 3000.0) -> SweepResult:
        return self.execute([self.rotation_jobs(span_el, steps_per_60, speed_rpm)], "Rotation")[0]

    def flux_map(self, id_fractions, iq_fractions):
        return self.execute([self.flux_map_jobs(id_fractions, iq_fractions)], "Flux map")[0]

    def flux_map_polar(self, current_fractions, gammas):
        return self.execute([self.flux_map_polar_jobs(current_fractions, gammas)], "Flux map")[0]

    def flux_map_field(self, field_fractions, grid: str, *axes):
        return self.execute([self.flux_map_field_jobs(field_fractions, grid, *axes)], "Flux map")[0]

    def current_angle_sweep(self, gammas):
        return self.execute([self.current_angle_sweep_jobs(gammas)], "Current angle sweep")[0]


def _dq_current(amplitude: float, gamma_deg: float) -> tuple[float, float]:
    """(i_d, i_q) of the current vector of ``amplitude`` at the angle γ from the q-axis (positive: towards −d)."""
    g = math.radians(gamma_deg)
    return -amplitude * math.sin(g), amplitude * math.cos(g)


@dataclass
class _Point:
    """A solved point of a map analysis that may keep its field: its current vector and how it was solved (rotor
    position and phase angle of the currents [° el.], current scale, field level). ``label``: a load case kept in any
    case (demagnetisation)."""

    index: int
    i_d: float
    i_q: float
    rotor: float
    phase: float
    scale: float
    field: float = 1.0
    label: str = ""
    seq: int = 0  # order of the solutions of a load case (the later one is kept)


_RULES = (("noload", "No load"), ("rated", "Max. torque up to Î_max"), ("max", "Max. torque of the map"),
          ("weakening", "Strongest field weakening"))


class _FieldKeeper:
    """Field pictures of a map analysis while it runs, without a solution more: of every characteristic point (see
    :mod:`snapshots` – no load, the largest torque up to Î and overall, the strongest field weakening, at the highest
    field level ``top``) the best one so far keeps B and A. Fed from the worker threads (thread safe); the mesh is that of
    ``FemmStudy.field_base``, shared by the analyses of the study."""

    def __init__(self, study: FemmStudy, top: float = 1.0, positions: int = 1):
        self.study, self.top, self.positions = study, top, positions
        self.lock = threading.Lock()
        self.best: dict[str, tuple] = {}  # rule -> (score, data)
        self.base: FemmResult | None = None
        self.subs: dict[int, _FieldKeeper] = {}  # a skewed rotor's further slices (demagnetisation: slice k ≥ 1)

    def slice_keeper(self, k: int) -> _FieldKeeper:
        """The keeper of skew slice ``k`` (this one for k = 0): the load cases of every slice keep their fields."""
        if k == 0:
            return self
        if k not in self.subs:
            self.subs[k] = _FieldKeeper(self.study, self.top, self.positions)
        return self.subs[k]

    def _scores(self, pt: _Point, torque: float) -> list[tuple[str, tuple]]:
        """The rules ``pt`` competes in with its score (the higher wins; equal: the lower index)."""
        if pt.label:  # a later solution of the same case replaces the earlier one (re-solved short circuit)
            return [(f"case {pt.index}", (float(pt.seq),))]
        if abs(pt.field - self.top) > 1e-9:
            return []
        i_rated = max(self.study.amplitude, 1e-12)
        amp = math.hypot(pt.i_d, pt.i_q)
        if amp <= 1e-9 * i_rated:
            return [("noload", (-pt.index,))]
        # (currents rounded: the same i_d from different angles differs in the last digits)
        weak = (round(-pt.i_d / i_rated, 6), -round(abs(pt.i_q) / i_rated, 6), -pt.index)
        out = [("max", (torque, -pt.index)), ("weakening", weak)]
        if amp <= i_rated * (1 + 1e-6):
            out.append(("rated", (torque, -pt.index)))
        return out

    def _won(self, pt: _Point, torque: float) -> list[tuple[str, tuple]]:
        return [(rule, s) for rule, s in self._scores(pt, torque) if rule not in self.best or s > self.best[rule][0]]

    def wants(self, pt: _Point, torque: float) -> bool:
        with self.lock:
            return bool(self._won(pt, torque))

    def set_base(self, base: FemmResult) -> None:
        with self.lock:
            if self.base is None:
                self.base = self.study.field_base(base)

    def offer(self, pt: _Point, torque: float, b, a, extra: dict | None = None) -> None:
        """Keep the field of ``pt`` (B and A per element) for the rules where it is the best so far."""
        with self.lock:
            won = self._won(pt, torque)
            if not won:
                return
            if self.base is None:  # the mesh: shared by the analyses of the study
                self.base = self.study.field_base()
            data = (pt, float(torque), np.asarray(b, dtype=np.float32),
                    None if a is None else np.asarray(a, dtype=np.float32), dict(extra or {}))
            for rule, s in won:
                self.best[rule] = (s, data)

    def result(self):
        """The kept fields as :class:`snapshots.FieldSnapshots` (None if nothing was kept); with slice keepers
        (:meth:`slice_keeper`) those of the middle slice, every slice's in ``slices`` (each at its rotor angle)."""
        if not self.subs:
            return self._result()
        import dataclasses

        from . import skew

        offs = skew.offsets(self.study.model)
        kept = [self.slice_keeper(k)._result() for k in range(len(offs))]
        if any(f is None for f in kept):
            return self._result()
        kept = [skew.shifted_fields(f, o) for f, o in zip(kept, offs, strict=True)]
        return dataclasses.replace(skew.middle(kept), slices=kept)

    def _result(self):
        from .snapshots import FieldSnapshot, FieldSnapshots

        if self.base is None or not self.best:
            return None
        s, base = self.study, self.base
        unit = s.current_unit
        titles: dict[int, list[str]] = {}  # id(data) -> titles, in the order of the rules
        datas: dict[int, tuple] = {}
        cases = sorted((r for r in self.best if r.startswith("case ")), key=lambda r: int(r.split()[1]))
        for rule in cases + [r for r, _ in _RULES if r in self.best]:
            data = self.best[rule][1]
            if rule == "max" and "rated" in self.best and self.best["rated"][1] is data:
                continue  # the map ends at Î
            title = data[0].label if rule in cases else dict(_RULES)[rule]
            titles.setdefault(id(data), []).append(title)
            datas[id(data)] = data
        out = []
        # the torques to the resolution of the largest one (4 digits): a no-load torque of −0.0047 Nm next to 250 Nm
        # is numerical noise
        t_top = max((abs(float(d[1])) for d in datas.values()), default=0.0)
        dec = max(0, 3 - math.floor(math.log10(t_top))) if t_top > 0 else 4
        for key, names in titles.items():
            pt, torque, b, a, extra = datas[key]
            t_name = "mean T" if extra.get("mean_torque") else "T"
            text = " / ".join(names)
            if math.hypot(pt.i_d, pt.i_q) > 0:
                tidy = lambda x: round(x, 9) + 0.0  # no -0 or 3e-15 A
                text += f": i_d = {tidy(pt.i_d):.4g}, i_q = {tidy(pt.i_q):.4g} {unit}"
            text += f"{',' if ':' in text else ':'} {t_name} = {round(torque, dec) + 0.0:.12g} Nm"
            f_cur = pt.field * s.field_value if s.field_value else None
            if f_cur is not None:  # EESM
                text += f", i_f = {f_cur:.4g} {s.field_unit}"
            out.append(FieldSnapshot(
                label=text, rotor_angle_mech=float(pt.rotor), torque=torque, i_d=float(pt.i_d), i_q=float(pt.i_q),
                b_vec=b, a=a if a is not None and len(a) == len(b) else None,
                j=s.j_elements(base.element_groups, pt.phase, pt.scale, pt.field), b_mean=extra.get("b_mean"),
                b_max=extra.get("b_max"), field_current=f_cur))
        return FieldSnapshots(base=base, snapshots=out, current_unit=unit, positions=self.positions)


def field_units(model: FemmModel) -> dict[str, float]:
    """Field coil material -> signed current density [A/mm²] per unit of the field current (A or A/mm²). Without a
    field current at the operating point: from the turns and the coil area of each side – the outer field winding of
    a double rotor has its own area."""
    fe = model.field_excitation
    if not fe:
        return {}
    f_op = float(fe["value"])
    density = fe.get("mode") == "current_density"
    turns = 1.0 if density else float(fe.get("turns_per_pole", 1))
    out = {}
    for name, spec in model.materials.items():
        if name.startswith("Field "):
            sign = -1.0 if name.rstrip().endswith("-") else 1.0
            outer = name.startswith("Field o") and fe.get("side_area_outer_mm2")
            area = float((fe.get("side_area_outer_mm2") if outer else fe.get("side_area_mm2")) or 1.0)
            out[name] = float(spec["J"]) / f_op if f_op else sign * (1.0 if density else turns / area)
    return out


@dataclass
class StudyResult:
    """Everything one run produced (each analysis is optional)."""

    model: FemmModel
    fem_file: str
    static: FemmResult | None = None
    rotation: SweepResult | None = None
    open_circuit: SweepResult | None = None  # rotation without stator current (EESM: field current only)
    fluxmap: object | None = None  # FluxMapResult (i_d × i_q), PolarFluxMap (Î × γ) or FieldFluxMaps (EESM)
    angle_sweep: object | None = None  # CurrentAngleSweep (fast torque-speed basis)
    lossmap: object | None = None  # LossMapResult (efficiency map basis)
    # the loss maps at other magnet temperatures (thermal coupling both ways): {T_mag [°C]: LossMapResult}
    lossmap_temps: dict | None = None
    demag: object | None = None  # DemagResult (demagnetisation check: the load cases)
    demag_crit: object | None = None  # DemagResult with the solutions along the cases (critical current)
    demag_map: object | None = None  # DemagMap (demagnetisation over the d-q plane)
    demag_scmap: object | None = None  # ShortCircuitMap (short circuit from the efficiency map points)
    mechanics: object | None = None  # MechResult (centrifugal stresses, at 1 rad/s)
    thermal: object | None = None  # SectionModel (thermal cross-section, reduced FE: thermal.section_fe)
    simmodel: object | None = None  # FluxMapResult / FieldFluxMaps of the simulation model (own i_d × i_q maps)
    # AC losses of the stator winding (resolved conductors, own 2D FE – torqueforge_transient.ac_multistatic)
    ac_rotation: object | None = None  # AcOperatingPoint at the Operating Point
    ac_open_circuit: object | None = None  # AcOperatingPoint at no load
    ac_map: object | None = None  # AcMapData at the loss-map points
    elapsed: float = 0.0
    instances: int = 1  # FEMM processes used
    # derived results of the window when the project was saved (efficiency maps, drive-cycle losses): {part: {"key":
    # repr of the inputs they were computed with, "out": (result, note)}} – shown again on opening when the inputs
    # are the same (no recomputation); None: not stored (scripts)
    derived: dict | None = None

    @property
    def torque_speed_basis(self):
        """Flux data for the torque-speed estimate: the fast angle sweep if it ran, else the flux map."""
        return self.angle_sweep or self.fluxmap

    @property
    def field_result(self) -> FemmResult | None:
        """A solution with mesh data for the field view."""
        return self.static or (self.rotation.base if self.rotation else None)


AC_RUN_PARTS = ("ac_rotation", "ac_open_circuit", "ac_map")  # the AC losses of the stator winding (not FEMM)


def run_ac_parts(model: FemmModel, plan: dict, res, *, progress=None, should_stop=None, part_progress=None) -> None:
    """The AC losses of the stator winding the plan asks for (``plan["ac_rotation"]``, ``["ac_open_circuit"]``,
    ``["ac_map"]``; settings ``plan["ac_settings"]``, inputs ``plan["ac_inputs"]`` – ``core.add_ac_inputs``) into
    ``res`` (``torqueforge_transient.ac_multistatic``). A and B from the FEMM solutions of the rotation, the open circuit
    or the loss map – of this run (``res``) or stored ones (``plan["ac_basis"]``, ``core.prepare_ac``) – when the field
    source is "femm"; else, and for B+ and C, own field runs with the conductors drawn."""
    if not any(plan.get(p) for p in AC_RUN_PARTS):
        return
    from torqueforge_transient import ac_multistatic as am

    from ..core import AC_BASIS, RESULT_FIELD, ac_from_femm, ac_method_of

    st, ai = plan["ac_settings"], plan.get("ac_inputs")
    if ai is None:
        raise ValueError("AC winding losses: the plan has no winding inputs (core.add_ac_inputs).")
    wd = ai["winding"]
    report = part_progress or (lambda *_a: None)
    common = {"samples": int(st["samples"]), "progress": progress, "should_stop": should_stop}
    stored = plan.get("ac_basis") or {}

    def basis(part: str):
        """The FEMM result whose solutions the AC part takes (this run's, else the stored one), None without."""
        own = getattr(res, RESULT_FIELD[AC_BASIS[part]], None)
        return own if own is not None else stored.get(part)

    mach = {}  # the AC mesh of the FEMM source (one per top speed: the parts with the same one share it)

    def femm_mesh(top_rpm: float):
        if top_rpm not in mach:
            if progress is not None:
                progress("AC losses: meshing the slots with resolved conductors…")
            mach[top_rpm] = am.build_winding_machine(am._unskewed(model), wd, f1_mesh_hz=top_rpm / 60.0 * model.pole_pairs)
        return mach[top_rpm]
    for part, scale in (("ac_rotation", 1.0), ("ac_open_circuit", 0.0)):
        if not plan.get(part):
            continue
        method = ac_method_of(part, plan)
        total = int((plan.get("counts") or {}).get(part, 1)) or 1
        report(part, 0, total)
        sw = basis(part) if ac_from_femm(part, plan) else None
        if sw is not None:
            top = max(float(ai["speed_rpm"]), float(ai["n_max"]))
            out = am.femm_operating_point(model, wd, method, sw, speed_rpm=ai["speed_rpm"], n_max_rpm=ai["n_max"],
                                          mach=femm_mesh(top), progress=progress, should_stop=should_stop)
        else:
            out = am.operating_point(model, wd, method, speed_rpm=ai["speed_rpm"], n_max_rpm=ai["n_max"],
                                     scale=scale, r_phase=ai["r_phase"], connection=ai["connection"], **common)
            if ac_from_femm(part, plan):  # (asked from FEMM, but no FEMM result at hand)
                out.notes.append("AC losses: no FEMM results to take the field from – own field run.")
        setattr(res, part, out)
        report(part, total, total)
    if plan.get("ac_map"):
        method = ac_method_of("ac_map", plan)
        total = int((plan.get("counts") or {}).get("ac_map", 1)) or 1
        report("ac_map", 0, total)
        lm = basis("ac_map") if ac_from_femm("ac_map", plan) else None
        if lm is not None and getattr(lm, "slot_edge", None) is not None:
            data = am.femm_map_table(model, wd, method, lm, n_max_rpm=ai["n_max"], n_freq=int(st["map_freqs"]),
                                     mach=femm_mesh(float(ai["n_max"])), progress=progress, should_stop=should_stop)
        else:
            data = am.map_table(model, wd, method, current_fractions=plan["em_current_fractions"],
                                gammas=plan["em_gammas"], field_fractions=plan.get("em_field_fractions"),
                                n_max_rpm=ai["n_max"], n_freq=int(st["map_freqs"]), **common)
            if ac_from_femm("ac_map", plan):
                data.notes.append("AC losses of the map: the loss map keeps no slot-outline values – own field runs "
                                  "per point.")
        if st.get("calibration", "off") != "off":
            am.calibrate(am.slice_models(model)[len(am.slice_models(model)) // 2], wd, data, st["calibration"],
                         n_max_rpm=ai["n_max"], r_phase=ai["r_phase"], connection=ai["connection"], **common)
        res.ac_map = data
        report("ac_map", total, total)


def run_study(model: FemmModel, plan: dict, *, headless: bool = True, workdir: str | None = None,
              progress: Callable[[str], None] | None = None,
              should_stop: Callable[[], bool] | None = None, instances: int = 0,
              part_progress: Callable[[str, int, int], None] | None = None) -> tuple[StudyResult, object]:
    """Run the analyses selected in ``plan`` (see ``settings.analysis_plan``) as one batch of
    solutions, spread over ``instances`` FEMM processes (0 = automatic). Returns ``(result, session)``
    with the main session; the caller closes it. ``part_progress(part, done, total)``: the solutions of every analysis
    (``PARTS`` keys; the totals of the demagnetisation grow with its steps) – reported only."""
    if not any(plan.get(k) for k in ("static", "rotation", "open_circuit", "fluxmap", "angle_sweep", "effmap",
                                     "effmap_temps", "mechanics", "thermal", "demag", "demag_crit", "demag_map",
                                     "demag_scmap", "simmodel", *AC_RUN_PARTS)):
        raise ValueError("Select at least one analysis.")
    t0 = time.perf_counter()
    say = progress or (lambda _msg: None)
    solver = plan.get("field_solver") or DEFAULT_SOLVER
    mech = None
    if plan.get("mechanics") and plan.get("mech_model") is not None:  # own FEMM session: meshes the rotor only
        from .mechanics import run_mechanics

        say("Mechanics: meshing the rotor sector…")
        if part_progress is not None:
            part_progress("mechanics", 0, 1)
        folder = work_folder(workdir)
        session = open_session(True, solver)
        try:
            say("Mechanics: solving the centrifugal load…")
            mech = run_mechanics(plan["mech_model"], session, folder)
        finally:
            session.close()
        if part_progress is not None:
            part_progress("mechanics", 1, 1)
    thermal = None
    if plan.get("thermal") and plan.get("thermal_spec") is not None:  # own FEMM session: heat-flow mesh
        from ..thermal.section_fe import solve_section

        say("Thermal: meshing and reducing the cross-section…")
        if part_progress is not None:
            part_progress("thermal", 0, 1)
        session = open_session(True, solver)
        try:
            thermal = solve_section(model, dict(plan["thermal_spec"]) | {"workdir": work_folder(workdir)},
                                    session=session)
        finally:
            session.close()
        if part_progress is not None:
            part_progress("thermal", 1, 1)
    if not any(plan.get(k) for k in ("static", "rotation", "open_circuit", "fluxmap", "angle_sweep", "effmap",
                                     "effmap_temps", "demag", "demag_crit", "demag_map", "demag_scmap", "simmodel")):
        res = StudyResult(model=model, fem_file="", mechanics=mech, thermal=thermal)
        run_ac_parts(model, plan, res, progress=progress, should_stop=should_stop, part_progress=part_progress)
        res.elapsed = time.perf_counter() - t0
        return res, None
    # the rotor mesh of the mechanics and the thermal heat-flow mesh run in their own sessions, the AC parts are not
    # FEMM: not solutions of the magnetic model
    n_ac = sum(int((plan.get("counts") or {}).get(p, 0)) for p in AC_RUN_PARTS if plan.get(p))  # (not FEMM)
    n = femm_instances(instances, max(1, int(plan.get("solutions") or 1) - int(bool(plan.get("mechanics")))
                                      - int(bool(plan.get("thermal"))) - n_ac))
    study = FemmStudy(model, headless=headless, workdir=workdir, progress=progress, should_stop=should_stop,
                      instances=n, part_progress=part_progress, solver=solver)
    res = StudyResult(model=model, fem_file=study.fem, instances=n, mechanics=mech, thermal=thermal)
    parts: list[tuple[str, object]] = []
    from . import skew

    def tagged(make):
        """``(jobs, assemble)`` of ``make()`` with the result tagged (the field of the study)."""
        jobs, asm = make()
        return jobs, (lambda r, s, asm=asm: study._tag(asm(r, s)))

    try:
        from . import adaptive

        if plan.get("effmap_temps") and not plan.get("effmap") and plan.get("effmap_adaptive"):
            # the extra loss maps alone: their levels placed as those of the loss maps would be (probes at T_mag)
            placed = adaptive.resolve(study, dict(plan) | {"effmap": True})
            plan = dict(plan) | {k: placed[k] for k in ("em_current_fractions", "em_field_fractions") if k in placed}
        plan = adaptive.resolve(study, plan)  # adaptive levels: the probes first, then the maps at the placed levels
        if plan.get("static"):
            parts.append(("static", skew.skewed(model, study.static_jobs, skew.combine_static)))
        if plan.get("rotation"):
            parts.append(("rotation", skew.skewed(model, lambda: study.rotation_jobs(
                plan["span_el"], plan["steps_per_60"], plan["speed_rpm"], plan.get("half_period", False)),
                skew.combine_sweep)))
        if plan.get("open_circuit"):  # no stator current; the field winding (EESM) keeps its current
            parts.append(("open_circuit", skew.skewed(model, lambda: study.rotation_jobs(
                plan["oc_span_el"], plan["oc_steps_per_60"], plan["speed_rpm"], plan.get("half_period", False),
                scale=0.0, label="open circuit"), skew.combine_sweep)))
        if plan.get("fluxmap"):
            grid = plan.get("map_grid", "dq")
            axes = ((plan["current_fractions"], plan["map_gammas"]) if grid == "polar"
                    else (plan["id_fractions"], plan["iq_fractions"]))
            levels = plan.get("field_fractions")
            rot = {"span_el": plan.get("map_span_el", 0.0), "steps_per_60": plan.get("map_steps_per_60", 6),
                   "half": plan.get("half_period", False)}
            if levels is not None and len(levels) > 1 and study.field_value:  # EESM: i_f as third axis
                parts.append(("fluxmap", skew.skewed(
                    model, lambda: study.flux_map_field_jobs(levels, grid, *axes, **rot), skew.combine_map)))
            else:
                make = study.flux_map_polar_jobs if grid == "polar" else study.flux_map_jobs
                parts.append(("fluxmap", skew.skewed(model, lambda: tagged(lambda: make(*axes, **rot)),
                                                     skew.combine_map)))
        if plan.get("simmodel"):  # the simulation model's own i_d × i_q maps, from θ_el = 0 (symmetric to the mirror)
            sim_axes = (plan["sim_id_fractions"], plan["sim_iq_fractions"])
            sim_levels = plan.get("sim_field_fractions")
            sim_rot = {"span_el": plan.get("sim_span_el", 0.0), "steps_per_60": plan.get("sim_steps_per_60", 6),
                       "half": plan.get("half_period", False), "start_el": 0.0}
            if sim_levels is not None and len(sim_levels) > 1 and study.field_value:  # EESM: i_f as third axis
                parts.append(("simmodel", skew.skewed(
                    model, lambda: study.flux_map_field_jobs(sim_levels, "dq", *sim_axes, **sim_rot),
                    skew.combine_map)))
            else:
                parts.append(("simmodel", skew.skewed(
                    model, lambda: tagged(lambda: study.flux_map_jobs(*sim_axes, **sim_rot)), skew.combine_map)))
        if plan.get("angle_sweep"):  # fast torque-speed basis: field current at I_f,max (EESM); HESM: per level
            parts.append(("angle_sweep", skew.skewed(
                model, lambda: tagged(lambda: study.current_angle_sweep_jobs(plan["gammas"],
                                                                             plan.get("ts_field_fractions"))),
                skew.combine_map)))
        if plan.get("effmap"):  # loss maps: one full-period rotation per current point
            parts.append(("lossmap", skew.skewed(model, lambda: study.loss_map_jobs(
                plan["em_current_fractions"], plan["em_gammas"], plan["em_positions"], plan.get("em_field_fractions"),
                plan.get("loss_alpha", 2.0), plan.get("half_period", False), bool(plan.get("em_flux_only")),
                float(plan.get("em_flux_span", 360.0))),
                skew.combine_lossmap)))
        out = (study.execute([p for _, p in parts], names=[("effmap" if name == "lossmap" else name)
                                                         for name, _ in parts]) if parts else [])
        for (name, _), value in zip(parts, out, strict=True):
            setattr(res, name, value)
        if plan.get("demag") or plan.get("demag_crit"):  # after the rest: the short circuit may need this run's maps
            study.part = "demag" if plan.get("demag") else "demag_crit"
            _run_demag_parts(study, plan, res)
        if plan.get("demag_map"):
            study.part = "demag_map"
            res.demag_map = _run_demag_map(study, plan)
        if plan.get("demag_scmap"):  # needs the loss maps (efficiency map operating points)
            study.part = "demag_scmap"
            res.demag_scmap = _run_demag_scmap(study, plan, res)
    except BaseException:
        study.close()
        raise
    study.close_helpers()
    if plan.get("effmap_temps"):
        res.lossmap_temps = _run_lossmap_temps(model, plan, n, workdir, progress, should_stop, part_progress)
    try:  # the AC losses of the stator winding: own 2D FE (the FEMM session stays open meanwhile)
        run_ac_parts(model, plan, res, progress=progress, should_stop=should_stop, part_progress=part_progress)
    except BaseException:
        study.close()
        raise
    if res.static is not None:  # the field pictures on the mesh of the single position (stored once)
        for part in (res.fluxmap, res.angle_sweep, res.lossmap, res.demag, res.demag_crit):
            fs = getattr(part, "fields", None)
            if fs is not None and fs.base is study._field_base:
                fs.base = res.static
    res.elapsed = time.perf_counter() - t0
    return res, study.f


def magnet_model(model: FemmModel, hc: float) -> FemmModel:
    """The model with the magnets' coercivity H_c [A/m] of another temperature (B_r(T) = μ0·μr·H_c; nothing else
    changes)."""
    mats = dict(model.materials)
    mats["Magnet"] = dict(mats["Magnet"]) | {"Hc": float(hc)}
    return dataclasses.replace(model, materials=mats)


def _run_lossmap_temps(model: FemmModel, plan: dict, instances: int, workdir, progress, should_stop,
                       part_progress) -> dict:
    """The loss maps at the magnet temperatures of ``plan["effmap_temps_hc"]`` (thermal coupling both ways): the
    same points as the loss maps, the magnet coercivity of each temperature. Each in its own headless study (own
    work folder: the main model file stays as it is); the field pictures are not kept."""
    from . import skew

    out = {}
    temps = sorted((plan.get("effmap_temps_hc") or {}).items())
    for k, (t_mag, hc) in enumerate(temps):
        m_t = magnet_model(model, hc)
        sub = os.path.join(work_folder(workdir), f"magnet_temp_{k}")
        say = progress or (lambda _msg: None)
        say(f"Loss maps at the magnet temperature {t_mag:g} °C ({k + 1}/{len(temps)})…")
        st = FemmStudy(m_t, headless=True, workdir=sub, progress=progress, should_stop=should_stop,
                       instances=instances, part_progress=part_progress, solver=plan.get("field_solver") or DEFAULT_SOLVER)
        try:
            job = skew.skewed(m_t, lambda st=st: st.loss_map_jobs(
                plan["em_current_fractions"], plan["em_gammas"], plan["em_positions"], plan.get("em_field_fractions"),
                plan.get("loss_alpha", 2.0), plan.get("half_period", False)), skew.combine_lossmap)
            lm = st.execute([job], names=["effmap_temps"])[0]
        finally:
            st.close()
        if hasattr(lm, "fields"):
            lm.fields = None
        out[float(t_mag)] = lm
    return out


def _run_demag(study: FemmStudy, plan: dict, res: StudyResult):
    """The load cases of the demagnetisation analyses (the check; the critical current re-solves along them,
    :func:`_run_demag_crit`): no load, overcurrent and a q-axis solution, the custom operating point, then the
    short-circuit peak (see :func:`_run_short_circuit`) and its solution. A hybrid excitation (HESM): the field current
    of the cases is the more demagnetising end of I_f,min … I_f,max (:func:`_demag_field_level`)."""
    from .demag import CHECK_CASES, DemagResult

    m = study.model
    p = plan["demag_settings"]
    i_rated = study.amplitude
    if i_rated <= 0:
        raise ValueError("The demagnetisation check needs a maximum current Î_max > 0 "
                         "(Operating Point › Drive Limits).")
    rot = _demag_positions(m, p)
    k_oc = float(p["k_oc"])
    keeper = _FieldKeeper(study)  # the field of every load case at its first position
    notes = []
    level = _demag_field_level(study, p, rot, keeper)
    own = []  # the custom operating point: i_d = −Î·sin γ, i_q = Î·cos γ (at the field level of the check: after it)
    if p.get("own"):
        g = math.radians(float(p.get("own_gamma", 90.0)))
        i_own = float(p.get("own_current", 0.0))
        own = [study.demag_jobs("own", -i_own * math.sin(g), i_own * math.cos(g), rot, keeper=keeper)]
    if level is None:
        first = [study.demag_jobs("noload", 0.0, 0.0, rot, full_first=True, keeper=keeper),
                 study.demag_jobs("overcurrent", -k_oc * i_rated, 0.0, rot, keeper=keeper),
                 study.demag_jobs("q_axis", 0.0, i_rated, rot[:1], keeper=keeper), *own]
        (noload, base), (oc, _), (qax, _), *own_out = study.execute(first, "Demagnetisation")
    else:  # the cases solved at both ends: those of the chosen one, the rest at it
        solved, note = level
        notes.append(note)
        (noload, base), oc = solved["noload"], solved.get("overcurrent", (None, None))[0]
        rest = [study.demag_jobs("q_axis", 0.0, i_rated, rot[:1], keeper=keeper), *own]
        if oc is None:
            rest.append(study.demag_jobs("overcurrent", -k_oc * i_rated, 0.0, rot, keeper=keeper))
        out_rest = study.execute(rest, "Demagnetisation")
        qax = out_rest[0][0]
        own_out = out_rest[1:1 + len(own)]
        oc = out_rest[-1][0] if oc is None else oc
    cases = {"noload": noload, "overcurrent": oc, "q_axis": qax}
    if own_out:
        cases["own"] = own_out[0][0]
    checks = tuple(c for c in CHECK_CASES if p.get(c))
    sc, sc_basis = None, ""
    if p.get("short_circuit"):
        sc, cases["short_circuit"], sc_basis, msg = _run_short_circuit(study, plan, res, rot, keeper, noload, oc, qax)
        notes += msg
    md = study.magnet_field_data()
    from . import skew

    out = DemagResult(base=base, elements=md["elements"], areas=md["areas"], piece=md["piece"],
                      rotor_angles=skew.rotor_angles(m, rot),
                      temp=float(p.get("temp", 20.0)), mu_r=md["mu_r"], hc=md["hc"], i_rated=i_rated,
                      current_unit=study.current_unit, cases=cases, short_circuit=sc, checks=checks, k_oc=k_oc,
                      notes=notes, sc_basis=sc_basis)
    out.skew_slices = max(1, len(skew.offsets(m)))  # rotor_angles: every position of every slice
    if getattr(study, "demag_field", None) is not None and study.field_value:  # hybrid excitation
        out.field_current, out.field_unit = study.demag_field * study.field_value, study.field_unit
        out.field_screen = dict(getattr(study, "demag_screen", {}) or {})
        out.field_noload_psi = dict(getattr(study, "demag_noload_psi", {}) or {})
    out.fields = keeper.result()
    return out


def _run_demag_parts(study: FemmStudy, plan: dict, res: StudyResult) -> None:
    """The demagnetisation check (``plan["demag"]``) and the critical current (``plan["demag_crit"]``) into ``res``:
    the load cases solved once for both – or those of stored results whose settings are current
    (``plan["demag_cases"]``, :func:`torqueforge.core.prepare_demag`: the check or the critical current of an earlier
    run) – then the critical current re-solved along them."""
    cases = plan.get("demag_cases")
    if cases is None:
        cases = _run_demag(study, plan, res)
    else:
        study.say("Demagnetisation: the load cases of the stored results are taken (not solved again)…")
        _take_field_level(study, cases)
    if plan.get("demag"):
        res.demag = _check_of(cases)
    if plan.get("demag_crit"):
        res.demag_crit = _run_demag_crit(study, plan, cases)


def _check_of(cases):
    """The check of the load cases ``cases`` (a DemagResult): without solutions along the cases (stored results of the
    critical current carry them – the check takes only the cases)."""
    if not getattr(cases, "ladders", None):
        return cases
    out = copy.copy(cases)
    out.ladders, out.notes = {}, list(cases.notes)
    return out


def _take_field_level(study: FemmStudy, cases) -> None:
    """A hybrid excitation (HESM): the field level of stored load cases (their more demagnetising end) for the
    solutions of this run that follow them (the critical current, the d-q map)."""
    f = getattr(cases, "field_current", None)
    if f is not None and getattr(study, "hybrid", False) and study.field_value:
        study.demag_field = float(f) / study.field_value


def _run_demag_crit(study: FemmStudy, plan: dict, cases):
    """The critical current: the load cases ``cases`` (of the check of this run or stored ones, a DemagResult) re-solved
    along their current directions (:func:`_refine_critical`) – a new DemagResult with these solutions
    (``ladders``); the cases themselves are shared with the check. A hybrid excitation: at the field level of the
    cases."""
    p = plan["demag_settings"]
    out = copy.copy(cases)
    out.ladders, out.notes = {}, list(cases.notes)
    _take_field_level(study, cases)
    _refine_critical(study, p, out, _demag_positions(study.model, p))
    return out


def _demag_field_level(study: FemmStudy, p: dict, rot, keeper: _FieldKeeper | None = None):
    """Hybrid excitation (HESM, ``p["field_ends"]``): the field current of the demagnetisation check. The field winding
    acts on the magnets like a second, rotor-fixed d-axis current: whether a field current against the magnets'
    polarity or one with it drives H against their magnetisation depends on the flux path – magnets in series with the
    field winding's flux are demagnetised by the field current that weakens them, magnets in a parallel path (between
    the poles) can also be by the one that strengthens the air-gap flux, which the winding then drives partly back
    through them. Neither is assumed. H_∥ is (up to saturation) linear in i_f, so the worst field current is an end of
    −I_f,max … I_f,max. Both ends are solved – no load and the overcurrent (unchecked: no load) – and the one with the
    lower H_∥ at the tolerated volume share (:func:`demag.field_at_share`) is the field level of the check
    (``study.demag_field``; ``study.demag_screen``: that H per end [A/m]). Returns None for every other machine, else
    ``({case name: (DemagCase, full result)} at the chosen end, note)``."""
    from .demag import field_at_share

    ends = p.get("field_ends")
    if not ends or not getattr(study, "hybrid", False) or not study.field_value:
        return None
    by = "overcurrent" if p.get("overcurrent", True) else "noload"
    k_oc, i_rated = float(p["k_oc"]), study.amplitude
    parts, names = [], []
    for f in ends:
        parts.append(study.demag_jobs("noload", 0.0, 0.0, rot, full_first=True, keeper=keeper, field=f))
        names.append((f, "noload"))
        if by == "overcurrent":
            parts.append(study.demag_jobs("overcurrent", -k_oc * i_rated, 0.0, rot, keeper=keeper, field=f))
            names.append((f, "overcurrent"))
    study.say("Demagnetisation: both ends of the field current range…")
    out = study.execute(parts, "Demagnetisation (field current range)")
    solved = {}
    for (f, name), res in zip(names, out, strict=True):
        solved.setdefault(f, {})[name] = res
    area = np.asarray(study.magnet_field_data()["areas"], dtype=float)
    tol = float(p.get("tol", 0.01))
    h = {f: field_at_share(solved[f][by][0].hpar, area, tol) for f in ends}
    worst = min(ends, key=lambda f: h[f])
    other = next(f for f in ends if f != worst)
    study.demag_field = float(worst)
    study.demag_screen = {float(f) * study.field_value: h[f] for f in ends}
    # the no-load flux at both ends (solved anyway): shown with the check
    study.demag_noload_psi = {float(f) * study.field_value: float(solved[f]["noload"][0].psi_d) for f in ends}
    unit = study.field_unit or "A"
    cur = lambda f: f"{f * study.field_value:.4g} {unit}"
    why = ("a negative field current opposes the magnets and adds to the field against their magnetisation"
           if worst < 0 else
           "the other end aids the magnets more and relieves them" if worst < other else
           "here the field current that aids the magnets in the air gap is the more demagnetising one: the field "
           "winding drives part of its flux back through the magnets (a parallel flux path)")
    case = "overcurrent (−i_d = k_OC·Î_max)" if by == "overcurrent" else "no load"
    note = (f"Hybrid excitation (field current range i_f = {cur(min(ends))} … {cur(max(ends))}): the check runs at "
            f"i_f = {cur(worst)}, "
            f"the more demagnetising end of the field current range – {why}. At {case} {tol * 100:g} % of the magnet "
            f"volume lies below H_∥ = {h[worst] / 1e3:.4g} kA/m at i_f = {cur(worst)} and {h[other] / 1e3:.4g} kA/m at "
            f"i_f = {cur(other)}. Every case and the critical current are solved at i_f = {cur(worst)}.")
    return solved[worst], note


def _sc_basis(study: FemmStudy, plan: dict, res: StudyResult, need: bool):
    """Flux data for the operating point before the short circuit and its base speed: ``(basis, kind)`` – the flux
    maps or the current angle sweep of this run or stored ones (``plan["demag_basis"]``), else (if ``need``) a current
    angle sweep of its own (the angles of the fast torque–speed method), so the result does not depend on other
    analyses."""
    from . import skew

    basis = plan.get("demag_basis") or res.fluxmap or res.angle_sweep
    if basis is not None:
        return basis, "fluxmap" if hasattr(getattr(basis, "top", basis), "interpolators") else "angle_sweep"
    if not need:
        return None, ""
    gammas = plan.get("gammas")
    gammas = np.linspace(0.0, 90.0, 10) if gammas is None else gammas
    study.say("Demagnetisation: current angle sweep at Î_max (operating point before the short circuit)…")
    (basis,) = study.execute([skew.skewed(study.model, lambda: study.current_angle_sweep_jobs(gammas),
                                          skew.combine_map)], "Demagnetisation: current angle sweep")
    return basis, "own_sweep"


COLD_COPPER_FACTOR = 1.0 / (1.0 + 0.00393 * (100.0 - 20.0))  # R(20 °C) / R(100 °C) of copper


def _cold_resistance(p: dict) -> tuple[float | None, str]:
    """Resistance of a cold winding (20 °C) for the note on the damping, with a label."""
    r = float(p.get("r_phase", 0.0))
    if not r > 0:
        return None, ""
    t_w = p.get("winding_temp")
    if t_w is not None:
        if float(t_w) <= 20.0:
            return None, ""
        return r / (1.0 + 0.00393 * (float(t_w) - 20.0)), f"copper at 20 °C instead of {float(t_w):g} °C"
    return r * COLD_COPPER_FACTOR, "e.g. copper at 20 °C instead of 100 °C"


def _run_short_circuit(study: FemmStudy, plan: dict, res: StudyResult, rot, keeper, noload, oc, qax):
    """The short circuit of the check and the FEMM solution at its peak: ``(ShortCircuitResult, DemagCase, basis kind,
    notes)``. Method "auto": the flux maps if they cover the whole transient (exact), else the saturated FEMM
    characteristics re-solved at the peak (:func:`short_circuit.saturated_short_circuit`); "maps" and "linear" as
    chosen (labelled where they are not conservative); "manual": −k_SC·Î."""
    from .short_circuit import Q_FRACTIONS, linear_parameters, prefault_point, saturated_short_circuit, short_circuit

    m = study.model
    p = plan["demag_settings"]
    i_rated = study.amplitude
    k_oc = float(p["k_oc"])
    notes = []
    want = p["method"]
    if study.current_unit != "A" and want != "manual":
        notes.append("Short circuit: the flux-map / saturated / linear models need absolute currents ('Turns & phase "
                     "current' excitation) – the manual factor is used.")
        want = "manual"
    if want == "manual":  # the peak only: no speed, resistance or operating point enter
        sc = short_circuit("manual", speed_rpm=math.nan, pole_pairs=m.pole_pairs, r_phase=math.nan, i_rated=i_rated,
                           k_manual=float(p.get("k_sc", 2.0)))
        sc.i_d0 = sc.i_q0 = math.nan
        (case, _), = study.execute([study.demag_jobs("short_circuit", sc.peak_id, sc.peak_iq, rot, keeper=keeper)],
                                   "Demagnetisation")
        return sc, case, "", notes
    need = p.get("prefault") == "mtpa" or p.get("speed_mode", "base") == "base"
    basis, kind = _sc_basis(study, plan, res, need)
    from .fluxmap import is_flux_map

    maps_ok = is_flux_map(basis)  # (a current angle sweep is not a flux map)
    own = (noload.psi_d, (oc.psi_d - noload.psi_d) / (-k_oc * i_rated), qax.psi_q / i_rated)
    linear = linear_parameters(basis, i_rated) if basis is not None else own
    src = {"fluxmap": "the flux maps", "angle_sweep": "the current angle sweep",
           "own_sweep": "the check's current angle sweep"}.get(kind, "the demagnetisation solutions (no load, −k_OC·Î, "
                                                                  "i_q = Î)")
    pre = prefault_point(p["prefault"], basis, i_rated, float(p.get("current", 0.0)), float(p.get("gamma", 0.0)),
                         linear)
    speed, speed_note = _sc_speed(p, plan, basis, linear, i_rated, m.pole_pairs)
    r_phase = float(p.get("r_phase", 0.0))
    r_cold, cold_label = _cold_resistance(p)
    kw = {"speed_rpm": speed, "pole_pairs": m.pole_pairs, "r_phase": r_phase, "i_rated": i_rated, "prefault": pre,
          "r_cold": r_cold}
    study.say(f"Demagnetisation: short-circuit transient at {speed:.0f} rpm…")
    sc, method_notes = None, []
    if want == "linear":
        sc = short_circuit("linear", linear=linear, **kw)
        method_notes.append(f"Linear parameters from {src}.")
    elif maps_ok and want in ("auto", "maps"):
        sc = short_circuit("maps", maps=basis, within=want == "auto", **kw)
        if sc is None:
            method_notes.append(f"The flux maps (up to {getattr(basis, 'top', basis).max_current:.0f} A) do not cover "
                                "the short circuit: saturated FEMM characteristics instead.")
        elif not any("leaves the flux maps" in n for n in sc.notes):
            method_notes.append("The flux maps cover the whole short circuit (saturation and cross coupling exact "
                                "within the maps).")
    elif want == "maps":
        method_notes.append("Short circuit: no flux maps for these inputs – saturated FEMM characteristics instead "
                            "(tick 'Flux map generation' with a range k covering the short circuit for the flux-map "
                            "simulation).")
    case = None
    if sc is None:  # saturated FEMM characteristics, re-solved at the peak
        q_fr = [f for f in Q_FRACTIONS if abs(f - 1.0) > 1e-9]
        parts = [study.demag_jobs("q_axis", 0.0, f * i_rated, rot[:1]) for f in q_fr]
        if any(pre):
            parts.append(study.demag_jobs("prefault", pre[0], pre[1], rot))
        study.say("Demagnetisation: saturated characteristics of the short circuit…")
        sols = study.execute(parts, "Demagnetisation: short circuit")
        q_points = {f * i_rated: c.psi_q for f, (c, _) in zip(q_fr, sols, strict=False)} | {i_rated: qax.psi_q}
        psi_pre = (sols[-1][0].psi_d, sols[-1][0].psi_q) if any(pre) else (noload.psi_d, noload.psi_q)
        last = []

        def solve(i_d: float, i_q: float) -> tuple[float, float]:
            (c, _), = study.execute([study.demag_jobs("short_circuit", i_d, i_q, rot, keeper=keeper)],
                                    f"Demagnetisation: short circuit at i_d = {i_d:.0f} {study.current_unit}")
            last.append(c)
            return c.psi_d, c.psi_q

        sc = saturated_short_circuit(solve, psi_prefault=psi_pre, q_points=q_points,
                                     d_points=[(-k_oc * i_rated, oc.psi_d), (0.0, noload.psi_d)], **kw)
        case = last[-1]
    sc.notes[:0] = [speed_note, *method_notes]
    if math.isfinite(sc.cold_id):
        sc.notes.append(f"R_s = {r_phase * 1e3:.4g} mΩ (winding temperature of the inputs). A cold winding damps "
                        f"less: with R_s = {sc.r_cold * 1e3:.4g} mΩ ({cold_label}) the peak is i_d = "
                        f"{sc.cold_id:.0f} A – check the coldest case with its winding temperature.")
    if case is None:
        (case, _), = study.execute([study.demag_jobs("short_circuit", sc.peak_id, sc.peak_iq, rot, keeper=keeper)],
                                   "Demagnetisation")
    return sc, case, kind, notes


def _refine_critical(study: FemmStudy, p: dict, out, rot) -> None:
    """Re-solve the checked cases along their current direction at the critical current until a solution lies within
    1 % of it (``DemagResult.ladders``), then for the critical current over the magnet temperature until solutions
    bracket it within ×1.5 (see :mod:`.demag`). Needs the coercivity data of the run (``p["coercivity"]``)."""
    from .demag import MAX_CURVE_REFINE, MAX_REFINE, DemagData, curve_temperatures, refinement_current, solved_ladder

    if not out.checks or not p.get("refine", True):
        return
    coer = p.get("coercivity")
    if not coer:
        out.notes.append("The critical current was not re-solved (no coercivity data passed to the run): it is a "
                         "linear estimate between the solutions.")
        return
    data = DemagData(hcj20=float(coer["hcj20"]), alpha_hcj=float(coer["alpha_hcj"]), alpha_br=float(coer["alpha_br"]),
                     knee=float(coer.get("knee", 0.9)), temp=out.temp,
                     tw_max=float(coer.get("tw_max", math.nan)), label=str(coer.get("label", "")))
    tol = float(p.get("tol", 0.01))
    area = np.asarray(out.areas, dtype=float)
    cap = {n: 4.0 * max(out.cases[n].current, out.i_rated) for n in out.checks}
    temps = curve_temperatures(out, data)
    for curve, n_max in ((None, MAX_REFINE), (temps, MAX_CURVE_REFINE)):
        count = dict.fromkeys(out.checks, 0)
        while True:
            todo = []
            for name in out.checks:
                if count[name] >= n_max:
                    continue
                cur, h = solved_ladder(out, name)
                i = refinement_current(cur, h, area, data, out.temp, tol, cap[name], curve, low=0.25 * out.i_rated)
                if i is not None:
                    todo.append((name, i))
            if not todo:
                break
            parts = []
            for name, i in todo:
                c = out.cases[name]
                parts.append(study.demag_jobs(name, c.i_d * i / c.current, c.i_q * i / c.current, rot))
                count[name] += 1
            what = "over the temperature" if curve is not None else "re-solved at the estimate"
            study.say(f"Demagnetisation: critical current {what}…")
            for (name, _), (case, _) in zip(todo, study.execute(parts, f"Demagnetisation: critical current {what}"),
                                            strict=True):
                out.ladders.setdefault(name, []).append(case)


def _demag_positions(m: FemmModel, p: dict) -> np.ndarray:
    """Rotor positions of the demagnetisation solutions: over one slot pitch [deg mech.]."""
    n_pos = max(1, int(p["positions"]))
    pitch = 360.0 / max(int(m.slots), 1)
    return m.rotor_angle_deg + np.arange(n_pos) * pitch / n_pos


def _sc_model(study: FemmStudy, want: str, basis, own_linear=None):
    """Short-circuit model of a demagnetisation analysis: ``(method, basis, linear, source, notes)`` – the method
    ("maps", "linear", "manual") the inputs allow for ``want`` ("auto", "maps", "linear", "manual"), the flux data and
    the linear parameters (ψ_PM, L_d, L_q) from ``basis`` or ``own_linear``."""
    from .short_circuit import linear_parameters

    notes = []
    from .fluxmap import is_flux_map

    maps_ok = is_flux_map(basis)  # (a current angle sweep is not a flux map)
    method = want
    if study.current_unit != "A" and method != "manual":
        notes.append("Short circuit: the flux-map / linear models need absolute currents ('Turns & phase current' "
                     "excitation) – the manual factor is used.")
        method = "manual"
    if method == "auto":
        method = "maps" if maps_ok else "linear"
    if method == "maps" and not maps_ok:
        notes.append("Short circuit: no flux maps for these inputs – the linear model is used (tick 'Flux map "
                     "generation' or a torque–speed method with flux maps for the flux-map simulation).")
        method = "linear"
    linear, src = None, ""
    if basis is not None:
        linear = linear_parameters(basis, study.amplitude)
        src = "flux maps" if maps_ok else "current angle sweep"
    elif own_linear is not None:  # from the solutions of the check itself: ψ_PM at no load, L_d at −k_OC·Î, L_q at Î
        linear = own_linear
        src = "the demagnetisation solutions (no load, −k_OC·Î, i_q = Î)"
    if method == "linear" and linear is None:
        raise ValueError("Short circuit: no flux data for the linear model.")
    return method, basis, linear, src, notes


def _sc_speed(p: dict, plan: dict, basis, linear, i_rated: float, pole_pairs: int) -> tuple[float, str]:
    """Speed of the short circuit of the check and a note on it: the base speed (MTPA at Î_max at the voltage limit), the
    speed range n_max if that is lower, or the manual speed."""
    from ..winding import phase_voltage_limit
    from .short_circuit import base_speed, flux_at, prefault_point

    n_max = float(plan.get("n_max", 10000.0))
    if p.get("speed_mode", "base") == "manual":
        n = float(p.get("speed", 3000.0))
        return n, f"Short circuit at the manual speed {n:.0f} rpm."
    i_mtpa = prefault_point("mtpa", basis, i_rated, linear=linear)
    v_max = phase_voltage_limit(float(p.get("u_dc", 400.0)), p.get("connection", "star"))
    n_b = base_speed(flux_at(basis, linear, *i_mtpa), i_mtpa, float(p.get("r_phase", 0.0)), v_max, pole_pairs)
    if not n_b > 0:
        return n_max, (f"Short circuit at n_max = {n_max:.0f} rpm: the voltage limit ({v_max:.0f} V) does not even "
                       "carry Î_max at standstill.")
    if n_b > n_max:
        return n_max, (f"Short circuit at n_max = {n_max:.0f} rpm (the base speed {n_b:.0f} rpm lies above the speed "
                       "range).")
    return n_b, (f"Short circuit at the base speed {n_b:.0f} rpm (MTPA at Î_max = {i_rated:g} A reaches the voltage limit "
                 f"{v_max:.0f} V).")


def _magnet_min(case) -> np.ndarray:
    """H_∥ of every magnet element at its worst rotor position."""
    return case.hpar.min(axis=0).astype(np.float32)


def _run_demag_map(study: FemmStudy, plan: dict):
    """Demagnetisation over the d-q plane: the current vectors of a polar grid (I × γ) over the positions. A hybrid
    excitation: at the field level of the check (``study.demag_field`` of this run, else of the stored check –
    ``plan["demag_field"]`` –, else the more demagnetising end found here, :func:`_demag_field_level`)."""
    from .demag import DemagMap

    p = plan["demag_settings"]
    rot = _demag_positions(study.model, p)
    if p.get("field_ends") and getattr(study, "hybrid", False) and getattr(study, "demag_field", None) is None:
        if plan.get("demag_field") is not None:
            study.demag_field = float(plan["demag_field"])
        else:
            _demag_field_level(study, p, rot)
    currents = study.amplitude * np.asarray(plan["demag_map_fractions"], dtype=float)
    gammas = np.asarray(plan["demag_map_gammas"], dtype=float)
    points = [(0, None)] + [(a, b) for a in range(1, len(currents)) for b in range(len(gammas))]  # no load once
    parts = []
    for a, b in points:
        g = 0.0 if b is None else math.radians(gammas[b])
        parts.append(study.demag_jobs("map", -currents[a] * math.sin(g), currents[a] * math.cos(g), rot))
    out = study.execute(parts, "Demagnetisation map")
    md = study.magnet_field_data()
    hmin = np.zeros((len(currents), len(gammas), len(md["elements"])), dtype=np.float32)
    for (a, b), (case, _) in zip(points, out, strict=True):
        if b is None:
            hmin[a, :] = _magnet_min(case)
        else:
            hmin[a, b] = _magnet_min(case)
    out = DemagMap(currents=currents, gammas=gammas, hpar_min=hmin, i_rated=study.amplitude,
                   current_unit=study.current_unit, temp=float(p.get("temp", 20.0)))
    if getattr(study, "demag_field", None) is not None and study.field_value:  # hybrid excitation
        out.field_current, out.field_unit = study.demag_field * study.field_value, study.field_unit
        out.field_range = tuple(float(f) * study.field_value for f in p.get("field_ends") or ())
    return out


def _run_demag_scmap(study: FemmStudy, plan: dict, res: StudyResult):
    """Short circuit from operating points of the efficiency map: the transient of every point at its speed, then the
    FEMM solution of its most demagnetising instant."""
    from .demag import ShortCircuitMap
    from .short_circuit import lossmap_flux_map, short_circuit, short_circuit_points

    p = plan["demag_settings"]
    lm = res.lossmap or plan.get("demag_lossmap")
    if lm is None:
        raise ValueError("The short-circuit map needs the loss maps of the efficiency map – tick 'Efficiency map'.")
    study.say("Short-circuit map: operating points from the efficiency map…")
    em = plan["demag_effmap"](lm)  # efficiency map of the chosen strategy (live inputs of the caller)
    pts = short_circuit_points(em, int(plan["demag_scmap_ns"]), int(plan["demag_scmap_nt"]))
    if not pts:
        raise ValueError("The efficiency map has no operating points for the short-circuit map.")
    basis = plan.get("demag_basis") or res.fluxmap
    if basis is None or not hasattr(getattr(basis, "top", basis), "interpolators"):
        basis = lossmap_flux_map(lm)  # the fluxes of the loss map (up to Î, continued beyond)
    method, basis, linear, _src, notes = _sc_model(study, p["method"], basis)
    scs = []
    for k, (n, t, i_d, i_q) in enumerate(pts):  # the transients (no FEMM): tell the user what is going on
        if study.should_stop():
            raise RuntimeError("Cancelled.")
        study.say(f"Short-circuit map: transient {k + 1}/{len(pts)} at {n:.0f} rpm / {t:.1f} Nm "
                  f"({'flux maps' if method == 'maps' else method})…")
        scs.append(short_circuit(method, speed_rpm=n, pole_pairs=study.model.pole_pairs,
                                 r_phase=float(p.get("r_phase", 0.0)), i_rated=study.amplitude, prefault=(i_d, i_q),
                                 maps=basis if method == "maps" else None, linear=linear,
                                 k_manual=float(p.get("k_sc", 2.0))))
    beyond = sum(any("leaves the flux maps" in n for n in sc.notes) for sc in scs)
    if beyond:
        notes.append(f"{beyond} of {len(scs)} short circuits leave the flux data – continued linearly beyond them "
                     "(extend the flux map range k for the saturation there).")
    rot = _demag_positions(study.model, p)
    out = study.execute([study.demag_jobs("short_circuit", sc.peak_id, sc.peak_iq, rot) for sc in scs],
                        "Short-circuit map")
    arr = lambda k: np.array([q[k] for q in pts], dtype=float)
    return ShortCircuitMap(speed=arr(0), torque=arr(1), i_d0=arr(2), i_q0=arr(3),
                           peak_id=np.array([sc.peak_id for sc in scs]), peak_iq=np.array([sc.peak_iq for sc in scs]),
                           hpar_min=np.stack([_magnet_min(c) for c, _ in out]), strategy=em.label, method=method,
                           env_speed=np.asarray(em.speed_rpm), envelope=np.asarray(em.envelope),
                           temp=float(p.get("temp", 20.0)), notes=notes)


def solve(model: FemmModel, *, headless: bool = True, workdir: str | None = None, session=None,
          progress: Callable[[str], None] | None = None) -> tuple[FemmResult, object]:
    """Build, mesh, solve and post-process one position. Returns ``(result, session)``; the caller
    closes the session (keep it open to inspect the solution in the FEMM window)."""
    t0 = time.perf_counter()
    study = FemmStudy(model, headless=headless, workdir=workdir, session=session, progress=progress)
    result = study.static()
    result.solve_seconds = time.perf_counter() - t0
    return result, study.f


def rotate_rotor_nodes(nodes: np.ndarray, tri: np.ndarray, groups: np.ndarray, angle_deg: float) -> np.ndarray:
    """The AGE only rotates the rotor *field*; rotate the rotor mesh nodes for display."""
    if not angle_deg:
        return nodes
    out = nodes.copy()
    rotor_nodes = np.unique(tri[np.isin(groups, ROTOR_GROUPS)])
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    x, y = nodes[rotor_nodes, 0], nodes[rotor_nodes, 1]
    out[rotor_nodes, 0], out[rotor_nodes, 1] = c * x - s * y, s * x + c * y
    return out


@dataclass
class SweepResult:
    """Multistatic rotation: rotor and stator currents advance synchronously."""

    base: FemmResult  # full result of the first position (mesh, air-gap field)
    angle_el: np.ndarray  # electrical angle travelled from the start position [deg]
    rotor_angle_mech: np.ndarray  # absolute rotor position [deg mech.]
    torque: np.ndarray  # [Nm]
    flux_linkage: np.ndarray  # (N, 3) [Wb]
    currents: np.ndarray  # (N, 3) phase currents [A] (current density [A/mm²] for J excitation)
    current_unit: str
    b_steps: list[np.ndarray]  # |B| per element for every position
    b_vec_steps: list[np.ndarray]  # (B_x, B_y) per element for every position (element frame)
    span_el: float
    speed_rpm: float
    solve_seconds: float
    a_steps: list = field(default_factory=list)  # A_z per element for every position (flux lines)
    field_flux_linkage: np.ndarray | None = None  # (N,) of the whole field winding [Wb] (EESM), else None
    h_vec_steps: list = field(default_factory=list)  # (H_x, H_y) per element for every position [A/m]
    j_steps: list = field(default_factory=list)  # J_z per element for every position [A/mm²]
    connection: str = "star"  # of the phase windings (set live like speed_rpm): line quantities only

    def field_voltage(self, r_f: float | None):
        """Field winding voltage over the rotation: ``(angle_el, U_R = R_f·I_f, u_ind = dψ_f/dt)`` [V] (None
        without a field winding). The ripple of ψ_f repeats with the computed range (periodic derivative)."""
        psi = self.field_flux_linkage
        if psi is None or len(psi) < 3:
            return None
        fe = self.model.field_excitation
        omega_el = self.speed_rpm / 60.0 * 2 * math.pi * self.model.pole_pairs
        from .analysis import spectral_derivative  # (analysis imports this module)

        # every resolved harmonic of ψ_f differentiated exactly (a central difference damps harmonic n by sin(nΔ)/(nΔ))
        u_ind = spectral_derivative(np.asarray(psi, dtype=float), math.radians(self.span_el)) * omega_el
        u_r = (r_f or 0.0) * float(fe.get("value", 0.0)) if fe.get("unit") == "A" and r_f else math.nan
        return self.angle_el, u_r, u_ind

    @property
    def model(self) -> FemmModel:
        return self.base.model

    @property
    def full_period(self) -> bool:
        return self.span_el > 359

    def b_period_stats(self) -> tuple[np.ndarray, np.ndarray] | None:
        """``(mean |B|, max |B|)`` per element over one electrical period [T], or None if the rotation covers less
        than a full period. The values are per element of the mesh, whose rotor part turns with the rotor: every
        value belongs to one material point of stator or rotor (the iron utilisation). The positions are equally
        spaced over the period with the end point excluded, so their plain mean is the trapezoidal rule of the
        periodic |B(t)| (a half-wave solved period is already completed in ``b_steps``)."""
        if not self.full_period or not self.b_steps:
            return None
        # (not cached on the instance: the project files store every attribute of the results)
        b = np.asarray(self.b_steps, dtype=float)  # (N, M)
        return b.mean(axis=0), b.max(axis=0)

    def nodes_at(self, k: int) -> np.ndarray:
        b = self.base
        return rotate_rotor_nodes(b.nodes_unrotated, b.elements, b.element_groups, self.rotor_angle_mech[k])

    def flux_linkage_full_period(self) -> tuple[np.ndarray, np.ndarray]:
        """(electrical angle, ψ_abc) over a full period; reconstructed if only 1/6 was computed."""
        from .analysis import reconstruct_full_period

        psi = self.flux_linkage
        if self.span_el < 359:
            psi = reconstruct_full_period(psi)
        return np.linspace(0, 360, len(psi), endpoint=False), psi

    def back_emf(self) -> tuple[np.ndarray, np.ndarray]:
        """(electrical angle, e_abc [V]) over a full period at ``speed_rpm``."""
        from .analysis import back_emf

        ang, psi = self.flux_linkage_full_period()
        return ang, back_emf(psi, self.model.pole_pairs, self.speed_rpm)

    def line_emf(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(electrical angle, line-to-line voltages (N, 3) AB/BC/CA, zero-sequence voltage e_0 (N,)) at no load.

        Star: u_AB = e_A − e_B. Delta: winding A lies between terminals A and B; the zero-sequence part
        e_0 = (e_A + e_B + e_C)/3 (triplen harmonics) drives a current around the closed delta and drops
        across the winding impedances, so u_AB = e_A − e_0 (same as star up to the factor √3 and 30°)."""
        ang, e = self.back_emf()
        e0 = e.mean(axis=1)
        line = e - e0[:, None] if self.connection == "delta" else e - np.roll(e, -1, axis=1)
        return ang, line, e0

    def virtual_work_torque(self) -> float | None:
        """Mean torque from the energy balance (virtual work) [Nm]: the electrical energy converted per electrical
        period, Σ_k ∮ i_k dψ_k (the field energy returns to its start value), over the mechanical angle 2π/p of the
        period. Independent of the Maxwell stress in the air gap that gives :attr:`torque`; a 1/6 period is
        completed by the three-phase symmetry. None for a current-density excitation (ψ per turn)."""
        from .analysis import reconstruct_full_period

        if self.current_unit != "A" or len(self.torque) < 3:
            return None
        psi, cur = self.flux_linkage, self.currents
        if self.span_el < 359:
            psi, cur = reconstruct_full_period(psi), reconstruct_full_period(cur)
        i_mid = (cur + np.roll(cur, -1, axis=0)) / 2  # trapezoidal rule over the closed loop
        work = float(np.sum(i_mid * (np.roll(psi, -1, axis=0) - psi)))
        return work * self.model.pole_pairs / (2 * math.pi)

    def dq(self) -> dict:
        """ψ_d, ψ_q, i_d, i_q per position (d-axis = centre of the first rotor pole)."""
        from .analysis import park

        theta = dq_angle(self.model, self.rotor_angle_mech)
        psi_d, psi_q = park(self.flux_linkage, theta)
        i_d, i_q = park(self.currents, theta)
        return {"psi_d": psi_d, "psi_q": psi_q, "i_d": i_d, "i_q": i_q}


def sweep(model: FemmModel, *, span_el: float = 60.0, steps_per_60: int = 16, speed_rpm: float = 3000.0,
          headless: bool = True, workdir: str | None = None, progress: Callable[[str], None] | None = None,
          should_stop: Callable[[], bool] | None = None, instances: int = 1) -> tuple[SweepResult, object]:
    """Rotate the rotor over ``span_el`` electrical degrees (60 or 360) with the stator currents
    advancing synchronously. Each position is a magnetostatic solution in the same FEMM session:
    only the air-gap element angle and the coil current densities change (no remeshing)."""
    study = FemmStudy(model, headless=headless, workdir=workdir, progress=progress, should_stop=should_stop,
                      instances=instances)
    try:
        return study.rotation(span_el, steps_per_60, speed_rpm), study.f
    finally:
        study.close_helpers()


def _gap_torques(f, model: FemmModel) -> list[float]:
    """Rotor torque transmitted through every air gap (``model.ages`` order: the inner gap first) [Nm]."""
    # The AGE integral already refers to the full machine (checked against a 360° model). It is the torque
    # on the part inside the AGE: for a rotor outside the stator the rotor torque is its reaction.
    return [(1.0 if age["rotor_inside"] else -1.0) * float(np.real(f.mo_gapintegral(age["name"], 0)))
            for age in model.ages]


def _torque_psi(f, model: FemmModel) -> tuple[float, list[float]]:
    sym = model.symmetry
    torque = sum(_gap_torques(f, model))

    # Flux linkage per phase from the mean vector potential of its coil sides (each group: one phase, one
    # sign, one stator surface – the coil sides of a group have the same area)
    areas = {cs.group: cs.area_mm2 * 1e-6 for cs in model.coil_sides}
    psi = []
    for ph in range(3):
        total = 0.0
        for group, area_m2 in areas.items():
            if (group % 10) // 2 != ph:
                continue
            sign = 1 if group % 2 == 0 else -1
            f.mo_groupselectblock(group)
            # mo_blockintegral(1) is the volume integral of A (already includes the stack length)
            total += sign * float(np.real(f.mo_blockintegral(1))) / area_m2
            f.mo_clearblock()
        psi.append(sym.repeats * model.turns_per_side * total / model.parallel_paths)
    return torque, psi


def _field_psi(f, model: FemmModel) -> float | None:
    """Flux linkage of the whole field winding (EESM, all poles in series) [Wb]: N_f · (mean A of the + sides
    − mean A of the − sides) over every pole of the full machine; a double rotor adds its outer winding."""
    from .model import FIELD_GROUPS

    fe = model.field_excitation
    if not fe:
        return None
    turns = float(fe.get("turns_per_pole", 1) or 1)
    total = 0.0
    for suffix, (g_pos, g_neg) in FIELD_GROUPS.items():
        if f"Field {suffix}+" not in model.materials:
            continue
        area = fe.get("side_area_outer_mm2" if suffix else "side_area_mm2", 0.0) * 1e-6
        if area <= 0:
            continue
        drawn = {lb.group for lb in model.sketch.labels}
        for group, sign in ((g_pos, 1.0), (g_neg, -1.0)):
            if group not in drawn:  # the sector may hold coil sides of one direction only (turned outer rotor)
                continue
            f.mo_groupselectblock(group)
            total += sign * float(np.real(f.mo_blockintegral(1))) / area
            f.mo_clearblock()
    return model.symmetry.repeats * turns * total


def fast_table(f, command: str, columns: int) -> np.ndarray | None:
    """Large numeric FEMM responses (all elements / nodes / B values) parsed with numpy.

    pyfemm-qt ``eval``s every number in Python and grows its receive buffer quadratically – slow,
    and it holds the GIL, so parallel FEMM instances would wait for each other. Reads the reply
    line from the session socket directly; returns None (caller falls back to the pyfemm call) if
    the session has no socket or the reply is not purely real numbers.
    """
    if hasattr(f, "table"):  # TorqueForge's own solver
        return f.table(command, columns)
    sock = getattr(f, "_sock", None)
    if sock is None:
        return None
    sock.sendall((command + "\n").encode("utf-8"))
    chunks = []
    while True:
        chunk = sock.recv(1 << 16)
        if not chunk:
            raise RuntimeError("Connection to FEMM lost")
        chunks.append(chunk)
        if b"\n" in chunk:
            break
    reply = b"".join(chunks)
    reply = reply[:reply.index(b"\n")].decode("utf-8")
    if reply.startswith("error:"):
        raise RuntimeError("FEMM returns:\n" + reply[6:])
    try:
        values = np.array(reply.split(), dtype=float)
    except ValueError:  # complex values or text – not expected for magnetostatics
        return None
    return values.reshape(-1, columns)


def read_b_vectors(f) -> np.ndarray:
    """(B_x, B_y) per element [T] (magnetostatic: real)."""
    fast = fast_table(f, "mo_getallb()", 2)
    if fast is not None:
        return fast.astype(np.float32)
    return np.real(np.array(f.mo_getallb())).astype(np.float32)


def read_a_elements(f) -> np.ndarray | None:
    """Vector potential A_z per mesh element [Wb/m] (flux lines); None if FEMM cannot deliver it."""
    try:
        fast = fast_table(f, "mo_getalla()", 1)
        a = fast.ravel() if fast is not None else np.real(np.array(f.mo_getalla(), dtype=complex)).ravel()
    except Exception:  # noqa: BLE001 – flux lines are optional
        return None
    return a.astype(np.float32)


def _hj_elements(f, centroids, chunk: int = 2000) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """(H_x, H_y) [A/m], the current density J_z = J_source + J_eddy [A/mm²] and the relative permeability μ_r
    at every element centroid.

    FEMM has no bulk command for H and J: the point queries are sent in blocks over the session socket and
    their replies read in one go (≈ 0.3 s for 20 000 elements). ``(None, None, None)`` without a socket."""
    if hasattr(f, "element_hj"):  # TorqueForge's own solver
        return f.element_hj()
    sock = getattr(f, "_sock", None)
    if sock is None or centroids is None:
        return None, None, None
    rows = []
    for k0 in range(0, len(centroids), chunk):
        block = centroids[k0:k0 + chunk]
        sock.sendall(b"".join(f"mo_getpointvalues({float(x)!r},{float(y)!r})\n".encode() for x, y in block))
        buf = b""
        while buf.count(b"\n") < len(block):
            part = sock.recv(1 << 20)
            if not part:
                raise RuntimeError("Connection to FEMM lost")
            buf += part
        for line in buf.split(b"\n")[:len(block)]:
            v = line.decode().translate(_BRACKETS).split()
            rows.append(v[5:10] if len(v) >= 10 else ("nan",) * 5)  # H1, H2, Je, Js, μ1
    vals = np.array(rows, dtype=float)
    return vals[:, :2].astype(np.float32), (vals[:, 2] + vals[:, 3]).astype(np.float32), vals[:, 4]


_BRACKETS = str.maketrans({"[": " ", "]": " ", ",": " "})


class _HFromB:
    """H per element from B for further rotor positions on the mesh of ``base`` (saves FEMM's point queries).

    Steel with a B–H curve (stator and rotor iron, the shaft): the stack-averaged curve FEMM uses for a
    lamination with stacking factor k, B = k·B_steel(H) + (1 − k)·μ0·H. Everything else is linear: μ_r and the
    coercive field (magnets) per element from the FEMM solution of ``base``. None without base data."""

    def __init__(self, model: FemmModel, base: FemmResult):
        from .materials import MU0, spec_curve
        from .model import ROTOR_GROUP, ROTOR_IRON_GROUP, STATOR_IRON_GROUP

        self.ok = base.h_vectors is not None and base.mu_elements is not None and base.b_vectors is not None
        if not self.ok:
            return
        groups, mu = base.element_groups, np.asarray(base.mu_elements, dtype=float)
        self.curves = []  # (element mask, B grid, H grid) of the steels with a B–H curve
        nonlinear = np.zeros(len(groups), bool)
        for name, mask in (("Stator iron", groups == STATOR_IRON_GROUP), ("Rotor iron", groups == ROTOR_IRON_GROUP),
                           ("Shaft", (groups == ROTOR_GROUP) & (mu > 1.5))):
            spec = model.materials.get(name, {})
            curve = spec_curve(spec)
            if curve is None or not mask.any():
                continue
            k = float(spec.get("lam_fill", 1.0))
            h, b = curve
            self.curves.append((mask, k * b + (1 - k) * MU0 * h, h))
            nonlinear |= mask
        self.linear = ~nonlinear
        b0 = np.asarray(base.b_vectors, dtype=float)[self.linear]
        self.nu = 1.0 / (MU0 * np.where(mu[self.linear] > 0, mu[self.linear], 1.0))
        self.hc = b0 * self.nu[:, None] - np.asarray(base.h_vectors, dtype=float)[self.linear]  # magnets: H_c
        self.mu0 = MU0

    def __call__(self, b_vec: np.ndarray) -> np.ndarray | None:
        if not self.ok:
            return None
        b = np.asarray(b_vec, dtype=float)
        h = np.empty_like(b)
        h[self.linear] = b[self.linear] * self.nu[:, None] - self.hc
        for mask, b_grid, h_grid in self.curves:
            bm = np.hypot(b[mask, 0], b[mask, 1])
            # beyond the last point the curve continues with the slope μ0 (saturated steel)
            hm = np.where(bm <= b_grid[-1], np.interp(bm, b_grid, h_grid), h_grid[-1] + (bm - b_grid[-1]) / self.mu0)
            h[mask] = b[mask] * np.divide(hm, bm, out=np.zeros_like(bm), where=bm > 0)[:, None]
        return h.astype(np.float32)


def _b_elements(f) -> np.ndarray:
    b = read_b_vectors(f)
    return np.hypot(b[:, 0], b[:, 1])


def _extract(f, model: FemmModel, fem: str, solve_s: float) -> FemmResult:
    sym = model.symmetry
    torque, psi = _torque_psi(f, model)

    angles = np.linspace(0.0, sym.angle_deg, max(91, int(sym.angle_deg * 4) + 1))
    br, bt = [], []
    for a in angles:
        b = f.mo_getgapb(model.ages[0]["name"], float(a))
        br.append(float(np.real(b[0])))
        bt.append(float(np.real(b[1])))

    nodes = fast_table(f, "mo_getallnodes()", 2)
    if nodes is None:
        nodes = np.array(f.mo_getallnodes(), dtype=float)
    elems = fast_table(f, "mo_getallelements()", 7)
    if elems is None:
        elems = np.array(f.mo_getallelements(), dtype=float)
    tri = elems[:, :3].astype(int) - 1
    groups = elems[:, 6].astype(int)
    b_vec = read_b_vectors(f)
    bmag = np.hypot(b_vec[:, 0], b_vec[:, 1])
    a_elements = read_a_elements(f)
    if a_elements is not None and len(a_elements) != len(tri):
        a_elements = None
    psi_f = _field_psi(f, model)
    # element values like B (mo_getallb), not the smoothed nodal field: further rotor positions derive H from B
    f.mo_smooth("off")
    try:
        h_vec, j_el, mu = _hj_elements(f, elems[:, 3:5])
    finally:
        f.mo_smooth("on")
    nodes_unrotated = nodes
    nodes = rotate_rotor_nodes(nodes, tri, groups, model.rotor_angle_deg)

    return FemmResult(
        torque_nm=torque,
        flux_linkage=psi,
        flux_linkage_per_turn=model.excitation.get("mode", "turns_current") == "current_density",
        gap_angle_deg=angles,
        gap_br=np.array(br),
        gap_bt=np.array(bt),
        nodes=nodes,
        elements=tri,
        element_groups=groups,
        b_elements=bmag,
        n_elements=len(tri),
        solve_seconds=solve_s,
        fem_file=fem,
        model=model,
        info={"symmetry": sym.description, "phases": PHASE_NAMES}
        | ({"gap_torques": _gap_torques(f, model)} if len(model.ages) > 1 else {}),  # (double rotor: per gap)
        nodes_unrotated=nodes_unrotated,
        element_areas=elems[:, 5].copy(),
        element_centroids=elems[:, 3:5].copy(),
        b_vectors=b_vec,
        a_elements=a_elements,
        h_vectors=h_vec,
        mu_elements=mu,
        j_elements=j_el,
        field_flux_linkage=psi_f,
    )
