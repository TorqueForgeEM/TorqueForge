"""AC losses of the stator winding next to the multistatic (FEMM) analyses.

The machine is analysed multistatically as before (FEMM, one magnetostatic field per rotor position); only the
winding gets a resolved treatment: the slots are split into their conductors (:mod:`.ac_winding`) and the skin,
proximity and circulating-current losses of the active part follow from one of the four methods of
:mod:`.ac_losses`:

* **A** (``"hybrid"``) and **B** (``"submodel"``) need the field of the machine without eddy currents in the
  conductors over one electrical period. With the currents given in the rotor frame that field is a sequence of
  magnetostatic solutions – it does not depend on the speed. :func:`field_run` solves it once (own 2D FE on the
  mesh with the conductors drawn; the same rotor positions as a multistatic rotation, a half-wave symmetric
  machine over half the period) and :class:`WindingField` keeps A(θ) at the slot nodes. The speed enters only the
  evaluation: A scales exactly with n² (the resistance-limited eddy currents of a field that does not depend on
  n), B solves every slot again at the frequencies k·ω (milliseconds per slot and harmonic).
* **B+** (``"iterated"``) and **C** (``"transient"``) couple the conductor eddy currents to the field: the speed
  enters the solution. They run at one speed (:func:`operating_point`), C by time stepping
  (:func:`torqueforge_transient.study.run_rotation`).

Efficiency maps (:func:`map_table`): for every loss-map point (Î, γ[, i_f]) one field run; A gives one number per
point (P_AC/f₁², exact at every speed), B the loss on a frequency grid up to the highest speed of the map (all
points of a batch share the sparse LU of every slot and harmonic). :func:`calibrate` optionally scales A or B with
B+ or C at a few speeds (no load and the current of the Operating Point): a labelled correction, not part of A or B.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np

from torqueforge.waveform import model_half_wave

from . import ac_losses as acl
from .ac_losses import METHOD_NAMES, AcResult, GlobalRun, SlotSolver

SPEED_METHODS = ("hybrid", "submodel")  # evaluated from one field run at any speed
COUPLED_METHODS = ("iterated", "transient")  # the speed enters the solution
METHODS = (*SPEED_METHODS, *COUPLED_METHODS)
SHORT = {"hybrid": "A", "submodel": "B", "iterated": "B+", "transient": "C"}
SAMPLES_PER_PERIOD = 96  # rotor positions per electrical period of the field run (harmonics up to the 47th; the
# 48 are usually enough)
MAP_FREQUENCIES = 16  # frequency grid of B in the efficiency maps (f_max/16 … f_max, equally spaced)
SPECTRA_BYTES = 2.5e9  # memory for the field spectra of one evaluation block of the maps (B: one factorisation of
# every slot matrix per block)
HYBRID_BLOCK_BYTES = 2e8  # memory of one block of conductor elements in A


# ---------------------------------------------------------------------------------------------- field run
@dataclass
class WindingField:
    """The field of the machine without conductor eddy currents over one electrical period (speed-independent):
    A at the slot nodes per rotor position and the phase currents."""

    theta_el: np.ndarray  # (N,) electrical angle travelled [rad], equally spaced over 2π
    a_nodes: np.ndarray  # (N, n_probe) [Wb/m]
    currents: np.ndarray  # (N, 3) [A]
    probe: np.ndarray  # global node indices of the slot submodels
    torque: np.ndarray  # (N,) [Nm] (a check against FEMM)
    psi: np.ndarray  # (N, 3) [Wb]
    seconds: float = 0.0

    def at(self, f1_hz: float) -> GlobalRun:
        """The run at the electrical frequency ``f1_hz`` (> 0) as the methods A, B, B+ take it."""
        omega = 2 * math.pi * float(f1_hz)
        return GlobalRun(self.theta_el / omega, self.a_nodes, self.probe, self.currents, omega)


def _unit_field_j(mach, model) -> np.ndarray | None:
    """Source current density of the field coils per element and unit field current [A/m² per A] (None without
    a field winding)."""
    from torqueforge.femm.runner import field_units

    units = field_units(model)
    if not units:
        return None
    out = np.zeros(mach.n_elements)
    for name, j in units.items():
        out[mach.material == name] = float(j) * 1e6
    return out


def point_machine(mach, *, current_peak: float | None = None, phase_angle: float | None = None,
                  field_current: float | None = None):
    """The machine ``mach`` with other currents (same mesh): the stator current amplitude and phase angle of the
    current reference [° el.] at the start position, the field current [A]. None keeps the model's value."""
    model = mach.model
    exc = dict(model.excitation)
    exc.pop("waveform", None)  # a map point: sinusoidal currents (the waveform belongs to the single operating point)
    if current_peak is not None:
        exc["current_peak"] = float(current_peak)
    if phase_angle is not None:
        exc["phase_angle"] = float(phase_angle)
    new_model = replace(model, excitation=exc)
    coils = mach.coils
    if field_current is not None and model.field_excitation:
        unit = _unit_field_j(mach, model)
        if unit is not None:
            coils = replace(coils, field_j=unit * float(field_current))
        new_model = replace(new_model, field_excitation=dict(model.field_excitation) | {"value": float(field_current)})
    return replace(mach, model=new_model, coils=coils)


def build_winding_machine(model, wd, *, samples: int = SAMPLES_PER_PERIOD, f1_mesh_hz: float = 0.0,
                          mesh_scale: float = 1.0):
    """The mesh with the conductors drawn for a field run of ``samples`` positions per electrical period
    (``f1_mesh_hz``: the highest electrical frequency the conductor mesh has to resolve, see
    :func:`~.ac_winding.resolve_slots`)."""
    from .machine import build_machine

    step_deg = 360.0 / (int(samples) * model.pole_pairs)
    return build_machine(model, step_deg, mesh_scale=mesh_scale, winding=wd, f1_hz=float(f1_mesh_hz))


def field_run(mach, *, samples: int = SAMPLES_PER_PERIOD, scale: float = 1.0, half_wave: bool | None = None,
              progress: Callable[[str], None] | None = None, should_stop: Callable[[], bool] | None = None,
              label: str = "AC losses: field") -> WindingField:
    """The magnetostatic sequence of the machine ``mach`` (conductors drawn, no eddy currents anywhere) over one
    electrical period at ``samples`` equally spaced positions, the currents of its model (× ``scale``) advancing
    with the rotor as in a multistatic rotation. ``half_wave`` (default: the model's): the second half follows by
    symmetry – the stator field and the currents change sign (``samples`` even)."""
    from .machine import ConductorData, build_conductors
    from .solver import Feed, Simulator

    say = progress or (lambda _m: None)
    stop = should_stop or (lambda: False)
    t0 = time.perf_counter()
    model = mach.model
    p = model.pole_pairs
    n = int(samples)
    step_deg = 360.0 / (n * p)
    half = (model_half_wave(model, scale) if half_wave is None else bool(half_wave)) and n % 2 == 0
    solved = n // 2 if half else n
    cond, _ = build_conductors(mach, ConductorData(solid_iron=False))
    probe = acl.probe_nodes(mach)
    f1 = 1.0  # [Hz] – magnetostatic: the speed only sets the time scale
    sim = Simulator(mach, cond, speed_rpm=f1 * 60.0 / p, step_deg=step_deg, feed=Feed("current", scale=scale),
                    probe=probe)
    a = np.zeros((n, len(probe)))
    cur = np.zeros((n, 3))
    tq = np.zeros(n)
    psi = np.zeros((n, 3))
    for k in range(solved):
        if stop():
            raise InterruptedError("Stopped.")
        rec = sim.start() if k == 0 else sim.step()
        a[k] = sim.last["probe"]
        cur[k] = rec.currents
        tq[k] = rec.torque
        psi[k] = rec.psi
        if k % max(1, solved // 6) == 0:
            say(f"{label}: position {k + 1}/{solved}")
    if half:  # A at the slot nodes (stator) and the currents: opposite in the second half; the torque repeats
        a[solved:] = -a[:solved]
        cur[solved:] = -cur[:solved]
        psi[solved:] = -psi[:solved]
        tq[solved:] = tq[:solved]
    theta = np.arange(n) * 2 * math.pi / n
    return WindingField(theta, a, cur, probe, tq, psi, time.perf_counter() - t0)


# ---------------------------------------------------------------------------------------------- A, B at any speed
def excess_curve(mach, wf: WindingField, method: str, freqs) -> tuple[np.ndarray, float]:
    """AC excess P_active − P_DC,active [W] of A or B at the electrical frequencies ``freqs`` [Hz] from one field
    run, and the DC loss of the active part [W]."""
    tab = _batch(mach, [wf], method, np.asarray(freqs, float))
    return tab["excess"][0], float(tab["p_dc"][0])


def excess_curves(mach, wf: WindingField, method: str, freqs) -> dict:
    """:func:`excess_curve` with its circulating part: ``excess`` (F,), ``circulating`` (F,) [W], ``p_dc``."""
    tab = _batch(mach, [wf], method, np.asarray(freqs, float))
    return {"excess": tab["excess"][0], "circulating": tab["circulating"][0], "p_dc": float(tab["p_dc"][0])}


def evaluate(mach, wf: WindingField, method: str, f1_hz: float) -> AcResult:
    """A or B of the field run ``wf`` at the electrical frequency ``f1_hz`` (the full result: per conductor, per
    harmonic, path currents) – :func:`~.ac_losses.hybrid` / :func:`~.ac_losses.submodel` on it."""
    if method not in SPEED_METHODS:
        raise ValueError(f"{method!r} is not evaluated from a field run (one of {SPEED_METHODS}).")
    run = wf.at(f1_hz)
    return acl.hybrid(mach, run) if method == "hybrid" else acl.submodel(mach, run)


def _phase_loads(mach, probe: np.ndarray) -> np.ndarray:
    """(3, n_probe) nodal load at the probe nodes of 1 A phase current spread uniformly over the conductors of the
    phase (the source of the field run, :func:`~.ac_losses.uniform_load`)."""
    w = mach.winding
    share = w.frac if w.lumped else w.frac / w.parallel_paths
    out = np.zeros((3, mach.n_nodes))
    for j, el in enumerate(w.elements):
        wgt = np.repeat(mach.geo.area[el] / 3.0 / w.area[j], 3)
        np.add.at(out[w.phase[j]], mach.tri[el].ravel(), share[j] * wgt)
    return out[:, probe]


def _batch(mach, fields: list[WindingField], method: str, freqs: np.ndarray, systems=None,
           say: Callable[[str], None] | None = None, should_stop: Callable[[], bool] | None = None) -> dict:
    """A or B of several field runs (same mesh and positions) at the frequencies ``freqs``: ``excess`` (P, F) the
    AC excess [W], ``circulating`` (P, F) its part from unequal net conductor currents and ``p_dc`` (P,) the DC loss
    of the active part [W]. B: one sparse LU per slot, harmonic and
    frequency, shared by all runs (the same operations as :func:`~.ac_losses.submodel`, with several right-hand
    sides)."""
    return _evaluate(mach, fields[0].probe, *_spectra(mach, fields), method, freqs, systems, say=say,
                     should_stop=should_stop)


def _spectra(mach, fields: list[WindingField]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harmonics over the electrical angle (speed-independent) of several field runs: (P, K+1, n_probe) of A, (P, K+1,
    3) of the phase currents (X_k with x(θ) = X_0 + Re Σ X_k e^{jkθ}) and (P,) the DC loss of the active part [W]."""
    kmax = (len(fields[0].theta_el) - 1) // 2
    spec = np.stack([acl._harmonics(f.a_nodes, f.theta_el, 1.0, kmax) for f in fields])
    cur = np.stack([acl._harmonics(f.currents, f.theta_el, 1.0, kmax) for f in fields])
    p_dc = np.array([acl.dc_reference(mach, f.currents)[0] for f in fields])
    return spec, cur, p_dc


def _block_points(mach, n_positions: int) -> int:
    """Points of one evaluation block: their spectra (:func:`_spectra`) within ``SPECTRA_BYTES`` – B factorises its
    slot matrices once per block, so the larger the block the fewer factorisations."""
    per_point = ((int(n_positions) - 1) // 2 + 1) * len(acl.probe_nodes(mach)) * 16
    return max(16, int(SPECTRA_BYTES // max(per_point, 1)))


def _evaluate(mach, probe: np.ndarray, spec: np.ndarray, cur: np.ndarray, p_dc: np.ndarray, method: str,
              freqs: np.ndarray, systems=None, say: Callable[[str], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> dict:
    """:func:`_batch` on the spectra of the runs (:func:`_spectra`)."""
    say = say or (lambda _m: None)
    stop = should_stop or (lambda: False)
    w = mach.winding
    sig = w.detail.sigma
    rd = acl._rd(mach)
    n_pts, freqs = len(spec), np.asarray(freqs, float)
    kmax = spec.shape[1] - 1
    pos = np.full(mach.n_nodes, -1)
    pos[probe] = np.arange(len(probe))
    if method == "hybrid":
        mass_ref = acl.MASS_REF
        q = np.zeros((n_pts, kmax))
        means = acl.conductor_means(mach, spec[:, 1:], pos)  # (P, K, n) over the conductor (its bundle)
        el_all = np.concatenate(w.elements)
        cond = np.repeat(np.arange(len(w.elements)), [len(e) for e in w.elements])
        step = max(256, int(HYBRID_BLOCK_BYTES // max(n_pts * kmax * 3 * 16, 1)))
        for c0 in range(0, len(el_all), step):  # ∫|A − Ā|² over every conductor element, all at once
            el = el_all[c0:c0 + step]
            u = spec[:, 1:, pos[mach.tri[el]]] - means[:, :, cond[c0:c0 + step], None]  # (P, K, e, 3)
            mu = np.einsum("ij,pkej->pkei", mass_ref, u) * mach.geo.area[el][None, None, :, None]
            q += np.real(np.einsum("pkei,pkei->pk", np.conj(u), mu))
        orders = np.arange(1, kmax + 1)
        s = rd * 0.5 * sig * (2 * math.pi * orders) ** 2 @ q.T  # (P,) at f₁ = 1 Hz
        circ = np.zeros(n_pts)
        if getattr(w, "bundle", None) is not None:  # the net strand currents of the bundles
            own = acl.conductor_means(mach, spec[:, 1:], pos, bundles=False)
            qc = np.sum(np.asarray(w.area, float) * np.abs(own - means) ** 2, axis=2)  # (P, K)
            circ = rd * 0.5 * sig * (2 * math.pi * orders) ** 2 @ qc.T
        return {"excess": s[:, None] * freqs[None, :] ** 2, "circulating": circ[:, None] * freqs[None, :] ** 2,
                "p_dc": p_dc}
    if method != "submodel":
        raise ValueError(f"{method!r}: only A (hybrid) and B (submodel) are evaluated from field runs.")
    systems = systems or acl.slot_systems(mach)
    units = _phase_loads(mach, probe)  # (3, n_probe)
    scale_a = max(float(np.max(np.abs(spec[:, 1:]))), 1e-300)
    scale_i = max(float(np.max(np.abs(cur))), 1e-300)
    active = [k for k in range(1, kmax + 1)
              if np.max(np.abs(spec[:, k])) >= 1e-9 * scale_a or np.max(np.abs(cur[:, k])) >= 1e-9 * scale_i]
    e_phase = w.path_incidence()
    r_end, l_end = w.end_impedance()
    loc_nodes = [pos[s.nodes] for s in systems]
    # the slot matrices depend on k·ω only: harmonic k at f₁ and harmonic k' at f₁' with k·f₁ = k'·f₁' share their LU
    # (the curve's speeds are multiples of its lowest one, so many do) – solved in the order of k·f₁, one factorisation
    # per distinct value
    jobs = sorted(((k * float(f1), fi, k) for fi, f1 in enumerate(freqs) if f1 > 0 for k in active))
    total = len(jobs)
    # the slots in threads (SuperLU's factorisation and solves leave the interpreter free); their losses added in
    # the order of the slots as before
    pool = ThreadPoolExecutor(max_workers=max(1, min(len(systems), os.cpu_count() or 1)))
    try:
        return _evaluate_b(pool, mach, w, systems, spec, cur, p_dc, freqs, active, jobs, total, units, loc_nodes,
                           e_phase, r_end, l_end, rd, sig, say, stop)
    finally:
        pool.shutdown()


def _evaluate_b(pool, mach, w, systems, spec, cur, p_dc, freqs, active, jobs, total, units, loc_nodes, e_phase, r_end,
                l_end, rd, sig, say, stop) -> dict:
    """The frequency loop of B in :func:`_evaluate`."""
    n_pts = len(spec)
    excess = np.zeros((n_pts, len(freqs)))
    p_ac = np.zeros((n_pts, len(freqs)))
    p_net = np.zeros((n_pts, len(freqs)))  # loss of the net conductor currents
    key, solvers = None, None
    for done, (kf, fi, k) in enumerate(jobs, 1):
        if stop():
            raise InterruptedError("Stopped.")
        om = 2 * math.pi * kf
        a_bk = spec[:, k]  # (P, n_probe)
        i_ph = cur[:, k]  # (P, 3)
        src = i_ph @ units  # (P, n_probe) nodal load of the uniform conductor currents
        if key is None or not math.isclose(kf, key, rel_tol=1e-13, abs_tol=0.0):
            key = kf
            solvers = list(pool.map(lambda sy, om=om: SlotSolver(sy, om), systems))
        f1 = freqs[fi]
        if w.lumped:
            i_path = i_ph[:, w.path_phase]  # (P, n_paths)
        else:
            i_path = _path_currents_batch(w, systems, solvers, a_bk, src, loc_nodes, om, rd, i_ph, e_phase,
                                          r_end, l_end)
        i_bar = w.frac[None, :] * i_path[:, w.path]  # (P, n)

        def slot_losses(args, om=om, a_bk=a_bk, src=src, i_bar=i_bar):
            s, sol, loc = args
            a_l, wv = _solve_many(sol, a_bk[:, loc], src[:, loc], i_bar[:, s.bars])
            u = a_l[:, s.cu_tri] - wv[:, s.cu_bar][:, :, None]  # (P, k, 3)
            pe = 0.5 * sig * om**2 * np.real(np.einsum("pki,kij,pkj->pk", np.conj(u), s.cu_mass, u))
            return pe.sum(axis=1), acl.bar_net_losses(s, a_l, wv, om).sum(axis=1)

        for pe_sum, net_sum in pool.map(slot_losses, zip(systems, solvers, loc_nodes, strict=True)):
            p_ac[:, fi] += rd * pe_sum
            p_net[:, fi] += rd * net_sum
        if done % max(1, total // 10) == 0:
            say(f"AC losses B: {done}/{total} slot solves (harmonic {k}, f₁ = {f1:.4g} Hz)")
    excess[:] = p_ac - p_dc[:, None]
    circ = np.where(freqs[None, :] > 0, np.maximum(p_net - p_dc[:, None], 0.0), 0.0)
    return {"excess": excess, "circulating": circ, "p_dc": p_dc}


def _solve_many(sol: SlotSolver, a_g: np.ndarray, f_g: np.ndarray, currents: np.ndarray):
    """:meth:`SlotSolver.solve` for several right-hand sides: rows of ``a_g`` (P, n_local), ``f_g`` (P, n_local),
    ``currents`` (P, nb). Returns A = A_g + δA (P, n_local) and w (P, nb)."""
    return sol.solve_many(a_g, f_g, currents)


def _path_currents_batch(w, systems, solvers, a_bk, src, loc_nodes, om, rd, i_ph, e_phase, r_end, l_end):
    """:func:`~.ac_losses._path_currents` for several runs: (P, n_paths) path currents of one harmonic."""
    n_p = w.n_paths
    n_pts = a_bk.shape[0]
    u0 = np.zeros((n_pts, n_p), complex)
    zp = np.zeros((n_p, n_p), complex)
    for s, sol, loc in zip(systems, solvers, loc_nodes, strict=True):
        _, w0 = _solve_many(sol, a_bk[:, loc], src[:, loc], np.zeros((n_pts, len(s.bars))))
        zb = sol.unit_responses()
        f = np.zeros((len(s.bars), n_p))
        f[np.arange(len(s.bars)), w.path[s.bars]] = w.frac[s.bars]
        u0 += rd * 1j * om * (w0 @ f)
        zp += rd * 1j * om * (f.T @ zb @ f)
    zp += np.diag(r_end + 1j * om * l_end)
    m = np.zeros((n_p + 3, n_p + 3), complex)
    m[:n_p, :n_p] = zp
    m[:n_p, n_p:] = -e_phase.T
    m[n_p:, :n_p] = e_phase
    rhs = np.concatenate([-u0, i_ph], axis=1).T  # (n_p + 3, P)
    return np.linalg.solve(m, rhs)[:n_p].T


# ---------------------------------------------------------------------------------------------- operating point
@dataclass
class AcOperatingPoint:
    """AC losses of the stator winding at the Operating Point (rotation) or at no load (open circuit)."""

    method: str
    speed_rpm: float  # of ``result``
    result: AcResult  # at ``speed_rpm`` (per conductor, harmonics, path currents)
    open_circuit: bool = False
    # P_AC excess over the speed (A, B: from the same field run; B+, C: the run speed only)
    curve_speed_rpm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    curve_excess: np.ndarray = field(default_factory=lambda: np.zeros(0))  # [W]
    curve_circulating: np.ndarray | None = None  # [W] its circulating part (None: not split)
    p_dc_active: float = 0.0  # [W] DC loss of the active part (same currents, uniform)
    torque_mean: float = math.nan  # of the field run [Nm] (a check against FEMM)
    winding: object = None  # WindingDetail
    mesh: dict = field(default_factory=dict)
    samples: int = SAMPLES_PER_PERIOD
    seconds: float = 0.0
    notes: list = field(default_factory=list)
    source: str = "own"  # field of A/B: "femm" (the FEMM rotation's solutions) or "own" (own field run)

    @property
    def speed_dependent(self) -> bool:
        """The losses follow the speed without a new run (A, B)."""
        return self.method in SPEED_METHODS and len(self.curve_speed_rpm) > 1

    def excess_at(self, speed_rpm: float) -> float:
        """AC excess P_active − P_DC,active [W] at ``speed_rpm``: A exactly ∝ n²; B interpolated in P/n² between the
        speeds of its curve (linear in n; below the lowest one P/n² of the lowest); B+, C the run speed only (else
        NaN)."""
        n = float(speed_rpm)
        if abs(n - self.speed_rpm) <= 1e-9 * max(1.0, abs(self.speed_rpm)):
            return float(self.result.p_active - self.result.p_dc_active)
        if not self.speed_dependent:
            return math.nan
        sp, ex = np.asarray(self.curve_speed_rpm, float), np.asarray(self.curve_excess, float)
        if self.method == "hybrid":
            i = int(np.argmax(sp))
            return float(ex[i] * (n / sp[i]) ** 2)
        s = ex / sp**2
        if n > sp.max() * (1 + 1e-9):
            return math.nan
        return float(np.interp(n, sp, s) * n**2)

    def circulating_at(self, speed_rpm: float) -> float:
        """The part of :meth:`excess_at` from circulating currents (unequal net currents of the strands of a bundle
        or of parallel paths) [W]; the rest is the eddy current inside the conductors. NaN: not split."""
        n = float(speed_rpm)
        if abs(n - self.speed_rpm) <= 1e-9 * max(1.0, abs(self.speed_rpm)):
            return float(getattr(self.result, "p_circulating", math.nan))
        if not self.speed_dependent or self.curve_circulating is None:
            return math.nan
        sp, cc = np.asarray(self.curve_speed_rpm, float), np.asarray(self.curve_circulating, float)
        if self.method == "hybrid":
            i = int(np.argmax(sp))
            return float(cc[i] * (n / sp[i]) ** 2)
        if n > sp.max() * (1 + 1e-9):
            return math.nan
        return float(np.interp(n, sp, cc / sp**2) * n**2)

    def summary(self) -> str:
        r = self.result
        k = f", k_AC {r.k_ac:.3f}" if r.p_dc_active > 0 else ""
        return (f"{METHOD_NAMES.get(self.method, self.method)} at {self.speed_rpm:.0f} rpm: active part "
                f"{r.p_active:.4g} W (AC excess {r.p_active - r.p_dc_active:.4g} W){k}")


def winding_detail(inp: dict, settings: dict):
    """The resolved winding of the AC losses from the inputs (``core`` form; the conductors: the winding's
    ``conductor_shape``) and the AC settings (``ac_paths``, ``ac_strands``, ``ac_per_delta``, ``ac_mesh_order``)."""
    from .ac_winding import detail_from_inputs

    shape = default_shape(inp)
    strands = None if shape == "round" else 1  # round wire: the strands in hand of the Windings tab
    return detail_from_inputs(inp, shape=shape, strands=strands, paths=settings.get("ac_paths", "equivalent"),
                              bundles=settings.get("ac_strands", "transposed") if shape == "round" else "transposed",
                              per_delta=float(settings.get("ac_per_delta", 2.0)),
                              mesh_order=float(settings.get("ac_mesh_order", 13.0)))


def default_shape(inp: dict) -> str:
    """The conductor shape: as drawn (``conductor_shape`` at the top of the inputs: the GUI's Slot Fill, which draws
    round wire while the slot allows no hairpins), else the winding's input; hairpins or round wire (the
    default)."""
    from .ac_winding import HAIRPIN, ROUND

    shape = inp.get("conductor_shape") or (inp.get("winding") or {}).get("conductor_shape") or ROUND
    return HAIRPIN if shape == HAIRPIN else ROUND


def slice_models(model) -> list:
    """The model of every skew slice (the rotor turned by its offset, the same currents – as ``femm.skew``), or the
    model itself without skew."""
    offs = tuple(getattr(model, "skew_offsets", ()) or ())
    if len(offs) < 2:
        return [model]
    return [replace(model, rotor_angle_deg=model.rotor_angle_deg + off, skew_offsets=()) for off in offs]


def _mean_results(parts: list):
    from torqueforge.femm.skew import mean_deep

    return mean_deep(parts)


def operating_point(model, wd, method: str, *, speed_rpm: float, n_max_rpm: float = 0.0, scale: float = 1.0,
                    r_phase: float = 0.0, connection: str = "star", samples: int = SAMPLES_PER_PERIOD,
                    curve_points: int = 16, mesh_scale: float = 1.0, tol: float = 1e-3, max_iter: int = 8,
                    progress: Callable[[str], None] | None = None,
                    should_stop: Callable[[], bool] | None = None) -> AcOperatingPoint:
    """AC losses at the currents of the model's Operating Point (× ``scale``; 0: open circuit) and ``speed_rpm``.
    A, B: one field run, evaluated at ``speed_rpm`` and on ``curve_points`` speeds up to ``max(speed, n_max_rpm)``
    (the conductor mesh resolves the highest of them). B+, C: :func:`~.study.run_rotation` with resolved conductors
    (no eddy currents in the rotor – as the multistatic rotation). A skewed rotor: every slice (its own mesh) and the
    mean of their losses, as the multi-slice FEMM analyses."""
    models = slice_models(model)
    kw = {"speed_rpm": speed_rpm, "n_max_rpm": n_max_rpm, "scale": scale, "r_phase": r_phase, "connection": connection,
              "samples": samples, "curve_points": curve_points, "mesh_scale": mesh_scale, "tol": tol, "max_iter": max_iter,
              "progress": progress, "should_stop": should_stop}
    if len(models) == 1:
        return _operating_point(model, wd, method, **kw)
    t0 = time.perf_counter()
    parts = [_operating_point(m, wd, method, **kw, label_suffix=f" [skew slice {k + 1}/{len(models)}]")
             for k, m in enumerate(models)]
    out = _mean_results(parts)
    out.result = _mean_results([q.result for q in parts])
    out.notes = list(dict.fromkeys(n for q in parts for n in q.notes))
    out.notes.append(f"Skewed rotor: the AC losses are the mean of the {len(models)} slices.")
    out.seconds = time.perf_counter() - t0
    return out


def _operating_point(model, wd, method: str, *, speed_rpm: float, n_max_rpm: float = 0.0, scale: float = 1.0,
                     r_phase: float = 0.0, connection: str = "star", samples: int = SAMPLES_PER_PERIOD,
                     curve_points: int = 16, mesh_scale: float = 1.0, tol: float = 1e-3, max_iter: int = 8,
                     progress: Callable[[str], None] | None = None, should_stop: Callable[[], bool] | None = None,
                     label_suffix: str = "") -> AcOperatingPoint:
    from torqueforge_transient.study import TransientSettings, run_rotation

    if method not in METHODS:
        raise ValueError(f"Unknown AC-loss method {method!r} (one of {METHODS}).")
    if speed_rpm <= 0:
        raise ValueError("The AC losses need a speed > 0 (Operating Point).")
    t0 = time.perf_counter()
    p = model.pole_pairs
    f_op = speed_rpm / 60.0 * p
    say = progress or (lambda _m: None)
    label = ("AC losses (open circuit)" if scale == 0 else "AC losses") + label_suffix
    if method in SPEED_METHODS:
        n_top = max(float(speed_rpm), float(n_max_rpm or 0.0))
        say(f"{label}: meshing with resolved conductors…")
        mach = build_winding_machine(model, wd, samples=samples, f1_mesh_hz=n_top / 60.0 * p, mesh_scale=mesh_scale)
        wf = field_run(mach, samples=samples, scale=scale, progress=progress, should_stop=should_stop,
                       label=f"{label}: field")
        say(f"{label}: {SHORT[method]} at {speed_rpm:.0f} rpm…")
        res = evaluate(mach, wf, method, f_op)
        speeds = np.unique(np.append(np.linspace(n_top / curve_points, n_top, curve_points), float(speed_rpm)))
        say(f"{label}: {SHORT[method]} over the speed…")
        cv = excess_curves(mach, wf, method, speeds / 60.0 * p)
        out = AcOperatingPoint(method, float(speed_rpm), res, scale == 0, speeds, cv["excess"], cv["circulating"],
                               cv["p_dc"], float(np.mean(wf.torque)), wd, _plain(mach.info), int(samples))
    else:
        st = TransientSettings(ac_method=method, eddy=False, mesh_scale=mesh_scale, ac_tol=tol, ac_max_iter=max_iter)
        spp = max(1, round(samples / 6))
        sw = run_rotation(model, steps_per_60=spp, speed_rpm=float(speed_rpm), scale=scale, settings=st,
                          r_phase=r_phase, connection=connection, label=label, progress=progress,
                          should_stop=should_stop, winding=wd)
        res = sw.transient.ac
        out = AcOperatingPoint(method, float(speed_rpm), res, scale == 0, np.array([float(speed_rpm)]),
                               np.array([res.p_active - res.p_dc_active]), None, res.p_dc_active,
                               float(np.mean(sw.torque)), wd, _plain(sw.transient.mesh), int(samples))
    out.notes = list(res.notes)
    out.seconds = time.perf_counter() - t0
    return out


def _plain(info: dict) -> dict:
    """The numbers and texts of a mesh summary (what a project file may hold)."""
    return {k: v for k, v in (info or {}).items() if isinstance(v, bool | int | float | str)}


# ---------------------------------------------------------------------------------------------- efficiency maps
@dataclass
class AcMapData:
    """AC excess of the stator winding at every loss-map point: ``s[f, i, g, m]`` = (P_active − P_DC,active)/f₁²
    [W/Hz²] at the electrical frequency ``freqs[m]`` (A: one column, exact at every frequency)."""

    method: str
    currents: np.ndarray  # (Ni,) as the loss map
    gammas: np.ndarray  # (Ng,) [deg]
    i_f: np.ndarray  # (Nf,) field current levels [A]; [nan] without field winding
    freqs: np.ndarray  # (M,) [Hz] (A: [1.0])
    s: np.ndarray  # (Nf, Ni, Ng, M) [W/Hz²]
    p_dc: np.ndarray  # (Nf, Ni, Ng) DC loss of the active part [W]
    f_max: float = 0.0  # [Hz] the highest frequency the table is valid for (B; A: inf)
    calibration: dict | None = None  # see :func:`calibrate`
    winding: object = None
    samples: int = SAMPLES_PER_PERIOD
    seconds: float = 0.0
    notes: list = field(default_factory=list)
    source: str = "own"  # "femm" (the loss map's solutions) or "own" (own field run per point)
    scale: float = 1.0  # calibration factor k_AC of the Calibration tab on the AC excess (set live, not stored)

    @property
    def columns(self) -> int:
        return self.s.shape[-1]

    def _take(self, idx: np.ndarray, gammas: np.ndarray) -> AcMapData:
        return replace(self, gammas=gammas, s=self.s[:, :, idx], p_dc=self.p_dc[:, :, idx])

    def motor_part(self) -> AcMapData:
        """The motor points (γ ≤ 90°), as ``LossMapResult.motor_part``."""
        return self._take(np.flatnonzero(self.gammas <= 90.0 + 1e-9), self.gammas[self.gammas <= 90.0 + 1e-9])

    def generator_part(self) -> AcMapData:
        """The generator points (γ ≥ 90°) in motor form (γ → 180° − γ, ascending), as
        ``LossMapResult.generator_part``: the AC losses of a point do not change with the mirroring."""
        idx = np.flatnonzero(self.gammas >= 90.0 - 1e-9)[::-1]
        return self._take(idx, 180.0 - self.gammas[idx])

    def matches(self, lm) -> bool:
        """Same grid as the loss map ``lm``."""
        same = lambda a, b: len(a) == len(b) and np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
        return (same(self.currents, lm.currents) and same(self.gammas, lm.gammas)
                and same(np.asarray(self.i_f, float), np.asarray(lm.i_f, float)))

    def weights(self, f1) -> np.ndarray:
        """(…, M) interpolation weights of the frequency columns at ``f1`` [Hz] (B: linear in f₁ between the grid
        frequencies, P/f₁² of the lowest one below it; A: 1)."""
        f1 = np.atleast_1d(np.asarray(f1, float))
        m = self.columns
        if m == 1:
            return np.ones((*f1.shape, 1))
        fr = np.asarray(self.freqs, float)
        x = np.clip(f1, fr[0], fr[-1])
        j = np.clip(np.searchsorted(fr, x, side="right") - 1, 0, m - 2)
        t = (x - fr[j]) / (fr[j + 1] - fr[j])
        out = np.zeros((*f1.shape, m))
        np.put_along_axis(out, j[..., None], (1 - t)[..., None], axis=-1)
        np.put_along_axis(out, (j + 1)[..., None], t[..., None], axis=-1)
        return out

    def factor(self, f1, current) -> np.ndarray:
        """Calibration factor at ``f1`` [Hz] and the current amplitude ``current`` [A] (1 without calibration):
        that of the loss-map calibration (B+ or C) times the factor k_AC of the Calibration tab (``scale``)."""
        cal = self.calibration
        f1 = np.asarray(f1, float)
        current = np.asarray(current, float)
        k_ac = float(self.scale)
        if not cal:
            return np.full(np.broadcast(f1, current).shape, k_ac)
        fr = np.concatenate([[0.0], np.asarray(cal["freqs"], float)])
        k0 = np.interp(f1, fr, np.concatenate([[1.0], cal["k_noload"]]))
        k1 = np.interp(f1, fr, np.concatenate([[1.0], cal["k_load"]]))
        x = np.clip(current / max(float(cal["current"]), 1e-300), 0.0, 1.0) if cal["current"] > 0 else 1.0
        return (k0 + (k1 - k0) * x) * k_ac

    def excess(self, f1: float) -> np.ndarray:
        """(Nf, Ni, Ng) AC excess [W] at ``f1`` [Hz] (calibrated if a calibration is set)."""
        w = self.weights(f1)[0]
        cur = np.broadcast_to(np.asarray(self.currents, float)[None, :, None], self.p_dc.shape)
        return (self.s @ w) * f1**2 * self.factor(f1, cur)


def map_points(currents: np.ndarray, gammas: np.ndarray, fracs: np.ndarray):
    """The solved points of a loss map (as ``FemmStudy.loss_map_jobs``): (field index, current index or None for
    no load, angle index)."""
    loaded = [a for a, i in enumerate(currents) if i > 0]
    out = []
    for fi in range(len(fracs)):
        if len(loaded) < len(currents):
            out.append((fi, None, 0))
        out += [(fi, a, b) for a in loaded for b in range(len(gammas))]
    return out


def map_table(model, wd, method: str, *, current_fractions, gammas, field_fractions=None, n_max_rpm: float,
              samples: int = SAMPLES_PER_PERIOD, n_freq: int = MAP_FREQUENCIES, mesh_scale: float = 1.0,
              batch: int = 16, progress: Callable[[str], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> AcMapData:
    """AC excess at every point of a loss map (the grid of ``FemmStudy.loss_map_jobs``: Î = fractions × I_max,
    γ, field levels × I_f,max; the currents fixed in the rotor frame, one field run per point) with A or B. B on
    ``n_freq`` frequencies up to that of ``n_max_rpm``. A skewed rotor: the mean of its slices."""
    from torqueforge.femm.runner import dq_angle

    models = slice_models(model)
    # the d-axis seen from phase A at the start position of the unskewed machine: the currents of every slice are
    # those of the unskewed machine, as in the multi-slice FEMM loss map
    th0 = float(dq_angle(model, model.rotor_angle_deg))
    kw = {"current_fractions": current_fractions, "gammas": gammas, "field_fractions": field_fractions,
              "n_max_rpm": n_max_rpm, "samples": samples, "n_freq": n_freq, "mesh_scale": mesh_scale, "batch": batch,
              "progress": progress, "should_stop": should_stop, "theta_d": th0}
    if len(models) == 1:
        return _map_table(model, wd, method, **kw)
    t0 = time.perf_counter()
    parts = [_map_table(m, wd, method, **kw, label_suffix=f" [skew slice {k + 1}/{len(models)}]")
             for k, m in enumerate(models)]
    out = parts[len(parts) // 2]
    out.s = np.mean(np.stack([q.s for q in parts]), axis=0)
    out.p_dc = np.mean(np.stack([q.p_dc for q in parts]), axis=0)
    out.notes = [f"Skewed rotor: the AC losses are the mean of the {len(models)} slices."]
    out.seconds = time.perf_counter() - t0
    return out


def _map_table(model, wd, method: str, *, current_fractions, gammas, field_fractions=None, n_max_rpm: float,
               samples: int = SAMPLES_PER_PERIOD, n_freq: int = MAP_FREQUENCIES, mesh_scale: float = 1.0,
               batch: int = 16, progress: Callable[[str], None] | None = None,
               should_stop: Callable[[], bool] | None = None, theta_d: float = 0.0,
               label_suffix: str = "") -> AcMapData:

    if method not in SPEED_METHODS:
        raise ValueError(f"The efficiency maps use A (hybrid) or B (submodel), not {method!r}.")
    say = progress or (lambda _m: None)
    t0 = time.perf_counter()
    p = model.pole_pairs
    exc = model.excitation
    if exc.get("mode", "turns_current") != "turns_current":
        raise ValueError("The AC losses need the excitation 'turns and current' (absolute currents).")
    op = float(exc["current_peak"])
    i_max = float(exc.get("current_limit") or op)
    currents = i_max * np.asarray(sorted(current_fractions), dtype=float)
    gammas = np.asarray(sorted(gammas), dtype=float)
    fe = model.field_excitation
    # the field reference as FemmStudy: I_f,max (its magnitude), the maps at fractions of it
    f_ref = (abs(float(fe.get("limit") or fe["value"] or 0.0)) if fe else None)
    has_field = field_fractions is not None and len(field_fractions) > 1 and bool(f_ref)
    fracs = np.asarray(sorted(field_fractions), dtype=float) if has_field else np.array([1.0])
    i_f = fracs * f_ref if (fe and f_ref) else np.array([np.nan])
    f_max = float(n_max_rpm) / 60.0 * p
    if f_max <= 0:
        raise ValueError("The AC losses of the efficiency map need n_max > 0 (Drive Limits).")
    freqs = np.array([1.0]) if method == "hybrid" else np.linspace(f_max / n_freq, f_max, int(n_freq))
    say("AC losses (map): meshing with resolved conductors…")
    mach = build_winding_machine(model, wd, samples=samples, f1_mesh_hz=f_max, mesh_scale=mesh_scale)
    th0 = float(theta_d)
    points = map_points(currents, gammas, fracs)
    systems = acl.slot_systems(mach) if method == "submodel" else None
    shape = (len(fracs), len(currents), len(gammas))
    s = np.zeros((*shape, len(freqs)))
    p_dc = np.zeros(shape)
    loaded = [a for a, i in enumerate(currents) if i > 0]
    for start in range(0, len(points), max(1, int(batch))):
        chunk = points[start:start + batch]
        fields = []
        for n_pt, (fi, a, b) in enumerate(chunk, start=start + 1):
            amp = 0.0 if a is None else float(currents[a])
            gamma = 0.0 if a is None else float(gammas[b])
            pm = point_machine(mach, current_peak=amp, phase_angle=th0 + 90.0 + gamma,
                               field_current=float(i_f[fi]) if np.isfinite(i_f[fi]) else None)
            txt = "no load" if a is None else f"Î = {amp:.4g} A, γ = {gamma:.1f}°"
            if has_field:
                txt = f"i_f = {i_f[fi]:.4g} A, {txt}"
            fields.append(field_run(pm, samples=samples, progress=progress, should_stop=should_stop,
                                    label=f"AC losses (map){label_suffix} {n_pt}/{len(points)} {txt}"))
        say(f"AC losses (map): {SHORT[method]} of points {start + 1}–{start + len(chunk)}…")
        tab = _batch(mach, fields, method, freqs, systems, say=say, should_stop=should_stop)
        for (fi, a, b), ex, dc in zip(chunk, tab["excess"], tab["p_dc"], strict=True):
            rows = [a] if a is not None else [i for i in range(len(currents)) if i not in loaded]
            cols = [b] if a is not None else range(len(gammas))
            for ai in rows:
                for bi in cols:
                    s[fi, ai, bi] = ex / freqs**2
                    p_dc[fi, ai, bi] = dc
    out = AcMapData(method, currents, gammas, i_f, freqs, s, p_dc, math.inf if method == "hybrid" else f_max,
                    winding=wd, samples=int(samples), seconds=time.perf_counter() - t0)
    return out


def calibrate(model, wd, data: AcMapData, reference: str, *, n_max_rpm: float, speeds_frac=(1 / 3, 2 / 3, 1.0),
              r_phase: float = 0.0, connection: str = "star", samples: int = SAMPLES_PER_PERIOD,
              mesh_scale: float = 1.0, progress: Callable[[str], None] | None = None,
              should_stop: Callable[[], bool] | None = None) -> dict:
    """Calibration of the AC excess of ``data`` (A or B) with ``reference`` (B+ or C): the ratio reference / base
    method at no load and at the current of the model's Operating Point, at ``speeds_frac`` × n_max. Between the
    speeds the factor is linear in the frequency (1 at f₁ → 0, where all methods agree), between no load and the
    calibration current linear in the current amplitude (above it the factor at that current). Sets and returns
    ``data.calibration``."""
    if reference not in COUPLED_METHODS:
        raise ValueError(f"Calibration reference: B+ (iterated) or C (transient), not {reference!r}.")
    p = model.pole_pairs
    base = data.method
    rows = {"noload": [], "load": []}
    speeds = [float(n_max_rpm) * x for x in speeds_frac]
    i_op = float(model.excitation.get("current_peak", 0.0))
    cases = (("noload", 0.0), ("load", 1.0)) if i_op > 0 else (("noload", 0.0),)
    for name, scale in cases:
        for n in speeds:
            ref = operating_point(model, wd, reference, speed_rpm=n, scale=scale, r_phase=r_phase,
                                  connection=connection, samples=samples, mesh_scale=mesh_scale, progress=progress,
                                  should_stop=should_stop)
            low = operating_point(model, wd, base, speed_rpm=n, scale=scale, samples=samples, mesh_scale=mesh_scale,
                                  progress=progress, should_stop=should_stop, curve_points=1)
            e_ref = ref.result.p_active - ref.result.p_dc_active
            e_low = low.result.p_active - low.result.p_dc_active
            rows[name].append(e_ref / e_low if abs(e_low) > 1e-12 else 1.0)
    if not rows["load"]:
        rows["load"] = list(rows["noload"])
    cal = {"reference": reference, "base": base, "freqs": np.array(speeds) / 60.0 * p, "speeds_rpm": np.array(speeds),
           "k_noload": np.array(rows["noload"]), "k_load": np.array(rows["load"]), "current": i_op}
    data.calibration = cal
    return cal


# ---------------------------------------------------------------------------------------------- from FEMM
FIELD_SOURCES = ("femm", "own")
MIN_PER_SLOT_PITCH = 4  # rotor positions per slot pitch the FEMM source needs (converged from 4)


def _resolution_note(model, positions: int, what: str) -> str:
    """A warning when ``positions`` per period resolve fewer than 4 per slot pitch ("" otherwise)."""
    q = int(getattr(model.symmetry, "n_slots", 0) or 0)
    need = math.ceil(MIN_PER_SLOT_PITCH * q / model.pole_pairs) if q else 0
    if need and positions < need:
        return (f"AC losses from the {what}: {positions} rotor positions per period are fewer than 4 per slot pitch "
                f"({need}) – the higher harmonics fold onto lower ones (2–4 % low at 2 per pitch, "
                "more at no load). More positions in the analysis, or the own field run.")
    return ""


def _unskewed(model):
    return replace(model, skew_offsets=()) if tuple(getattr(model, "skew_offsets", ()) or ()) else model


def femm_operating_point(model, wd, method: str, sweep, *, speed_rpm: float, n_max_rpm: float = 0.0,
                         curve_points: int = 16, mesh_scale: float = 1.0, mach=None,
                         progress: Callable[[str], None] | None = None,
                         should_stop: Callable[[], bool] | None = None) -> AcOperatingPoint:
    """A or B at the Operating Point (``sweep``: the FEMM rotation) or at no load (the FEMM open circuit) from FEMM's
    solutions – no field run of their own (:mod:`.ac_femm`): FEMM's A_z on the slot outlines at every position of
    the full-period rotation, the slots filled again with the conductors drawn. Evaluated at ``speed_rpm`` and on
    ``curve_points`` speeds up to ``max(speed, n_max_rpm)``. A skewed rotor: every slice of the rotation
    (``skew_slices``) and the mean of their losses."""
    from .ac_femm import FemmEdge, FemmMesh, FemmSource, sweep_edge_values

    if method not in SPEED_METHODS:
        raise ValueError(f"From the FEMM solutions: A (hybrid) or B (submodel), not {method!r}.")
    if speed_rpm <= 0:
        raise ValueError("The AC losses need a speed > 0 (Operating Point).")
    if getattr(sweep, "span_el", 0.0) < 359:
        raise ValueError("The AC losses from FEMM need the rotation over a full electrical period.")
    if getattr(sweep, "current_unit", "A") != "A":
        raise ValueError("The AC losses need the excitation 'turns and current' (absolute currents).")
    t0 = time.perf_counter()
    say = progress or (lambda _m: None)
    oc = not np.any(np.abs(np.asarray(sweep.currents, float)) > 0)
    label = "AC losses (open circuit)" if oc else "AC losses"
    p = model.pole_pairs
    n_top = max(float(speed_rpm), float(n_max_rpm or 0.0))
    if mach is None:
        say(f"{label}: meshing the slots with resolved conductors…")
        mach = build_winding_machine(_unskewed(model), wd, f1_mesh_hz=n_top / 60.0 * p, mesh_scale=mesh_scale)
    slices = list(getattr(sweep, "skew_slices", None) or [sweep])
    speeds = np.unique(np.append(np.linspace(n_top / curve_points, n_top, curve_points), float(speed_rpm)))
    sources: dict = {}
    parts = []
    for k, sl in enumerate(slices):
        if should_stop is not None and should_stop():
            raise InterruptedError("Stopped.")
        mesh = FemmMesh.of(sl.base)
        key = (len(mesh.nodes_mm), len(mesh.tri), id(sl.base))
        if key not in sources:
            sources[key] = FemmSource(mach, FemmEdge.of(_unskewed(model), mesh))
        src = sources[key]
        _edge, vals = sweep_edge_values(sl, src.edge)
        wf = src.field(vals, sl.currents, sl.torque, sl.flux_linkage)
        txt = f" [skew slice {k + 1}/{len(slices)}]" if len(slices) > 1 else ""
        say(f"{label}{txt}: {SHORT[method]} from the FEMM solutions…")
        res = evaluate(mach, wf, method, speed_rpm / 60.0 * p)
        cv = excess_curves(mach, wf, method, speeds / 60.0 * p)
        parts.append(AcOperatingPoint(method, float(speed_rpm), res, oc, speeds, cv["excess"], cv["circulating"],
                                      cv["p_dc"],
                                      float(np.mean(sl.torque)), wd, _plain(mach.info), len(vals), source="femm"))
    out = parts[0] if len(parts) == 1 else _mean_results(parts)
    if len(parts) > 1:
        out.result = _mean_results([q.result for q in parts])
    out.notes = list(dict.fromkeys(n for q in parts for n in q.result.notes))
    note = _resolution_note(model, len(slices[0].currents), "open circuit" if oc else "rotation")
    if note:
        out.notes.append(note)
    if len(parts) > 1:
        out.notes.append(f"Skewed rotor: the AC losses are the mean of the {len(parts)} slices.")
    out.source = "femm"
    out.seconds = time.perf_counter() - t0
    return out


def femm_map_table(model, wd, method: str, lossmap, *, n_max_rpm: float, n_freq: int = MAP_FREQUENCIES,
                   mesh_scale: float = 1.0, batch: int = 16, mach=None, progress: Callable[[str], None] | None = None,
                   should_stop: Callable[[], bool] | None = None) -> AcMapData:
    """AC excess at every point of the FEMM loss map ``lossmap`` from its solutions (A or B; B on ``n_freq``
    frequencies up to that of ``n_max_rpm``): the outline values the loss map keeps per point and position
    (``slot_edge``), the currents of the point fixed in the rotor frame. A skewed rotor: the mean of its slices."""
    from torqueforge.femm.model import phase_current_factors
    from torqueforge.femm.runner import dq_angle

    from .ac_femm import FemmEdge, FemmSource, half_wave_completed

    if method not in SPEED_METHODS:
        raise ValueError(f"The efficiency maps use A (hybrid) or B (submodel), not {method!r}.")
    edges = getattr(lossmap, "slot_edge", None)
    edge_geo = getattr(lossmap, "slot_edge_mesh", None)
    if edges is None or edge_geo is None:
        raise ValueError("This loss map keeps no slot-outline values – run the efficiency map "
                         "again for the AC losses from FEMM.")
    if lossmap.current_unit != "A":
        raise ValueError("The AC losses need the excitation 'turns and current' (absolute currents).")
    say = progress or (lambda _m: None)
    t0 = time.perf_counter()
    p = model.pole_pairs
    f_max = float(n_max_rpm) / 60.0 * p
    if f_max <= 0:
        raise ValueError("The AC losses of the efficiency map need n_max > 0 (Drive Limits).")
    freqs = np.array([1.0]) if method == "hybrid" else np.linspace(f_max / n_freq, f_max, int(n_freq))
    if mach is None:  # (the AC mesh of the operating points, if they ran: the same for n_max)
        say("AC losses (map): meshing the slots with resolved conductors…")
        mach = build_winding_machine(_unskewed(model), wd, f1_mesh_hz=f_max, mesh_scale=mesh_scale)
    edge = FemmEdge(**edge_geo)
    src = FemmSource(mach, edge)
    systems = acl.slot_systems(mach) if method == "submodel" else None
    edges = np.asarray(edges)  # (S, Nf, Ni, Ng, solved, n)
    n_pos = int(lossmap.positions)
    solved = edges.shape[-2]
    th0 = float(lossmap.rotor_angle_mech)
    rotor = th0 + np.arange(n_pos) * 360.0 / n_pos / p
    theta = dq_angle(model, rotor)
    currents, gammas = np.asarray(lossmap.currents, float), np.asarray(lossmap.gammas, float)
    shape = edges.shape[1:4]
    loaded = [a for a, i in enumerate(currents) if i > 0]
    fracs = range(shape[0])
    points = [(fi, None, 0) for fi in fracs] if len(loaded) < len(currents) else []
    points += [(fi, a, b) for fi in fracs for a in loaded for b in range(len(gammas))]
    s = np.zeros((*shape, len(freqs)))
    p_dc = np.zeros(shape)
    n_sl = edges.shape[0]
    kmax = (n_pos - 1) // 2
    n_probe = len(src.fill.probe)
    batch = max(1, int(batch))
    # blocks of points as large as the memory of their spectra allows (B: one factorisation per slot matrix and
    # block); the fields filled in sub-blocks of ``batch`` (their nodal values are large)
    block = max(batch, _block_points(mach, n_pos) // n_sl)
    for start in range(0, len(points), block):
        chunk = points[start:start + block]
        n_ch = len(chunk)
        spec = np.empty((n_sl * n_ch, kmax + 1, n_probe), complex)
        cur_k = np.empty((n_sl * n_ch, kmax + 1, 3), complex)
        dc = np.empty(n_sl * n_ch)
        for sl in range(n_sl):
            for c0 in range(0, n_ch, batch):
                if should_stop is not None and should_stop():
                    raise InterruptedError("Stopped.")
                say(f"AC losses (map): fields of points {start + c0 + 1}–{start + min(c0 + batch, n_ch)} of "
                    f"{len(points)} from the FEMM solutions…")
                fields = []
                for fi, a, b in chunk[c0:c0 + batch]:
                    amp = 0.0 if a is None else float(currents[a])
                    gamma = 0.0 if a is None else float(gammas[b])
                    cur = amp * np.array([phase_current_factors(t + 90.0 + gamma) for t in theta])
                    vals = edges[sl, fi, a if a is not None else 0, b]
                    if solved < n_pos:
                        vals = half_wave_completed(vals, n_pos)
                    fields.append(src.field(vals, cur))
                rows = slice(sl * n_ch + c0, sl * n_ch + c0 + len(fields))
                spec[rows], cur_k[rows], dc[rows] = _spectra(mach, fields)
                del fields
        say(f"AC losses (map): {SHORT[method]} of points {start + 1}–{start + n_ch} of {len(points)}…")
        tab = _evaluate(mach, src.fill.probe, spec, cur_k, dc, method, freqs, systems, say=say,
                        should_stop=should_stop)
        del spec
        ex_sum = tab["excess"].reshape(n_sl, n_ch, -1).sum(axis=0)
        dc_sum = tab["p_dc"].reshape(n_sl, n_ch).sum(axis=0)
        for (fi, a, b), ex, p0 in zip(chunk, ex_sum / n_sl, dc_sum / n_sl, strict=True):
            rows = [a] if a is not None else [i for i in range(len(currents)) if i not in loaded]
            cols = [b] if a is not None else range(len(gammas))
            for ai in rows:
                for bi in cols:
                    s[fi, ai, bi] = ex / freqs**2
                    p_dc[fi, ai, bi] = p0
    out = AcMapData(method, currents, gammas, np.asarray(lossmap.i_f, float), freqs, s, p_dc,
                    math.inf if method == "hybrid" else f_max, winding=wd, samples=n_pos,
                    seconds=time.perf_counter() - t0, source="femm")
    note = _resolution_note(model, n_pos, "loss map")
    if note:
        out.notes.append(note)
    if n_sl > 1:
        out.notes.append(f"Skewed rotor: the AC losses are the mean of the {n_sl} slices.")
    return out


def calibration_text(cal: dict | None) -> str:
    if not cal:
        return ""
    ks = ", ".join(f"{n:.0f} rpm: {a:.3f} / {b:.3f}" for n, a, b in
                   zip(cal["speeds_rpm"], cal["k_noload"], cal["k_load"], strict=True))
    return (f"AC excess of {SHORT[cal['base']]} calibrated with {SHORT[cal['reference']]} (factor at no load / at "
            f"Î = {cal['current']:.4g} A: {ks}; linear in f₁ and Î in between)")
