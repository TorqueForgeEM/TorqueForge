"""Loss maps and efficiency maps.

**Loss map** (FEMM): on a polar current grid Î × γ (EESM: × field current i_f) every point is a
multistatic rotation over one electrical period with the current vector fixed in the rotor frame.
Each point yields the mean torque, the mean ψ_d/ψ_q and the material-independent iron-loss integrals
(see :func:`losses.loss_integrals`) per region and component, normalised to a 1 Hz fundamental, and (magnet
rotors) the magnet eddy-current loss integrals per magnet piece and width segmentation (:mod:`magnet_losses`).

**Speed scaling**: the magnetostatic field does not depend on the speed, so one sweep serves every
speed: with f_1 = n/60·p, hysteresis ∝ f_1, eddy currents ∝ f_1², excess ∝ f_1^1.5 (exact for the
Bertotti model evaluated per harmonic; eddy-current reaction on the field is neglected); magnet losses ∝ f_1².

**Efficiency map**: for every (speed, torque) cell the operating point with the lowest total loss
P_cu + P_fe + P_PM (+ P_f) within the current limit Î_max and the voltage limit (U_dc/√3 star, U_dc delta) is chosen from a fine
interpolated grid (I, γ[, i_f]); efficiency η = T·ω / (T·ω + losses). The torque is the air-gap
torque (iron losses are supplied electrically); mechanical losses are not included.
"""

from __future__ import annotations

import copy
import hashlib
import math
import pickle
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..winding import line_current_factor, line_voltage_factor, phase_voltage_limit, voltage_limit_label
from .fluxmap import field_level_steps
from .losses import LOSS_COMPONENTS, LOSS_REGIONS, CoreLoss, excess_warnings, losses_from_integrals
from .magnet_losses import MagnetLossData, effective_integral
from .model import FemmModel
from .sleeve import SleeveLossData
from .wedge import wedge_note


@dataclass
class LossMapResult:
    model: FemmModel
    rotor_angle_mech: float  # start position of every rotation
    current_unit: str
    currents: np.ndarray  # (Ni,) ascending from 0
    gammas: np.ndarray  # (Ng,) [deg]
    i_f: np.ndarray  # (Nf,) field current levels; [nan] without field winding
    field_unit: str
    torque: np.ndarray  # (Nf, Ni, Ng) mean air-gap torque over the period [Nm]
    torque_ripple: np.ndarray  # (Nf, Ni, Ng) peak-to-peak [Nm]
    psi_d: np.ndarray  # (Nf, Ni, Ng) mean over the period
    psi_q: np.ndarray
    integrals: np.ndarray  # (Nf, Ni, Ng, 3 regions, 3 components), see losses.loss_integrals
    alpha: float | tuple[float, float]  # hysteresis exponent(s) the integrals were computed with (stator, rotor)
    positions: int  # rotor positions per electrical period
    i_rated: float
    flux_linkage_per_turn: bool
    solve_seconds: float
    # magnet eddy-current loss integrals (Nf, Ni, Ng, pieces, NC_MAX) – see magnet_losses.magnet_integrals – and the
    # widths of the magnet pieces [mm]; None without magnets
    magnet_integrals: np.ndarray | None = None
    magnet_widths: np.ndarray | None = None
    # sleeve eddy-current loss integral (Nf, Ni, Ng), whole machine: P = σ·f_1²·S (sleeve.sleeve_integral); None
    # without sleeve
    sleeve_integrals: np.ndarray | None = None
    # rotor wedge eddy-current loss integrals (Nf, Ni, Ng, wedges, 1, modes) – magnet_losses.magnet_integrals of the
    # wedges, unsegmented – and the widths of the wedges [mm]; None without wedges
    wedge_integrals: np.ndarray | None = None
    wedge_widths: np.ndarray | None = None
    fields: object | None = None  # snapshots.FieldSnapshots: fields of characteristic points with |B| over the period
    torque_steps: np.ndarray | None = None  # (Nf, Ni, Ng, solved positions) torque at every position [Nm]
    # Ultra fast: torque and flux linkages only (a few rotor positions) – the loss integrals are zero, no magnet, sleeve
    # or wedge integrals: the maps show the MTPA operation with the copper losses only
    flux_only: bool = False
    # A_z on the outlines of the slots (FEMM's nodes there) at every solved position of every point: the field of the
    # AC winding losses from FEMM (torqueforge_transient.ac_femm) – (skew slices, Nf, Ni, Ng, solved positions, nodes)
    # float32, and those nodes (FemmEdge fields); None if the outlines could not be found
    slot_edge: np.ndarray | None = None
    slot_edge_mesh: dict | None = None

    # ------------------------------------------------------------------ motor and generator operation
    _GAMMA_AXIS = ("torque", "torque_ripple", "psi_d", "psi_q", "integrals", "magnet_integrals", "sleeve_integrals",
                   "wedge_integrals", "torque_steps")  # arrays with the current angle as their third axis

    @property
    def has_generator(self) -> bool:
        """The loss map has solved generator points (current angles γ > 90°)."""
        return bool(np.any(self.gammas > 90.0 + 1e-9))

    def _take(self, idx: np.ndarray, **changes) -> LossMapResult:
        from dataclasses import replace

        arrays = {k: (np.take(getattr(self, k), idx, axis=2) if getattr(self, k, None) is not None else None)
                  for k in self._GAMMA_AXIS}
        # (the slot outlines belong to the AC losses of the whole loss map, not to its motor / generator part)
        return replace(self, gammas=self.gammas[idx], **(arrays | {"slot_edge": None} | changes))

    def motor_part(self) -> LossMapResult:
        """The motor operation: the points with γ ≤ 90° (the loss map itself if it has no generator points)."""
        if not self.has_generator:
            return self
        return self._take(np.flatnonzero(self.gammas <= 90.0 + 1e-9))

    def generator_part(self) -> LossMapResult:
        """The generator operation in motor form for ``efficiency_maps(generator=True)``: the points with γ ≥ 90°
        mirrored at the d-axis (γ' = 180° − γ: i_q' = −i_q, ψ_q' = −ψ_q, T' = −T; losses unchanged). Without solved
        generator points: the motor points themselves – the generator taken as the mirror image of the motor
        operation (exact for rotors symmetric to the d-axis)."""
        if not self.has_generator:
            return self.motor_part()
        idx = np.flatnonzero(self.gammas >= 90.0 - 1e-9)[::-1]
        part = self._take(idx, fields=None)
        part.gammas = 180.0 - part.gammas
        part.torque, part.psi_q = -part.torque, -part.psi_q
        if part.torque_steps is not None:
            part.torque_steps = -part.torque_steps
        return part

    @property
    def has_wedges(self) -> bool:
        return getattr(self, "wedge_integrals", None) is not None

    def wedge_losses(self, speed_rpm: float, data: MagnetLossData | None) -> np.ndarray:
        """(Nf, Ni, Ng) wedge eddy-current losses [W] at ``speed_rpm`` (zeros without wedges or for an insulator)."""
        if not self.has_wedges or data is None or data.sigma <= 0:
            return np.zeros(self.torque.shape)
        f1 = speed_rpm / 60.0 * self.model.pole_pairs
        return data.sigma * f1**2 * effective_integral(self.wedge_integrals, self.wedge_widths, self.model, data)

    @property
    def has_sleeve(self) -> bool:
        return getattr(self, "sleeve_integrals", None) is not None

    def sleeve_losses(self, speed_rpm: float, data: SleeveLossData) -> np.ndarray:
        """(Nf, Ni, Ng) sleeve eddy-current losses [W] at ``speed_rpm`` (zeros without sleeve)."""
        if not self.has_sleeve or data is None:
            return np.zeros(self.torque.shape)
        f1 = speed_rpm / 60.0 * self.model.pole_pairs
        return data.sigma * f1**2 * self.sleeve_integrals

    @property
    def has_magnets(self) -> bool:
        return getattr(self, "magnet_integrals", None) is not None

    def magnet_s(self, data: MagnetLossData | None) -> np.ndarray | None:
        """(Nf, Ni, Ng) magnet-loss integral of the whole machine for the segmentation of ``data``:
        P_PM = σ·f_1²·S [W]. None without magnets or magnet data."""
        if not self.has_magnets or data is None:
            return None
        return effective_integral(self.magnet_integrals, self.magnet_widths, self.model, data)

    def magnet_losses(self, speed_rpm: float, data: MagnetLossData) -> np.ndarray:
        """(Nf, Ni, Ng) magnet eddy-current losses [W] at ``speed_rpm`` (zeros without magnets)."""
        s = self.magnet_s(data)
        if s is None:
            return np.zeros(self.torque.shape)
        f1 = speed_rpm / 60.0 * self.model.pole_pairs
        return data.sigma * f1**2 * s

    @property
    def has_field(self) -> bool:
        return not np.isnan(self.i_f).all()

    @property
    def points(self) -> int:
        """Current points per field level (the no-load point counted once)."""
        loaded = int((self.currents > 0).sum())
        return loaded * len(self.gammas) + (loaded < len(self.currents))

    @property
    def label(self) -> str:
        txt = f"polar Î × γ {len(self.currents)} × {len(self.gammas)}"
        if self.has_field:
            txt += f" × i_f {len(self.i_f)}"
        return f"{txt}, {self.positions} positions/period"

    def iron_losses(self, speed_rpm: float, core: CoreLoss) -> np.ndarray:
        """(Nf, Ni, Ng, 3 regions, 3 components) iron losses [W] at ``speed_rpm``."""
        f1 = speed_rpm / 60.0 * self.model.pole_pairs
        return losses_from_integrals(self.integrals, core, f1)

    def fine_grids(self, i_max: float | None = None, n_current: int = 161, step_deg: float = 0.2,
                   n_field: int = 21, grid: str = "polar", magnet: MagnetLossData | None = None,
                   sleeve: SleeveLossData | None = None, wedge: MagnetLossData | None = None, ac=None):
        """Yield ``(i_f, arrays)`` on a fine grid per (interpolated) field level. ``arrays`` holds 2-D arrays:
        ``I``, ``gamma`` [rad], ``i_d``, ``i_q``, ``psi_d``, ``psi_q``, ``torque``, the iron-loss integrals
        ``S_stator`` / ``S_rotor`` (…, 3 components) and the magnet-loss integral ``S_magnet`` for the segmentation
        of ``magnet`` (0 without magnets), the sleeve-loss integral ``S_sleeve`` times σ_sleeve / σ_magnet-free
        scale of ``sleeve`` (P = f_1²·S_sleeve; 0 without sleeve), likewise ``S_wedge`` of ``wedge``. Bicubic
        splines over (I, γ), splines along i_f.

        ``grid="polar"``: (n_I, n_γ), I = 0 … i_max × γ over the map's range in ``step_deg``. ``grid="dq"``:
        (n_iq, n_id), i_q = 0 … i_max in ``n_current`` steps × i_d over the map's range in the same step; the
        points outside the current circle or the map's angle range are NaN. Along an iso-torque line at
        light load in field weakening (γ → 90°) the polar grid moves in large current steps (I = i_q/cos γ),
        the Cartesian one in steps of i_d.

        ``ac``: the AC losses of the stator winding at the points of this map (``AcMapData``): ``S_ac`` (…, M) the AC
        excess / f_1² on its frequency columns, splined like the iron-loss integrals."""
        from scipy.interpolate import RectBivariateSpline, make_interp_spline

        i_max = self.i_rated if i_max is None else i_max
        g0, g1 = float(self.gammas.min()), float(self.gammas.max())
        outside = None
        if grid == "dq":
            step = i_max / (n_current - 1)
            d_lo, d_hi = -i_max * math.sin(math.radians(min(g1, 90.0))), -i_max * math.sin(math.radians(g0))
            n_d = max(2, round((d_hi - d_lo) / step) + 1)
            i_q, i_d = np.meshgrid(np.linspace(0.0, i_max, n_current), np.linspace(d_lo, d_hi, n_d), indexing="ij")
            if d_lo < 0 < d_hi:  # i_d = 0 exactly on the grid (the no-load point and pure i_q)
                i_d = i_d - i_d[0, np.argmin(np.abs(i_d[0]))]
            ii, gg = np.hypot(i_d, i_q), np.arctan2(-i_d, i_q)
            tol = 1e-9
            outside = (ii > i_max * (1 + tol)) | (gg < math.radians(g0) - tol) | (gg > math.radians(g1) + tol)
            ii, gg = np.minimum(ii, i_max), np.clip(gg, math.radians(g0), math.radians(g1))
        else:
            gam = np.radians(np.linspace(g0, g1, round((g1 - g0) / step_deg) + 1))
            ii, gg = np.meshgrid(np.linspace(0.0, i_max, n_current), gam, indexing="ij")
        g = np.radians(self.gammas)
        kx, ky = min(3, len(self.currents) - 1), min(3, len(g) - 1)
        s_st = self.integrals[..., :2, :].sum(axis=3)  # stator teeth + yoke: (Nf, Ni, Ng, 3)
        s_rot = self.integrals[..., 2, :]  # rotor
        s_pm = self.magnet_s(magnet)
        s_pm = np.zeros(self.torque.shape) if s_pm is None else s_pm
        s_sl = self.sleeve_losses(60.0 / self.model.pole_pairs, sleeve)  # at f_1 = 1 Hz: P = f_1²·S
        s_wd = self.wedge_losses(60.0 / self.model.pole_pairs, wedge)
        s_ac = None if ac is None else np.moveaxis(np.asarray(ac.s, float), -1, 0)  # (M, Nf, Ni, Ng)

        def level(fi: int) -> np.ndarray:
            data = [self.psi_d[fi], self.psi_q[fi], self.torque[fi], *np.moveaxis(s_st[fi], -1, 0),
                    *np.moveaxis(s_rot[fi], -1, 0), s_pm[fi], s_sl[fi], s_wd[fi],
                    *(() if s_ac is None else tuple(s_ac[:, fi]))]
            return np.stack([RectBivariateSpline(self.currents, g, d, kx=kx, ky=ky).ev(ii, gg) for d in data])

        stacks = np.stack([level(fi) for fi in range(len(self.i_f))])  # (Nf, 12, n_I, n_g)
        if self.has_field and len(self.i_f) > 1:
            spline = make_interp_spline(self.i_f, stacks, k=min(3, len(self.i_f) - 1), axis=0)
            levels = [(float(f), spline(f)) for f in np.linspace(self.i_f.min(), self.i_f.max(), n_field)]
        else:
            levels = [(float(self.i_f[0]), stacks[0])]
        if grid != "dq":
            i_d, i_q = -ii * np.sin(gg), ii * np.cos(gg)
        for f, d in levels:
            if outside is not None:
                d = np.where(outside[None], np.nan, d)
            out = {"I": ii, "gamma": gg, "i_d": i_d, "i_q": i_q, "psi_d": d[0], "psi_q": d[1], "torque": d[2],
                   "S_stator": np.clip(np.moveaxis(d[3:6], 0, -1), 0.0, None),
                   "S_rotor": np.clip(np.moveaxis(d[6:9], 0, -1), 0.0, None),
                   "S_magnet": np.clip(d[9], 0.0, None), "S_sleeve": np.clip(d[10], 0.0, None),
                   "S_wedge": np.clip(d[11], 0.0, None)}
            if s_ac is not None:
                out["S_ac"] = np.clip(np.moveaxis(d[12:], 0, -1), 0.0, None)
            yield f, out


# Operating strategies: what is minimised for every (speed, torque) cell. The efficiency is always
# evaluated with all losses.
STRATEGIES: dict[str, str] = {
    "mtpa": "MTPA – minimum copper losses",
    "weighted": "Weighted losses (loss shifting)",
    "me": "Maximum efficiency",
    "cf": "Constant flux – i_d = 0",
}

# (key, label, unit)
EFFICIENCY_QUANTITIES: dict[str, tuple[str, str]] = {
    "eta": ("Efficiency η", "%"),
    "p_loss": ("Total losses", "W"),
    "p_cu": ("Stator copper losses", "W"),
    "p_cu_ac": ("Stator copper losses – AC excess (skin, proximity)", "W"),
    "p_field": ("Field copper losses", "W"),
    "p_fe": ("Iron losses", "W"),
    "p_hyst": ("Iron losses – hysteresis", "W"),
    "p_eddy": ("Iron losses – eddy current", "W"),
    "p_excess": ("Iron losses – excess", "W"),
    "p_pm": ("Magnet eddy-current losses", "W"),
    "p_sleeve": ("Sleeve eddy-current losses", "W"),
    "p_wedge": ("Wedge eddy-current losses", "W"),
    "p_fw": ("Mechanical losses (friction, windage)", "W"),
    "p_stator": ("Stator losses (copper + iron)", "W"),
    "p_rotor": ("Rotor losses (field copper + iron + magnets + sleeve + wedges)", "W"),
    "p_mech": ("Mechanical power T·ω", "kW"),
    "p_in": ("Electrical input power", "kW"),
    "current": ("Phase current Î (peak)", "A"),
    "current_rms": ("Phase current (rms)", "A"),
    "current_line": ("Line current (rms)", "A"),
    "i_d": ("d-axis current i_d", "A"),
    "i_q": ("q-axis current i_q", "A"),
    "gamma": ("Current angle γ", "° el."),
    "load_angle": ("Load angle δ (terminal voltage vs. q-axis)", "° el."),
    "i_f": ("Field current i_f", ""),
    "voltage": ("Phase voltage (peak)", "V"),
    "voltage_ll": ("Line-to-line voltage (rms)", "V"),
    "power_factor": ("Power factor cos φ", "-"),
    "psi": ("Flux linkage |ψ|", "Wb"),
}
# stored with the map but not offered as a quantity: the stator share of the iron-loss components (the rotor share is
# the rest) – the operating point of a map column at another speed (load profile below the first column)
HIDDEN_QUANTITIES: tuple[str, ...] = ("p_hyst_stator", "p_eddy_stator", "p_excess_stator")


@dataclass
class EfficiencyMap:
    speed_rpm: np.ndarray  # (Ns,)
    torque: np.ndarray  # (Nt,) torque axis [Nm], 0 … maximum
    data: dict[str, np.ndarray]  # key -> (Nt, Ns), NaN outside the operating range
    envelope: np.ndarray  # (Ns,) maximum torque [Nm]
    v_max: float
    i_max: float
    r_phase: float
    field_coefficient: float
    field_unit: str
    has_field: bool
    notes: list[str] = field(default_factory=list)
    material: CoreLoss | None = None  # iron-loss data used (for loss-map views at other speeds)
    magnet: MagnetLossData | None = None  # magnet-loss data used (None: magnet losses not included)
    sleeve: SleeveLossData | None = None  # sleeve-loss data used (None: no sleeve)
    wedge: MagnetLossData | None = None  # wedge-loss data used (None: no or insulating wedges)
    strategy: str = "me"
    k_rotor: float = 1.0
    connection: str = "star"  # of the phase windings (voltage limit, line quantities)
    # key -> (Ns,) values of the operating point on the envelope (maximum torque) at every speed
    edge: dict[str, np.ndarray] = field(default_factory=dict)
    generator: bool = False  # a generator map: ``torque`` and ``envelope`` are braking-torque magnitudes
    # motor map: its generator map, shown below the torque axis (None: motor operation only)
    generator_map: EfficiencyMap | None = None
    friction: object | None = None  # the mechanical losses included (femm.friction.FrictionModel; None: none)

    @property
    def label(self) -> str:
        txt = STRATEGIES.get(self.strategy, self.strategy)
        return f"{txt} (k_R = {self.k_rotor:g})" if self.strategy == "weighted" else txt

    def quantities(self) -> dict[str, tuple[str, str]]:
        """Plottable quantities (label, unit) – field current / field losses only with a field winding. The total
        and the rotor losses name the components they hold for this machine ("Total losses" of the loss map
        are iron and rotor eddy currents only)."""
        eddy = [name for name, attr in (("magnets", "magnet"), ("sleeve", "sleeve"), ("wedges", "wedge"))
                if getattr(self, attr, None) is not None]
        fw = ["friction, windage"] if getattr(self, "friction", None) is not None else []
        labels = {"p_loss": f"Total losses ({' + '.join(['copper', 'iron', *eddy, *fw])})",
                  "p_rotor": f"Rotor losses ({' + '.join([*(['field copper'] if self.has_field else []), 'iron', *eddy])})"}
        out = {}
        for k, (label, unit) in EFFICIENCY_QUANTITIES.items():
            if k in ("i_f", "p_field") and not self.has_field:
                continue
            if k == "p_pm" and getattr(self, "magnet", None) is None:
                continue
            if k == "p_sleeve" and getattr(self, "sleeve", None) is None:
                continue
            if k == "p_wedge" and getattr(self, "wedge", None) is None:
                continue
            if k == "p_fw" and getattr(self, "friction", None) is None:
                continue
            out[k] = (labels.get(k, label), self.field_unit if k == "i_f" else unit)
        return out

    def contour_grid(self, z: np.ndarray, z_edge: np.ndarray | None = None):
        """``(speed, torque, z)`` as 2-D arrays for contour plots that reach the envelope: in every speed
        column the cells above the highest valid grid torque are moved onto the envelope and take the
        value of the envelope point (otherwise a staircase band stays empty below the envelope)."""
        s, t = np.meshgrid(self.speed_rpm, self.torque)
        t, z = t.copy(), np.array(z, dtype=float)
        if z_edge is None:
            return s, t, z
        for j in range(len(self.speed_rpm)):
            if not np.isfinite(z_edge[j]):
                continue
            valid = np.flatnonzero(np.isfinite(z[:, j]))
            above = (valid[-1] + 1) if len(valid) else 0
            t[above:, j] = self.envelope[j]
            z[above:, j] = z_edge[j]
        return s, t, z

    def peak(self, key: str = "eta") -> tuple[float, float, float]:
        """(value, speed, torque) of the maximum of ``key``."""
        a = self.data[key]
        if np.isnan(a).all():
            return math.nan, math.nan, math.nan
        t, s = np.unravel_index(np.nanargmax(a), a.shape)
        return float(a[t, s]), float(self.speed_rpm[s]), float(self.torque[t])

    def at(self, key: str, speed_rpm: float, torque: float) -> float:
        """Value of ``key`` in the cell nearest to (speed, torque)."""
        s = int(np.argmin(np.abs(self.speed_rpm - speed_rpm)))
        t = int(np.argmin(np.abs(self.torque - torque)))
        return float(self.data[key][t, s])


def _as_generator(d: dict, p_mech: np.ndarray, p_loss: np.ndarray) -> dict:
    """Map quantities of the motor form (``efficiency_maps(generator=True)``) as those of the generator: braking
    torque, P_mech < 0, electrical power fed back, i_q < 0, γ = 180° − γ', load angle and power factor of the
    generator."""
    out = dict(d)
    p_el_out = p_mech - p_loss  # electrical power fed back [W]
    out["eta"] = np.divide(100 * p_el_out, p_mech, out=np.zeros_like(p_mech), where=p_mech > 0)
    out["p_mech"] = -p_mech / 1e3
    out["p_in"] = -p_el_out / 1e3
    out["i_q"] = -d["i_q"]
    out["gamma"] = 180.0 - d["gamma"]
    out["load_angle"] = -d["load_angle"]
    out["power_factor"] = -d["power_factor"]
    return out


TIE_BREAK = 1e-9  # [W/A²]: between operating points of equal objective the one with the smaller current


def _iso_torque_candidates(levels, torques: np.ndarray, chunk: int = 16) -> dict[str, np.ndarray]:
    """Operating points with *exactly* the grid torques: for every current angle γ of the fine grid
    (and every field level) the currents where T(I, γ) crosses a grid torque, linearly interpolated
    between the fine current samples. Parametrising the iso-torque line by γ resolves its tangent
    point with the current circle (MTPA) to the γ step. Torque 0 additionally takes the no-load
    point. Returned sorted by torque index ``t``, then by field level ``lvl``."""
    keys2 = ("I", "gamma", "i_d", "i_q", "psi_d", "psi_q", "S_magnet", "S_sleeve", "S_wedge")
    keys3 = ("S_stator", "S_rotor", *(("S_ac",) if levels and "S_ac" in levels[0][1] else ()))  # (…, k) arrays
    out = {k: [] for k in (*keys2, *keys3, "i_f", "t", "lvl")}
    t_tol = 1e-6 * max(float(torques.max()), 1.0)
    for lvl, (f, a) in enumerate(levels):
        T = a["torque"]
        for c0 in range(0, len(torques), chunk):
            tt = torques[c0:c0 + chunk]
            s = T[:, :, None] - tt[None, None, :]
            s0, s1 = s[:-1], s[1:]
            i, j, k = np.nonzero(((s0 < 0) & (s1 >= 0)) | ((s0 >= 0) & (s1 < 0)))
            fr = s0[i, j, k] / (s0[i, j, k] - s1[i, j, k])
            for key in (*keys2, *keys3):
                q = a[key]
                lo, hi = q[i, j], q[i + 1, j]
                out[key].append(lo + (fr[:, None] if q.ndim == 3 else fr) * (hi - lo))
            out["t"].append(k + c0)
            out["i_f"].append(np.full(len(i), f))
            out["lvl"].append(np.full(len(i), lvl))
        if abs(torques[0]) <= t_tol:
            # torque 0: the first grid row (polar: the no-load point I = 0; Cartesian: i_q = 0, pure i_d – the
            # no-load operation in field weakening) where its torque is negligible
            row = np.flatnonzero(np.isfinite(T[0]) & (np.abs(T[0]) <= 0.01 * np.nanmax(np.abs(T))))
            if len(row) and np.allclose(a["I"][0], a["I"][0, 0]):  # polar: all the same point
                row = row[:1]
            out["t"].append(np.zeros(len(row), dtype=int))
            out["i_f"].append(np.full(len(row), f))
            out["lvl"].append(np.full(len(row), lvl))
            for key in (*keys2, *keys3):
                out[key].append(a[key][0, row])
    c = {k: np.concatenate(v) for k, v in out.items()}
    order = np.lexsort((c["lvl"], c["t"]))
    return {k: v[order] for k, v in c.items()}


def _omega_max(a: dict, r_phase: float, v_max: float) -> np.ndarray:
    """Highest electrical angular speed at which the operating points ``a`` (i_d, i_q, ψ_d, ψ_q)
    stay within the voltage limit: v² = ω²|ψ|² + 2ωR(i_q ψ_d − i_d ψ_q) + R²I² ≤ v_max².
    −1 where the limit is exceeded already at standstill, ∞ where it is never reached."""
    v2 = (v_max * (1 + 1e-9)) ** 2
    a2 = a["psi_d"] ** 2 + a["psi_q"] ** 2
    b = r_phase * (a["i_q"] * a["psi_d"] - a["i_d"] * a["psi_q"])
    cc = r_phase**2 * (a["i_d"] ** 2 + a["i_q"] ** 2) - v2
    with np.errstate(divide="ignore", invalid="ignore"):
        root = (-b + np.sqrt(np.maximum(b * b - a2 * cc, 0.0))) / a2
        lin = np.where(b > 0, -cc / (2 * b), np.inf)
    w = np.where(a2 > 1e-30, root, lin)
    return np.where(cc > 0, -1.0, w)


def _envelope(levels, omegas: np.ndarray, r_phase: float, v_max: float, mask=None):
    """Largest torque per speed among the points of ``levels`` whose highest feasible speed reaches ω (``mask``:
    which points of a level count, e.g. i_d = 0). Returns ``(envelope, pick, level, flat)``: ``pick`` per speed the
    index into ``level`` / ``flat`` (level number, flat index in it) of the envelope point, or -1."""
    t, w, lv, flat = [], [], [], []
    for n, (_, a) in enumerate(levels):
        tq, wm = a["torque"].ravel(), _omega_max(a, r_phase, v_max).ravel()
        keep = np.isfinite(tq) & np.isfinite(wm)
        if mask is not None:
            keep &= mask(a).ravel()
        idx = np.flatnonzero(keep)
        t.append(tq[idx])
        w.append(wm[idx])
        lv.append(np.full(len(idx), n))
        flat.append(idx)
    t_all, w_all, lv, flat = (np.concatenate(x) for x in (t, w, lv, flat))
    if not len(t_all):
        return np.zeros(len(omegas)), np.full(len(omegas), -1), lv, flat
    order = np.argsort(-w_all)
    t_sorted = t_all[order]
    t_cum = np.maximum.accumulate(t_sorted)
    at_max = np.maximum.accumulate(np.where(t_sorted >= t_cum, np.arange(len(order)), 0))  # position of the max
    n_ok = np.searchsorted(-w_all[order], -omegas, side="right")
    envelope = np.maximum(np.where(n_ok > 0, t_cum[np.maximum(n_ok - 1, 0)], 0.0), 0.0)
    pick = order[at_max[np.maximum(n_ok - 1, 0)]]
    return envelope, np.where(n_ok > 0, pick, -1), lv, flat


def _id_zero(a: dict, i_max: float) -> np.ndarray:
    """Points with i_d = 0 (constant flux): exact on the Cartesian grid, within 1e-6·Î on the polar one."""
    return np.abs(np.nan_to_num(a["i_d"], nan=np.inf)) <= 1e-6 * max(i_max, 1e-12)


def _alpha_note(alpha) -> str:
    """Hysteresis exponent(s) of the loss-map run: one value or (stator, rotor)."""
    a_st, a_rot = alpha if isinstance(alpha, tuple | list) else (alpha, alpha)
    text = f"α = {a_st:g}" if a_st == a_rot else f"α = {a_st:g} (stator) / {a_rot:g} (rotor)"
    method = getattr(a_st, "method", "harmonic")
    how = {"rainflow": " Iron losses evaluated in the time domain (minor loops by rainflow).",
           "lavers": f" Iron losses evaluated in the time domain (Lavers correction, k_L = "
                     f"{getattr(a_st, 'lavers_k', 0.65):g})."}.get(method, "")
    return f"Hysteresis exponent {text} is fixed by the FEMM run (re-run after changing it).{how}"


# the maps of the last calls: the same loss map and inputs give the same maps – e.g. the mirrored generator map
# of the drive-cycle losses, asked for again on every edit of the load profile. Keyed by the content of the loss map and
# every input; a hit returns a copy, so no caller sees another caller's changes.
_MAPS_CACHE: OrderedDict = OrderedDict()
_MAPS_CACHE_SIZE = 4
_MAPS_LOCK = threading.Lock()
_LM_ARRAYS = ("currents", "gammas", "i_f", "torque", "psi_d", "psi_q", "integrals", "magnet_integrals",
              "magnet_widths", "sleeve_integrals", "wedge_integrals", "wedge_widths")


def _maps_key(lm: LossMapResult, args: tuple) -> tuple:
    h = hashlib.blake2b(digest_size=20)
    for name in _LM_ARRAYS:
        a = getattr(lm, name, None)
        if a is None:
            h.update(f"{name}:None;".encode())
            continue
        a = np.ascontiguousarray(a, dtype=float)
        h.update(f"{name}:{a.shape};".encode())
        h.update(a.tobytes())
    m = lm.model  # (what the maps take from the model: pole pairs, slots, axial length, symmetry)
    model = (m.pole_pairs, getattr(m, "slots", None), getattr(m, "depth_mm", None),
             getattr(getattr(m, "symmetry", None), "repeats", None))
    h.update(pickle.dumps((lm.i_rated, lm.current_unit, lm.field_unit, lm.alpha, lm.positions,
                           lm.flux_linkage_per_turn, model, args), protocol=4))
    return id(lm.model), h.hexdigest()


def ac_note(ac) -> str:
    """What the AC losses of the stator winding in the maps are."""
    from torqueforge_transient.ac_multistatic import SHORT, calibration_text

    how = ("∝ n² (A – exact for a field independent of the speed)" if ac.method == "hybrid" else
           f"on {ac.columns} frequencies up to {ac.f_max:.4g} Hz (B – slot eddy-current model; linear in the "
           "frequency between them)")
    cal = calibration_text(ac.calibration)
    k = float(getattr(ac, "scale", 1.0))
    return (f"Stator copper losses include the AC excess P_AC − P_DC of the active part (resolved conductors, method "
            f"{SHORT.get(ac.method, ac.method)}): one field solution per loss-map point, {how}; end windings DC."
            + (f" {cal}." if cal else "")
            + (f" Times the calibration factor k_AC,cal = {k:g} (Calibration tab)." if k != 1.0 else ""))


def efficiency_maps(lm: LossMapResult, u_dc: float, r_phase: float, field_coefficient: float, core: CoreLoss,
                    n_max: float = 10000.0, strategies=("mtpa", "me"), k_rotor: float = 1.0,
                    connection: str = "star", n_speed: int = 80, n_torque: int = 80, n_field: int | None = None,
                    n_current: int = 161, step_deg: float | None = None, magnet: MagnetLossData | None = None,
                    sleeve: SleeveLossData | None = None,
                    wedge: MagnetLossData | None = None, refine_points: bool = True,
                    generator: bool = False, ac=None, friction=None) -> dict[str, EfficiencyMap]:
    """Efficiency maps for the chosen operating ``strategies`` (see :func:`_efficiency_maps`). The maps of the last
    few calls are kept: a call with the same loss map (by content and model) and the same inputs returns a copy of
    them – identical results without computing them again. ``ac``: the AC losses of the stator winding at the points
    of ``lm`` (``torqueforge_transient.ac_multistatic.AcMapData`` of the same grid; None: DC copper losses).
    ``friction``: the mechanical losses (``femm.friction.FrictionModel``; None or off: not included) – a loss over the
    speed only, so they do not move any operating point: added to the total losses of every cell
    (:func:`add_friction`)."""
    out = _cached_maps(lm, u_dc, r_phase, field_coefficient, core, n_max, strategies, k_rotor, connection, n_speed,
                       n_torque, n_field, n_current, step_deg, magnet, sleeve, wedge, refine_points, generator, ac)
    if friction is not None and getattr(friction, "active", False) and not getattr(lm, "flux_only", False):
        for m in out.values():
            add_friction(m, friction)
    return out


def add_friction(em: EfficiencyMap, friction) -> None:
    """The mechanical losses P_fw(n) of ``friction`` in the map ``em`` (in place; once): quantity ``p_fw``, added to
    the total losses, the input power and the efficiency of every cell and envelope point (motor: P_in = T·Ω + P_loss;
    generator: P_el = T·Ω − P_loss) – as the iron losses are."""
    if getattr(em, "friction", None) is not None:
        return
    p_fw = np.asarray(friction.power(em.speed_rpm), dtype=float)
    for d, fw in ((em.data, p_fw[None, :]), (em.edge, p_fw)):
        if "p_loss" not in d:
            continue
        valid = np.isfinite(d["p_loss"])
        d["p_fw"] = np.where(valid, fw, np.nan)
        d["p_loss"] = d["p_loss"] + fw
        if em.generator:
            pm = -d["p_mech"] * 1e3
            el = pm - d["p_loss"]
            d["p_in"] = -el / 1e3
            d["eta"] = np.where(valid, np.divide(100 * el, pm, out=np.zeros_like(pm), where=valid & (pm > 0)), np.nan)
        else:
            pm = d["p_mech"] * 1e3
            d["p_in"] = (pm + d["p_loss"]) / 1e3
            d["eta"] = np.where(valid, np.divide(100 * pm, pm + d["p_loss"], out=np.zeros_like(pm),
                                                 where=valid & (pm > 0)), np.nan)
    em.friction = friction
    em.notes = [n.replace("PWM harmonics and mechanical losses", "PWM harmonics") for n in em.notes]
    note = friction.note()
    if note:
        em.notes.append(note)
    if em.generator_map is not None:
        add_friction(em.generator_map, friction)


def _cached_maps(lm, u_dc, r_phase, field_coefficient, core, n_max, strategies, k_rotor, connection, n_speed, n_torque,
                 n_field, n_current, step_deg, magnet, sleeve, wedge, refine_points, generator, ac):
    args = (u_dc, r_phase, field_coefficient, core, n_max, tuple(strategies), k_rotor, connection, n_speed, n_torque,
            n_field, n_current, step_deg, magnet, sleeve, wedge, refine_points, generator, ac)
    try:
        key = _maps_key(lm, args)
    except Exception:  # noqa: BLE001 – inputs that cannot be fingerprinted: computed every time
        key = None
    if key is not None:
        with _MAPS_LOCK:
            hit = _MAPS_CACHE.get(key)
            if hit is not None and hit[0]() is lm.model:
                _MAPS_CACHE.move_to_end(key)
                return copy.deepcopy(hit[1])
    out = _efficiency_maps(lm, u_dc, r_phase, field_coefficient, core, n_max, strategies, k_rotor, connection,
                           n_speed, n_torque, n_field, n_current, step_deg, magnet, sleeve, wedge, refine_points,
                           generator, ac)
    if key is not None:
        try:
            ref = weakref.ref(lm.model)
        except TypeError:  # (a model without weak references: kept alive by the cache)
            model = lm.model
            ref = lambda: model
        with _MAPS_LOCK:
            _MAPS_CACHE[key] = (ref, copy.deepcopy(out))
            while len(_MAPS_CACHE) > _MAPS_CACHE_SIZE:
                _MAPS_CACHE.popitem(last=False)
    return out


def _efficiency_maps(lm: LossMapResult, u_dc: float, r_phase: float, field_coefficient: float, core: CoreLoss,
                     n_max: float = 10000.0, strategies=("mtpa", "me"), k_rotor: float = 1.0,
                     connection: str = "star", n_speed: int = 80, n_torque: int = 80, n_field: int | None = None,
                     n_current: int = 161, step_deg: float | None = None, magnet: MagnetLossData | None = None,
                     sleeve: SleeveLossData | None = None,
                     wedge: MagnetLossData | None = None, refine_points: bool = True,
                     generator: bool = False, ac=None) -> dict[str, EfficiencyMap]:
    """Efficiency maps for the chosen operating ``strategies`` (keys of :data:`STRATEGIES`).

    ``generator``: the map of the generator (braking) operation. ``lm`` is then a loss map in motor form – the
    generator points mirrored at the d-axis (i_q → −i_q, ψ_q → −ψ_q, T → −T: :meth:`LossMapResult.generator_part`)
    – and the map axis is the braking torque magnitude. In this form the stator voltage is the motor one with −R
    (v_d = −R·i_d − ω·ψ_q, v_q = −R·i_q + ω·ψ_d up to the sign of v_d): the resistive drop now lowers the terminal
    voltage. The losses are the same; the efficiency is P_el / P_mech, the reported currents, angles, powers and
    the power factor are those of the generator (i_q < 0, γ > 90°, P_mech and P_el < 0).

    1. Torque envelope: the largest torque per speed within the current limit Î_max and the voltage
       limit (phase-winding peak U_dc/√3 in star, U_dc in delta; from all interpolated operating points).
    2. Torque grid 0 … T_max; for every grid torque the iso-torque operating points
       (I, γ[, i_f]) are interpolated exactly (:func:`_iso_torque_candidates`).
    3. Per speed and grid torque the feasible point with the smallest objective is chosen:
       MTPA – stator + field copper losses (PMSM: minimum current); weighted – P_stator +
       k_R·P_rotor (P_stator: stator copper + stator iron, P_rotor: field copper + rotor iron + magnets);
       maximum efficiency – all losses; constant flux – i_d = 0 (copper losses; own envelope, no field
       weakening).
    The efficiency and all loss quantities are always evaluated with all losses.
    ``magnet``: magnet-loss data (conductivity, segmentation); None or a loss map without magnets leaves them out;
    ``sleeve``: sleeve-loss data (conductivity) likewise, ``wedge``: wedge-loss data (rotor wedges).
    A flux-only loss map (``lm.flux_only``, Ultra fast) gives the MTPA map only, with the copper losses only.
    ``ac``: the AC losses of the stator winding at the points of ``lm`` (``AcMapData``, same grid): the stator copper
    loss is then the DC loss plus their AC excess P_AC − P_DC at every speed (A: ∝ n²; B: linear in the frequency
    between its columns; times its calibration factor where set) – in every objective and quantity.
    """
    if lm.current_unit != "A":
        raise ValueError("The efficiency map needs 'Turns & phase current' excitation (absolute currents).")
    if getattr(lm, "flux_only", False):  # no loss integrals: the strategies that need the losses are not offered
        strategies = ("mtpa",)
        magnet = sleeve = wedge = None
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise ValueError(f"Unknown strategy: {', '.join(sorted(unknown))}")
    p = lm.model.pole_pairs
    v_max = phase_voltage_limit(u_dc, connection)
    r_v = -r_phase if generator else r_phase  # resistance in the voltage equation (generator form: −R)
    k_u, k_i = line_voltage_factor(connection), line_current_factor(connection)
    magnet = magnet if lm.has_magnets else None
    c_pm = magnet.sigma if magnet is not None else 0.0  # P_PM = σ·f_1²·S_magnet
    sleeve = sleeve if lm.has_sleeve else None  # P_sleeve = f_1²·S_sleeve (σ included)
    wedge = wedge if lm.has_wedges and wedge is not None and wedge.sigma > 0 else None  # likewise
    # field winding: the field current is a third variable. In field weakening its optimum lies at the voltage limit
    # between the discrete levels; with too few of them the operating point jumps from level to level (steps in γ,
    # δ, i_d over the map). 81 levels with 1° angle steps resolve it (the crossings with the voltage limit are
    # interpolated exactly, so the coarser angle step costs nothing); without a field winding one level, 0.2°.
    if n_field is None:  # (the same step over a range I_f,min … I_f,max: 80 steps per I_f,max – 0 … I_f,max: 81)
        n_field = field_level_steps(lm.i_f, 80) if lm.has_field else 1
    if step_deg is None:
        step_deg = 1.0 if lm.has_field and n_field > 21 else 0.2
    levels = list(lm.fine_grids(n_current=n_current, step_deg=step_deg, n_field=n_field, magnet=magnet,
                                sleeve=sleeve, wedge=wedge, ac=ac))
    speeds = np.linspace(n_max / n_speed, n_max, n_speed)
    omegas = speeds / 60 * 2 * math.pi * p

    # 1) envelope: the largest torque among all points whose highest feasible speed reaches ω
    envelope, edge_pick, edge_lv, edge_flat = _envelope(levels, omegas, r_v, v_max)
    torques = np.linspace(0.0, envelope.max(), n_torque)
    dq_levels = list(lm.fine_grids(n_current=n_current, n_field=n_field, grid="dq", magnet=magnet, sleeve=sleeve,
                                   wedge=wedge, ac=ac))
    envelopes, edges_at = {}, {}  # strategy -> own envelope (constant flux: only i_d = 0, no field weakening)
    if "cf" in strategies:
        envelopes["cf"], *edges_at["cf"] = _envelope(dq_levels, omegas, r_v, v_max,
                                                    lambda a: _id_zero(a, lm.i_rated))

    # 2) iso-torque candidates; grouped by (grid torque, field level). From the polar grid (exact on the
    #    current circle: MTPA at full current) and from a Cartesian i_d × i_q grid (light load in field
    #    weakening: the iso-torque line runs along i_d, where the polar grid jumps in large current steps)
    c = _iso_torque_candidates(levels, torques)
    c_dq = _iso_torque_candidates(dq_levels, torques)
    c = {k: np.concatenate([c[k], c_dq[k]]) for k in c}
    # within a group ordered along the iso-torque line (by the current angle): neighbours are neighbouring points
    # of the line, between which its crossing with the voltage limit is interpolated
    order = np.lexsort((c["gamma"], c["lvl"], c["t"]))
    c = {k: v[order] for k, v in c.items()}
    c["i_f"] = np.nan_to_num(c["i_f"]) if lm.has_field else np.zeros_like(c["I"])
    n_lvl = len(levels)
    key = c["t"] * n_lvl + c["lvl"]
    starts = np.searchsorted(key, np.arange(n_torque * n_lvl))
    counts = np.diff(np.append(starts, len(key)))
    groups = np.flatnonzero(counts > 0)
    pos = np.arange(len(key))
    scale_st, scale_rot = core.stator.scale, core.rotor.scale  # stator / rotor lamination
    base = ("i_d", "i_q", "psi_d", "psi_q", "S_stator", "S_rotor", "S_magnet", "S_sleeve", "S_wedge", "i_f",
            *(("S_ac",) if ac is not None else ()))

    def p_ac_of(q: dict, f1, current):
        """AC excess of the stator winding [W] of the points ``q`` at f_1 (0 without AC losses)."""
        if ac is None:
            return np.zeros(np.shape(current))
        wts = ac.weights(f1)  # (…, M) the frequency columns at f_1
        return np.asarray(f1, float) ** 2 * np.sum(q["S_ac"] * wts, axis=-1) * ac.factor(f1, current)

    def evaluate(q: dict, w: float, f1: float) -> dict:
        """Losses, voltage and objectives of operating points ``q`` (base quantities) at ω = w."""
        f1 = np.asarray(f1, dtype=float)
        fac = np.stack([f1, f1**2, f1**1.5], axis=-1)
        r = {"I": np.hypot(q["i_d"], q["i_q"]),
             "v_d": r_v * q["i_d"] - w * q["psi_q"], "v_q": r_v * q["i_q"] + w * q["psi_d"],
             "fe_st": q["S_stator"] * scale_st * fac, "fe_rot": q["S_rotor"] * scale_rot * fac}
        r["volt"] = np.hypot(r["v_d"], r["v_q"])
        r["p_cu_ac"] = p_ac_of(q, f1, r["I"])  # AC excess of the active part (resolved conductors)
        r["p_cu"] = 1.5 * r_phase * r["I"] ** 2 + r["p_cu_ac"]  # amplitude-invariant dq: 3·I_rms²·R (+ AC)
        r["p_field"] = field_coefficient * q["i_f"] ** 2
        r["p_fe_st"], r["p_fe_rot"] = r["fe_st"].sum(axis=-1), r["fe_rot"].sum(axis=-1)
        r["p_pm"] = c_pm * f1**2 * q["S_magnet"]
        r["p_sl"] = f1**2 * q["S_sleeve"]
        r["p_wd"] = f1**2 * q["S_wedge"]
        r["p_loss"] = r["p_cu"] + r["p_field"] + r["p_fe_st"] + r["p_fe_rot"] + r["p_pm"] + r["p_sl"] + r["p_wd"]
        tie = TIE_BREAK * r["I"] ** 2  # equal objectives (e.g. R_s = 0): the smaller current
        r["J"] = {"mtpa": r["p_cu"] + r["p_field"] + tie,
                  "weighted": (r["p_cu"] + r["p_fe_st"]) + k_rotor * (r["p_field"] + r["p_fe_rot"] + r["p_pm"]
                                                                      + r["p_sl"] + r["p_wd"]) + tie,
                  "me": r["p_loss"] + tie,
                  "cf": np.where(_id_zero(q, lm.i_rated), r["p_cu"] + r["p_field"] + tie, np.inf)}
        return r

    def quantities(q: dict, r: dict, tq, w) -> dict:
        """All map quantities of operating points ``q`` with torque ``tq`` at ω = ``w``."""
        p_mech = tq * w / p  # mechanical angular speed = electrical / p
        fe = r["fe_st"] + r["fe_rot"]
        if generator:  # the generator itself: braking torque, the electrical power fed back
            return _as_generator(quantities_motor(q, r, tq, w, p_mech, fe), p_mech, r["p_loss"])
        return quantities_motor(q, r, tq, w, p_mech, fe)

    def quantities_motor(q: dict, r: dict, tq, w, p_mech, fe) -> dict:
        return {
            "eta": np.divide(100 * p_mech, p_mech + r["p_loss"], out=np.zeros_like(p_mech), where=p_mech > 0),
            "p_loss": r["p_loss"], "p_cu": r["p_cu"], "p_cu_ac": r["p_cu_ac"], "p_field": r["p_field"],
            "p_fe": r["p_fe_st"] + r["p_fe_rot"], "p_hyst": fe[:, 0], "p_eddy": fe[:, 1], "p_excess": fe[:, 2],
            "p_pm": r["p_pm"], "p_sleeve": r["p_sl"], "p_wedge": r["p_wd"],
            "p_stator": r["p_cu"] + r["p_fe_st"],
            "p_rotor": r["p_field"] + r["p_fe_rot"] + r["p_pm"] + r["p_sl"] + r["p_wd"],
            "p_mech": p_mech / 1e3, "p_in": (p_mech + r["p_loss"]) / 1e3,
            **dict(zip(HIDDEN_QUANTITIES, np.moveaxis(r["fe_st"], -1, 0), strict=True)),
            "current": r["I"], "current_rms": r["I"] / math.sqrt(2),
            "current_line": k_i * r["I"] / math.sqrt(2),
            # (undefined without a stator current, e.g. at T = 0: NaN, not the angle of rounding noise)
            "i_d": q["i_d"], "i_q": q["i_q"],
            "gamma": np.where(r["I"] > 1e-6 * lm.i_rated, np.degrees(np.arctan2(-q["i_d"], q["i_q"])), np.nan),
            # load angle: terminal voltage against the q-axis (the direction of the voltage induced by the magnets
            # / field winding); with R = 0 it is the angle of the flux vector ψ from the d-axis, atan(ψ_q/ψ_d)
            "load_angle": np.degrees(np.arctan2(-r["v_d"], r["v_q"])),
            "i_f": q["i_f"], "voltage": r["volt"], "voltage_ll": r["volt"] * k_u / math.sqrt(2),
            # undefined without a stator current or a voltage (e.g. EESM at T = 0, i_f = 0): the angles would be those
            # of rounding noise – NaN, not a cos φ
            "power_factor": np.where((r["I"] > 1e-6 * lm.i_rated) & (r["volt"] > 1e-9 * v_max),
                                     np.cos(np.arctan2(r["v_q"], r["v_d"]) - np.arctan2(q["i_q"], q["i_d"])), np.nan),
            "psi": np.hypot(q["psi_d"], q["psi_q"]),
        }

    # 3) best feasible point per (speed, torque) for every strategy: the best point on every field
    #    level, then (EESM) a continuous i_f from a parabola through the best level and its two
    #    neighbours, with the operating point blended linearly between the neighbouring levels
    data = {s: {k: np.full((n_torque, n_speed), np.nan) for k in (*EFFICIENCY_QUANTITIES, *HIDDEN_QUANTITIES)}
            for s in strategies}
    rows_all = np.arange(n_torque)
    w_cand = _omega_max(c, r_v, v_max)
    p_cu = 1.5 * r_phase * c["I"] ** 2
    tie = TIE_BREAK * c["I"] ** 2
    p_field = field_coefficient * c["i_f"] ** 2
    a_st, a_rot = c["S_stator"] * scale_st, c["S_rotor"] * scale_rot
    a_pm = c_pm * c["S_magnet"] + c["S_sleeve"] + c["S_wedge"]  # rotor eddy currents: magnets, sleeve, wedges
    cf_ok = _id_zero(c, lm.i_rated)
    neighbours = np.flatnonzero(key[:-1] == key[1:])  # a and a + 1: neighbouring points of one iso-torque line
    n_c = len(key)

    def volt(q: dict, w: float) -> np.ndarray:
        return np.hypot(r_v * q["i_d"] - w * q["psi_q"], r_v * q["i_q"] + w * q["psi_d"])

    def boundary(ok: np.ndarray, w: float) -> tuple[dict, np.ndarray]:
        """Points where the iso-torque lines cross the voltage limit at ω = w: between neighbouring candidates,
        one inside the limit and one outside, at the fraction where the voltage reaches the limit (secant,
        refined once, then a hair inside). Returns the points (base quantities and ``I``) and their group keys."""
        a = neighbours[ok[neighbours] != ok[neighbours + 1]]
        if not len(a):
            return {}, np.zeros(0, dtype=int)
        b = a + 1

        def lerp(x, fr):
            return c[x][a] + (fr[:, None] if c[x].ndim == 2 else fr) * (c[x][b] - c[x][a])

        dq = ("i_d", "i_q", "psi_d", "psi_q")
        v_a, v_b = volt({x: c[x][a] for x in dq}, w), volt({x: c[x][b] for x in dq}, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = np.clip((v_max - v_a) / (v_b - v_a), 0.0, 1.0)
            v_f = volt({x: lerp(x, fr) for x in dq}, w)  # once more on the secant through the nearer end
            near_a = fr < 0.5
            f0, v0 = np.where(near_a, 0.0, 1.0), np.where(near_a, v_a, v_b)
            fr2 = f0 + (v_max - v0) * (fr - f0) / (v_f - v0)
        fr = np.where(np.isfinite(fr2), np.clip(fr2, 0.0, 1.0), fr)
        fr = np.clip(fr + np.where(ok[a], -1e-6, 1e-6), 0.0, 1.0)  # a hair towards the end inside the limit
        q = {x: lerp(x, fr) for x in base}
        q["I"] = np.hypot(q["i_d"], q["i_q"])
        good = (volt(q, w) <= v_max * (1 + 1e-9)) & (q["I"] <= lm.i_rated * (1 + 1e-9))
        return {x: v[good] for x, v in q.items()}, key[a][good]

    def objectives(q: dict, fac: np.ndarray, f1: float) -> dict:
        pc, pf, ti = 1.5 * r_phase * q["I"] ** 2, field_coefficient * q["i_f"] ** 2, TIE_BREAK * q["I"] ** 2
        pc = pc + p_ac_of(q, f1, q["I"])
        fe_s = (q["S_stator"] * scale_st) @ fac
        fe_r = (q["S_rotor"] * scale_rot) @ fac + (c_pm * q["S_magnet"] + q["S_sleeve"] + q["S_wedge"]) * f1**2
        return {"mtpa": pc + pf + ti, "weighted": (pc + fe_s) + k_rotor * (pf + fe_r) + ti,
                "me": pc + pf + fe_s + fe_r + ti, "cf": np.where(_id_zero(q, lm.i_rated), pc + pf + ti, np.inf)}

    for j, (n, w) in enumerate(zip(speeds, omegas, strict=True)):
        f1 = n / 60 * p
        ok = w_cand >= w
        if not ok.any():
            continue
        fac = np.array([f1, f1**2, f1**1.5])
        p_fe_st, p_fe_rot = a_st @ fac, a_rot @ fac + a_pm * f1**2  # rotor: iron + magnets + sleeve
        p_cu_n = p_cu + p_ac_of(c, f1, c["I"])  # stator copper at this speed: DC + AC excess
        objective = {"mtpa": p_cu_n + p_field + tie,
                     "weighted": (p_cu_n + p_fe_st) + k_rotor * (p_field + p_fe_rot) + tie,
                     "me": p_cu_n + p_field + p_fe_st + p_fe_rot + tie,
                     "cf": np.where(cf_ok, p_cu_n + p_field + tie, np.inf)}  # i_d = 0, field current free
        bq, bkey = boundary(ok, w)  # the exact operating points on the voltage limit
        b_obj = objectives(bq, fac, f1) if len(bkey) else {}

        def pick(x, idx, bq=bq, bkey=bkey):
            """Base quantity ``x`` of candidates ``idx``: < n_c a grid candidate, else n_c + boundary point."""
            grid = c[x][np.minimum(idx, n_c - 1)]
            if not len(bkey):
                return grid
            on_limit = bq[x][np.clip(idx - n_c, 0, len(bkey) - 1)]
            use = idx >= n_c
            return np.where(use[:, None] if c[x].ndim == 2 else use, on_limit, grid)

        for strat in strategies:
            J = np.where(ok, objective[strat], np.inf)
            mins = np.minimum.reduceat(J, starts[groups])
            first = np.minimum.reduceat(np.where(J == np.repeat(mins, counts[groups]), pos, len(pos)), starts[groups])
            M = np.full(n_torque * n_lvl, np.inf)
            S = np.zeros(n_torque * n_lvl, dtype=int)
            M[groups], S[groups] = mins, np.minimum(first, len(pos) - 1)
            if len(bkey):  # a point on the voltage limit better than every grid point of its line
                jb = b_obj[strat]
                o = np.lexsort((jb, bkey))
                head = o[np.r_[True, bkey[o][1:] != bkey[o][:-1]]]
                better = jb[head] < M[bkey[head]]
                M[bkey[head][better]] = jb[head][better]
                S[bkey[head][better]] = n_c + head[better]
            M, S = M.reshape(n_torque, n_lvl), S.reshape(n_torque, n_lvl)
            k = np.argmin(M, axis=1)
            good = np.isfinite(M[rows_all, k])
            rows, k = rows_all[good], k[good]
            sel = S[rows, k]
            other, wgt = sel.copy(), np.zeros(len(rows))
            if n_lvl >= 3:
                inner = (k > 0) & (k < n_lvl - 1)
                km, kp = np.clip(k - 1, 0, n_lvl - 1), np.clip(k + 1, 0, n_lvl - 1)
                m0, mm, mp = M[rows, k], M[rows, km], M[rows, kp]
                inner &= np.isfinite(mm) & np.isfinite(mp)
                with np.errstate(invalid="ignore"):  # inf − inf at levels without a point: not inner, not used
                    curv = mm - 2 * m0 + mp
                    delta = np.divide(0.5 * (mm - mp), curv, out=np.zeros(len(rows)), where=inner & (curv > 0))
                delta = np.clip(delta, -0.5, 0.5)
                other = np.where(delta < 0, S[rows, km], np.where(delta > 0, S[rows, kp], sel))
                wgt = np.abs(delta)
            q = {b: pick(b, sel) + (wgt[:, None] if c[b].ndim == 2 else wgt) * (pick(b, other) - pick(b, sel))
                 for b in base}
            r = evaluate(q, w, f1)
            # the blend between two field levels gives a continuous field current: kept while it stays within the
            # limits and costs at most a hair more than the best single level (on the voltage limit both ends lie
            # on it, the chord between them a little inside or outside)
            worse = ((r["volt"] > v_max * (1 + 1e-6)) | (r["I"] > lm.i_rated * (1 + 1e-9))
                     | (r["J"][strat] > M[rows, k] * (1 + 2e-3) + 1e-9))
            if worse.any():  # keep the best single level where blending does not help
                q = {b: np.where(worse[:, None] if v.ndim == 2 else worse, pick(b, sel), v) for b, v in q.items()}
                r = evaluate(q, w, f1)
            for kk, val in quantities(q, r, torques[rows], w).items():
                data[strat][kk][rows, j] = val

    # 3b) continuous refinement of every cell on the smooth model of the loss map (refine.py): the discrete choice
    #     above jumps between candidates where the optimum lies between them (field levels, the voltage limit in
    #     field weakening) – noisy current angle, load angle and power factor otherwise
    if refine_points:
        from .refine import Cells, Surrogate, refine

        sur = Surrogate(lm, magnet, sleeve, wedge, ac=ac)
        tq_grid, n_grid = np.meshgrid(torques, speeds, indexing="ij")
        for strat in strategies:
            if strat == "cf":  # i_d = 0 is fixed: nothing to refine but the field current
                continue
            d = data[strat]
            cells = np.isfinite(d["eta"]) & np.isfinite(d["current"]) & (tq_grid > 1e-9)
            if not cells.any():
                continue
            tq_c, n_c_ = tq_grid[cells], n_grid[cells]
            w_c, f1_c = n_c_ / 60 * 2 * math.pi * p, n_c_ / 60 * p
            cl = Cells(sur, w_c, f1_c, tq_c, strat, r_phase, field_coefficient, scale_st, scale_rot, c_pm, k_rotor,
                       v_max, lm.i_rated, r_volt=r_v, ac=ac)
            gamma_c = d["gamma"][cells]
            if generator:  # back to the motor form of the loss map
                gamma_c = 180.0 - gamma_c
            g_r, f_r, I_r, better = refine(cl, np.radians(gamma_c), np.nan_to_num(d["i_f"][cells]),
                                           d["current"][cells])
            if not better.any():
                continue
            g_b, f_b, I_b = g_r[better], f_r[better], I_r[better]
            m = sur.eval(I_b, g_b, f_b, sur.names)
            q = {"i_d": -I_b * np.sin(g_b), "i_q": I_b * np.cos(g_b), "psi_d": m["psi_d"], "psi_q": m["psi_q"],
                 "S_stator": np.clip(np.stack([m["st0"], m["st1"], m["st2"]], -1), 0.0, None),
                 "S_rotor": np.clip(np.stack([m["ro0"], m["ro1"], m["ro2"]], -1), 0.0, None),
                 "S_magnet": np.clip(m["pm"], 0.0, None), "S_sleeve": np.clip(m["sl"], 0.0, None),
                 "S_wedge": np.clip(m["wd"], 0.0, None),
                 "i_f": f_b if lm.has_field else np.zeros(len(f_b))}
            if ac is not None:
                q["S_ac"] = np.clip(np.stack([m[nm] for nm in sur.ac_names], -1), 0.0, None)
            w_b, f1_b = w_c[better], f1_c[better]
            r_b = evaluate(q, w_b, f1_b)
            idx = tuple(a[better] for a in np.nonzero(cells))
            for kk, val in quantities(q, r_b, tq_c[better], w_b).items():
                d[kk][idx] = val

    # 4) the operating point on the envelope at every speed (one point, the same for every strategy but the
    #    constant flux, which has its own envelope): the contour plots fill the band between the highest grid
    #    torque and the envelope with it
    def edge_of(lvls, env, pick, lv_all, flat_all) -> dict:
        edge = {k: np.full(n_speed, np.nan) for k in (*EFFICIENCY_QUANTITIES, *HIDDEN_QUANTITIES)}
        ok = (pick >= 0) & (env > 0)
        if ok.any():
            lv, flat = lv_all[pick[ok]], flat_all[pick[ok]]
            size = lvls[0][1]["torque"].size
            q = {b: np.stack([np.asarray(lvls[a][1][b]).reshape(size, -1)[f].squeeze()
                              for a, f in zip(lv, flat, strict=True)])
                 for b in ("i_d", "i_q", "psi_d", "psi_q", "S_stator", "S_rotor", "S_magnet", "S_sleeve",
                           "S_wedge", *(("S_ac",) if ac is not None else ()))}
            q["i_f"] = np.nan_to_num(np.array([lvls[a][0] for a in lv]) if lm.has_field else np.zeros(len(lv)))
            w_e = omegas[ok]
            r = evaluate(q, w_e, speeds[ok] / 60 * p)
            for kk, val in quantities(q, r, env[ok], w_e).items():
                edge[kk][ok] = val
        return edge

    edge = edge_of(levels, envelope, edge_pick, edge_lv, edge_flat)
    edges = {s: edge_of(dq_levels, envelopes[s], *edges_at[s]) for s in envelopes}

    pos_note = positions_note(lm)
    notes = [
        ("Iron losses from one multistatic period per current point, scaled with speed: hysteresis ∝ n, "
         "eddy current ∝ n², excess ∝ n^1.5 (field independent of speed)."),
        ("Efficiency and losses include stator copper (DC), field copper and iron losses"
         + (" and the eddy-current losses in the " + " and the ".join(
             (["magnets"] if magnet is not None else []) + (["sleeve"] if sleeve is not None else [])
             + (["rotor wedges"] if wedge is not None else []))
            if magnet is not None or sleeve is not None or wedge is not None else "") + "; torque = air-gap torque. "
         "Not included: " + ("" if magnet is not None else "eddy-current losses in the magnets, ")
         + ("" if ac is not None else "AC copper losses (skin and proximity effect), ")
         + "PWM harmonics and mechanical losses – the efficiency is overestimated, most at high speed."),
        *([ac_note(ac)] if ac is not None else []),
        *([magnet_note(magnet, lm.model)] if magnet is not None else []),
        *([(f"Sleeve eddy-current losses ∝ n² ({sleeve.label}, σ = {sleeve.conductivity_ms_m:g} MS/m; resistance "
            "limited, closed ring with end correction).")] if sleeve is not None else []),
        *([wedge_note(wedge, lm.model)] if wedge is not None else []),
        (f"Operating points on the exact grid torques (iso-torque interpolation on a polar and a Cartesian "
         f"i_d × i_q grid), current angle γ = {lm.gammas.min():g} … {lm.gammas.max():g}°."),
        LIMIT_NOTE,
        *([pos_note] if not pos_note.startswith("Warning: ") else []),
        _alpha_note(lm.alpha),
        *excess_warnings(core),
    ]
    if getattr(lm, "flux_only", False):  # Ultra fast: no losses but copper
        notes = [
            ("Ultra fast (flux only): torque and flux linkages at one rotor position per current point – no iron, "
             "magnet, sleeve or wedge losses, so the strategy is MTPA (minimum copper losses) only. Efficiency and "
             "losses count the copper losses only (stator DC and field winding): η is overestimated, most at high "
             "speed and light load. The torque is that of the one position (no ripple). For the losses and the other "
             "strategies use Fast, Medium or Accurate."),
            (f"Operating points on the exact grid torques (iso-torque interpolation on a polar and a Cartesian "
             f"i_d × i_q grid), current angle γ = {lm.gammas.min():g} … {lm.gammas.max():g}°."),
            LIMIT_NOTE.replace("period-mean air-gap torque", "air-gap torque"),
        ]
    elif pos_note.startswith("Warning: "):  # too few positions for the slot harmonics: first
        notes.insert(0, pos_note)
    over = overshoot_note(lm, float(envelope.max()))
    if over:
        notes.insert(0, over)
    if generator:
        notes.insert(0, "Generator operation (braking torque): η = P_el / P_mech; the resistive drop lowers the "
                        "terminal voltage, so the envelope lies above the motor one in field weakening.")
    if r_phase == 0:
        notes.append("Phase resistance R_s = 0: copper losses neglected.")
    reach = speeds[envelope > 0]
    if len(reach) and reach.max() < 0.5 * n_max:
        notes.insert(0, f"Voltage limit: torque only up to {reach.max():.0f} rpm ({voltage_limit_label(connection)} = {v_max:.0f} V). "
                        "Fewer turns per coil (double rotor: both windings in series) or a higher U_dc extend "
                        "the speed range.")
    out = {}
    for strat in strategies:
        extra = {"mtpa": "Strategy: minimum copper losses" + (" (stator + field)" if lm.has_field else
                                                             " (= minimum current)"),
                 "weighted": f"Strategy: minimum P_stator + {k_rotor:g}·P_rotor",
                 "me": "Strategy: minimum total losses",
                 "cf": "Strategy: constant flux, i_d = 0 (no field weakening)"
                       + (" – field current for minimum copper losses" if lm.has_field else "")}[strat]
        out[strat] = EfficiencyMap(speed_rpm=speeds, torque=torques, data=data[strat],
                                   envelope=envelopes.get(strat, envelope),
                                   v_max=v_max, i_max=lm.i_rated, r_phase=r_phase,
                                   field_coefficient=field_coefficient, field_unit=lm.field_unit,
                                   has_field=lm.has_field, notes=[extra, *notes], material=core, magnet=magnet,
                                   sleeve=sleeve, wedge=wedge,
                                   strategy=strat, k_rotor=k_rotor, edge=edges.get(strat, edge),
                                   connection=connection, generator=generator)
    return out


LIMIT_NOTE = ("Torque limit of this map: the largest period-mean air-gap torque of the loss-map points within Î_max and the "
              "voltage limit – the reference for the maximum torque; the drive-cycle losses use it. The torque–speed "
              "estimate (Analyses) rests on fewer data (one rotor position; fast method: the current angle at Î_max only, "
              "partial load interpolated) and can differ by a few %.")


def limit_comparison_note(em: EfficiencyMap, speed_rpm, torque, tol: float = 0.02) -> str:
    """The deviation of a torque–speed curve (``speed_rpm``, ``torque``: e.g. ``TorqueSpeedResult``) from the torque
    limit of the efficiency map ``em`` over their common speed range (both > 0): a note naming the largest one and
    which curve is the reference when it exceeds ``tol`` (relative), "" otherwise."""
    s, t = np.asarray(speed_rpm, dtype=float), np.asarray(torque, dtype=float)
    ok = np.isfinite(s) & np.isfinite(t) & (t > 0)
    if not ok.any():
        return ""
    s, t = s[ok], t[ok]
    env = np.interp(s, em.speed_rpm, em.envelope, left=np.nan, right=np.nan)
    both = np.isfinite(env) & (env > 1e-9) & (s >= em.speed_rpm[0])
    if not both.any():
        return ""
    rel = (t[both] - env[both]) / env[both]
    k = int(np.argmax(np.abs(rel)))
    if abs(rel[k]) <= tol:
        return ""
    over = "" if not any(n.startswith("The maximum torque") for n in em.notes) else (
        " Here the map's limit itself rests on the spline between coarse grid points (see its note): refine the loss "
        "map to confirm it.")
    return (f"The torque–speed estimate differs from the torque limit of the efficiency map by up to "
            f"{100 * rel[k]:+.1f} % (at {s[both][k]:.0f} rpm: {t[both][k]:.1f} Nm against {env[both][k]:.1f} Nm). The "
            "efficiency map is the reference (period-mean air-gap torque of the solved loss-map points within Î_max and "
            "the voltage limit; the drive-cycle losses use it); the estimate rests on fewer data (one rotor position; "
            f"fast method: the current angle at Î_max only, partial load interpolated).{over}")


def overshoot_note(lm: LossMapResult, t_max: float) -> str:
    """Note when the maximum torque of the map lies more than 1 % above every solved point of the loss map within the
    current limit: the MTPA point can lie between the grid angles, but on a coarse grid the bicubic splines between
    the points also overshoot – the envelope then rests on the interpolation ("" otherwise)."""
    inside = lm.currents <= lm.i_rated * (1 + 1e-9)
    t = np.asarray(lm.torque)[:, inside, :]
    if not t.size or not np.isfinite(t).any():
        return ""
    best = float(np.nanmax(t))
    if best <= 0 or t_max <= 1.01 * best:
        return ""
    return (f"The maximum torque {t_max:.4g} Nm lies {100 * (t_max / best - 1):.1f} % above the best solved point of "
            f"the loss map ({best:.4g} Nm): between the grid points of the coarse grid ({lm.label}) the envelope rests "
            "on the spline interpolation, which can overshoot – refine the loss map (more current levels and angles) "
            "to confirm it.")


def positions_note(lm: LossMapResult) -> str:
    """The rotor positions per period of the loss map against the slot harmonics (orders Q/p·k in the rotor frame):
    a warning below 4 positions per slot pitch – the slot harmonics then fold onto lower orders and the magnet and
    rotor-iron losses come out far too small (∝ order²)."""
    q, p = int(getattr(lm.model, "slots", 0) or 0), max(int(lm.model.pole_pairs), 1)
    n = int(lm.positions)
    if q <= 0:
        return f"{n} rotor positions per electrical period."
    per_pitch = n * p / q
    text = f"{n} rotor positions per electrical period = {per_pitch:.3g} per slot pitch (Q/p = {q / p:g})"
    if per_pitch < 4 - 1e-9:
        need = -(-4 * q // p)
        return (f"Warning: {text}: the slot harmonics (order {q / p:g} in the rotor frame) are not resolved – they fold onto "
                "lower orders, the magnet and rotor-iron losses come out far too small (aliasing). At least "
                f"{need + need % 2} positions (4 per slot pitch) needed – use the preset Medium or Accurate (or "
                "raise them under Custom).")
    if per_pitch < 8 - 1e-9:
        return (f"{text}: the first slot harmonic is resolved; 8 per slot pitch (Accurate) also resolve the second – "
                "the magnet losses may still be a few % low.")
    return f"{text}."


def magnet_note(data: MagnetLossData, model) -> str:
    """How the magnet losses of the efficiency map are modelled."""
    from .magnet_losses import segment_length_mm

    return (f"Magnet eddy-current losses ∝ n² (resistance limited, field reaction neglected): σ = "
            f"{data.conductivity_ms_m:g} MS/m, {data.nc} segment(s) across the width × {data.segments_axial} along "
            f"the stack (segment length {segment_length_mm(model, data):.1f} mm, end correction k_ax).")


def efficiency_map(lm: LossMapResult, u_dc: float, r_phase: float, field_coefficient: float, core: CoreLoss,
                   n_max: float = 10000.0, n_speed: int = 80, n_torque: int = 80,
                   n_field: int | None = None) -> EfficiencyMap:
    """Maximum-efficiency map (see :func:`efficiency_maps`)."""
    return efficiency_maps(lm, u_dc, r_phase, field_coefficient, core, n_max, ("me",),
                           n_speed=n_speed, n_torque=n_torque, n_field=n_field)["me"]


def region_breakdown(lm: LossMapResult, speed_rpm: float, core: CoreLoss,
                     fi: int = -1, ci: int = -1, gi: int = 0) -> dict[str, dict[str, float]]:
    """Iron losses [W] of one grid point split by region and component (for reports)."""
    p = lm.iron_losses(speed_rpm, core)[fi, ci, gi]
    return {r: dict(zip(LOSS_COMPONENTS, map(float, p[k]), strict=True)) for k, r in enumerate(LOSS_REGIONS)}
