"""Thermal analyses on the machine network (:mod:`.builder`) with the losses of the electromagnetic results:

* operating point: steady temperatures of every node, the hot spots of the cross-section (FE unit fields);
* S1 continuous torque: per speed the highest torque whose steady temperatures stay within every limit;
* peak torque duration: the time to the first limit at torques above S1, from cold and from hot (S1 steady state);
* load profile: the transient along the samples (exact step per sample), with the magnet temperature against its
  limit and, with the critical current of the demagnetisation analysis, the demagnetisation reserve over time.

Coupling ("th_coupling"): ``standard`` – the copper losses follow the winding temperature (R(T), exact at the
operating current), the magnets stay at the temperature of the electromagnetic results (one way); ``one_way`` –
every loss as computed; ``full`` – also the losses (and the current) at the magnet temperature: the loss maps at
T_mag and T_mag ± ΔT, interpolated piecewise linearly at the mean magnet temperature of the network
(:class:`MagnetCoupling`; until the extra maps are computed it behaves as ``standard``, with a note).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .builder import build

# the limits checked: node group -> setup attribute / input of the limit
WINDING_GROUPS = ("winding", "end winding")
FIELD_GROUPS = ("field", "field end winding")
MAGNET_GROUPS = ("magnets",)
# end windings (node prefix, group) and the region whose slot exits feed them
END_WINDINGS = (("end_winding", "end winding", "winding"), ("field_end", "field end winding", "field"))


def end_winding_apex(temps: dict) -> dict:
    """Hottest point of every end winding [°C] by group (``"end winding"`` / ``"field end winding"``): a bundle with
    uniform heat between two slot exits has a parabolic profile whose apex lies 1.5·(mean − exit) above the exits;
    the network's T element gives the exact mean of that bundle (with cooling over its surface the profile is
    flatter – the estimate stays on the safe side). An end winding colder than its exits (oil spray): the exits."""
    out = {}
    for prefix, group, region in END_WINDINGS:
        for side in ("DE", "NDE"):
            n, e = f"{prefix}.{side}", f"{region}.{side}"
            if n in temps and e in temps:
                apex = temps[e] + 1.5 * max(temps[n] - temps[e], 0.0)
                out[group] = max(out.get(group, -1e9), apex)
    return out


@dataclass
class OperatingTemps:
    speed_rpm: float
    torque: float
    losses: dict
    temps: dict  # node -> °C
    groups: dict  # node -> group
    info: dict
    hotspots: dict = field(default_factory=dict)  # region -> max over the section (FE); end-winding group -> apex [°C]
    section_temps: np.ndarray | None = None  # nodal temperatures of the FE section in the hottest slice
    slice_hot: int = 0
    slice_temps: np.ndarray | None = None  # (slices, N) nodal temperatures of the FE section in every slice

    def group_max(self, groups) -> float:
        vals = [t for n, t in self.temps.items() if self.groups.get(n) in groups]
        return max(vals) if vals else float("nan")

    def group_mean(self, groups) -> float:
        vals = [t for n, t in self.temps.items() if self.groups.get(n) in groups]
        return float(np.mean(vals)) if vals else float("nan")


@dataclass
class ThermalResult:
    model: str  # "hybrid (FE cross-section)" / "network (analytic cross-section)"
    coupling: str
    limits: dict  # "winding" / "field" / "magnets" -> °C
    point: OperatingTemps | None = None
    s1: dict | None = None  # {"speed", "torque", "envelope", "limit", "temps": {name: array}}
    peak: dict | None = None  # {"speed", "torque", "t_cold", "t_hot", "limit_cold", "limit_hot", "s1"}
    cycle: dict | None = None  # {"time", "temps": {name: array}, "limit", "reserve", "magnet", ...}
    notes: list = field(default_factory=list)
    section: object = None  # SectionModel (FE) or None
    setup: object = None
    solver: object = None  # the network solver (views of the network, re-evaluations)
    runaway: str = ""  # why the operating point has no steady temperatures (``point`` is None then), "" it has them


# ---------------------------------------------------------------------------------------------------- losses
def teeth_share(single_losses=None, ts=None) -> tuple[float, str]:
    """Share of the stator iron losses in the teeth: from the single operating point (its iron-loss regions) when it
    is there, else from the areas with a 1.4 times higher loss density in the teeth (an approximation)."""
    try:
        reg = getattr(single_losses, "regions", None) or single_losses.iron.regions
        t, y = float(reg["Stator teeth"]), float(reg["Stator yoke"])
        if t + y > 0:
            return t / (t + y), ""
    except (AttributeError, KeyError, TypeError):
        pass
    if ts is not None:
        at, ay = ts.areas.get("stator_teeth", 0.0), ts.areas.get("stator_yoke", 0.0)
        if at + ay > 0:
            return 1.4 * at / (1.4 * at + ay), ("Stator iron losses: split into teeth and yoke by the areas (loss "
                                                "density 1.4 times higher in the teeth) – an approximation; the "
                                                "single operating point gives the split of the field solution.")
    return 0.6, ""


class MapLosses:
    """Loss components of the thermal network from an efficiency map at (speed, torque)."""

    KEYS = ("p_cu", "p_field", "p_stator", "p_rotor", "p_pm", "p_sleeve", "p_wedge", "p_loss")

    def __init__(self, em, share_teeth: float):
        from ..loadprofile import _MapInterp

        self.em = em
        self.mi = _MapInterp(em)
        self.share = share_teeth
        # the AC excess within p_cu (efficiency map with AC winding losses): the active part's, for its distribution
        self.keys = self.KEYS + (("p_cu_ac",) if "p_cu_ac" in (getattr(em, "data", None) or {}) else ())

    def envelope(self, n) -> np.ndarray:
        return self.mi.envelope(np.atleast_1d(np.asarray(n, float)))

    def __call__(self, n, tq) -> list[dict]:
        n, tq = np.atleast_1d(np.asarray(n, float)), np.atleast_1d(np.asarray(tq, float))
        v = self.mi.values(self.keys, n, np.abs(tq))
        out = []
        for i in range(len(n)):
            g = {k: float(np.nan_to_num(v[k][i])) for k in self.keys}
            fe_st = max(g["p_stator"] - g["p_cu"], 0.0)
            fe_rot = max(g["p_rotor"] - g["p_field"] - g["p_pm"] - g["p_sleeve"] - g["p_wedge"], 0.0)
            ok = bool(np.isfinite(v["p_loss"][i]))
            out.append({"p_cu": g["p_cu"], "p_field": g["p_field"], "p_fe_teeth": self.share * fe_st,
                        "p_fe_yoke": (1 - self.share) * fe_st, "p_fe_rot": fe_rot, "p_pm": g["p_pm"],
                        "p_sleeve": g["p_sleeve"], "p_wedge": g["p_wedge"], "p_cu_ac": g.get("p_cu_ac", 0.0),
                        "ok": ok})
        return out

    def current(self, n, tq) -> np.ndarray:
        """Phase current Î [A] at (speed, torque) (NaN outside the map or without the quantity)."""
        n, tq = np.atleast_1d(np.asarray(n, float)), np.atleast_1d(np.asarray(tq, float))
        try:
            return np.asarray(self.mi.values(("current",), n, np.abs(tq))["current"], float)
        except (KeyError, TypeError, ValueError):
            return np.full(len(n), np.nan)


COUPLED_KEYS = ("p_cu", "p_field", "p_fe_teeth", "p_fe_yoke", "p_fe_rot", "p_pm", "p_sleeve", "p_wedge")


def _lin(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Piecewise linear through (xs, ys) (ascending, ≥ 2 points), extrapolated linearly by the end segments."""
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        i = int(np.searchsorted(xs, x)) - 1
    return float(ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]))


class MagnetCoupling:
    """Coupling both ways: the losses and the phase current at the magnet temperature. The loss maps are solved at
    T_mag (the Operating Point tab) and T_mag ± ΔT; at (speed, torque) every loss component of the three efficiency
    maps is interpolated piecewise linearly in the magnet temperature (linear extrapolation beyond, reported) and
    the change against T_mag is added to the losses of the operating point – exact at the three temperatures for
    losses taken from the map itself (S1, peak duration)."""

    def __init__(self, maps: dict, t_ref: float):
        self.temps = np.array(sorted(float(t) for t in maps))
        self.maps = [maps[t] for t in sorted(maps)]
        self.t_ref = float(t_ref)
        self.i_ref = int(np.argmin(np.abs(self.temps - self.t_ref)))
        self.t_range = [math.inf, -math.inf]  # the magnet temperatures of the solved states (steady, transient)
        self.gaps = 0  # operating points without a value at one of the temperatures (beyond its envelope)
        self.clipped = 0  # states beyond one temperature step outside the maps (losses held there)
        self._memo: dict = {}
        # linear extrapolation reaches one temperature step beyond the maps, no further
        step_lo = self.temps[1] - self.temps[0] if len(self.temps) > 1 else 0.0
        step_hi = self.temps[-1] - self.temps[-2] if len(self.temps) > 1 else 0.0
        self.t_lo, self.t_hi = float(self.temps[0] - step_lo), float(self.temps[-1] + step_hi)

    def seen(self, t_mag: float) -> None:
        """A solved state at the magnet temperature ``t_mag`` (for the notes)."""
        if np.isfinite(t_mag):
            self.t_range = [min(self.t_range[0], t_mag), max(self.t_range[1], t_mag)]
            if not self.t_lo <= t_mag <= self.t_hi:
                self.clipped += 1

    def envelope(self, n) -> np.ndarray:
        """The torque envelope valid at every magnet temperature of the maps (the lowest of them)."""
        envs = [np.nan_to_num(m.envelope(n)) for m in self.maps]
        return np.min(envs, axis=0)

    def _values(self, n: float, tq: float) -> list[dict]:
        key = (round(float(n), 6), round(float(tq), 6))
        if key not in self._memo:
            if len(self._memo) > 20000:
                self._memo.clear()
            rows = []
            for m in self.maps:
                v = m(n, tq)[0]
                v["current"] = float(m.current(n, tq)[0])
                rows.append(v)
            self._memo[key] = rows
        return self._memo[key]

    def delta(self, n: float, tq: float, t_mag: float) -> dict:
        """Change of every loss component and of the current [W, A] from T_mag (the reference) to ``t_mag``."""
        rows = self._values(n, tq)
        ok = np.array([bool(r.get("ok")) for r in rows])
        out = dict.fromkeys(COUPLED_KEYS + ("current",), 0.0)
        if not ok[self.i_ref] or ok.sum() < 2:
            if ok[self.i_ref]:
                self.gaps += 1
            return out
        if ok.sum() < len(ok):
            self.gaps += 1
        xs = self.temps[ok]
        t_mag = min(max(float(t_mag), self.t_lo), self.t_hi)
        for k in out:
            ys = np.array([float(r.get(k, 0.0)) for r in rows])[ok]
            if not np.isfinite(ys).all():
                continue
            out[k] = _lin(float(t_mag), xs, ys) - float(rows[self.i_ref].get(k, 0.0))
        return out

    def apply(self, base: dict, n: float, tq: float, t_mag: float) -> dict:
        """``base`` (losses at T_mag of the inputs) at the magnet temperature ``t_mag``."""
        d = self.delta(n, tq, t_mag)
        out = dict(base)
        for k in COUPLED_KEYS:
            out[k] = max(float(base.get(k, 0.0)) + d[k], 0.0)
        return out

    def notes(self) -> list[str]:
        out = []
        lo, hi = self.t_range
        if np.isfinite(lo) and (lo < self.temps[0] - 0.5 or hi > self.temps[-1] + 0.5):
            out.append(f"Coupling both ways: magnet temperatures {lo:.0f} … {hi:.0f} °C, beyond the loss maps at "
                       f"{', '.join(f'{t:g}' for t in self.temps)} °C – extrapolated linearly"
                       + (f", held at {self.t_lo:g} … {self.t_hi:g} °C (one step beyond)" if self.clipped else "")
                       + " (raise ΔT or move the magnet temperature of the Operating Point tab).")
        if self.gaps:
            out.append("Coupling both ways: some operating points lie beyond the envelope of a map at another magnet "
                       "temperature – there the maps that reach them are used.")
        return out


def losses_of_point(single, cu: dict, share: float) -> dict:
    """Loss components of the single operating point (``core.losses_of`` result)."""
    g = lambda name, d=0.0: float(getattr(single, name, d) or 0.0)
    out = {"p_cu": 0.0, "p_field": 0.0, "p_fe_teeth": 0.0, "p_fe_yoke": 0.0, "p_fe_rot": 0.0, "p_pm": 0.0,
           "p_sleeve": 0.0, "p_wedge": 0.0}
    if single is None:
        return out
    try:
        reg = getattr(single, "regions", None) or single.iron.regions
        out["p_fe_teeth"], out["p_fe_yoke"] = float(reg["Stator teeth"]), float(reg["Stator yoke"])
        out["p_fe_rot"] = float(reg.get("Rotor", 0.0))
    except (AttributeError, KeyError, TypeError):
        pass
    out["p_cu"] = g("copper_stator")
    out["p_cu_ac"] = g("copper_ac")  # (the AC excess within p_cu: active part)
    out["p_field"] = g("copper_rotor")
    for key, attr in (("p_pm", "magnets"), ("p_sleeve", "sleeve"), ("p_wedge", "wedges")):
        r = getattr(single, attr, None)
        out[key] = float(getattr(r, "total", r) or 0.0) if not isinstance(r, (int, float)) else float(r)
    return out


# ---------------------------------------------------------------------------------------------------- solving
T_CEILING = 1000.0  # [°C] a machine heating up beyond it has no steady state (copper melts at 1085 °C)


class Solver:
    """Builds and solves the machine network for a setup and a cross-section (FE or analytic)."""

    def __init__(self, ts, sec, blocks=None):
        self.ts, self.sec, self.blocks = ts, sec, blocks
        self.coupling = ts.ana.get("th_coupling", "standard")
        self.mag: MagnetCoupling | None = None  # coupling both ways (set with the extra loss maps)
        # share of the AC excess of every conductor class of the meshed slots (ac_share.excess_shares), None: uniform
        self.cu_excess: np.ndarray | None = None
        self.limits = {"winding": float(ts.cool["th_lim_winding"]), "field": float(ts.cool["th_lim_field"]),
                       "magnets": float(ts.magnet_limit)}

    def network(self, speed, losses, temps=None):
        # the temperatures set the heat-transfer coefficients only: none from a runaway, none beyond their correlations
        if temps is not None:
            temps = None if self.runaway(temps) else {k: min(v, 2.0 * T_CEILING) for k, v in temps.items()}
        return build(self.ts, self.sec, self.blocks, speed, losses, temps,
                     coupling="one_way" if self.coupling == "one_way" else "standard", cu_excess=self.cu_excess)

    def steady(self, speed: float, losses: dict, temps: dict | None = None, enough=None):
        """Steady temperatures ``(net, temps, info)``: fixed-point iteration of the temperature-dependent heat transfer
        to 0.02 K. Where it does not settle quickly (natural cooling with high losses: it overshoots, or its linear
        solution has no steady state although the hotter surfaces would find one), the machine is heated up from cold
        instead (:meth:`_heat_up`) – NaN temperatures if it never settles (:meth:`runaway`). ``enough(temps, groups)``:
        ends the heating up early, for a caller that only asks whether a limit is exceeded."""
        t = None if temps is None or self.runaway(temps) else temps
        last = np.inf
        for _ in range(12):
            net, info = self.network(speed, losses, t)
            t_new = net.steady()
            if self.runaway(t_new):
                break
            change = np.inf if t is None else max(abs(t_new[k] - t.get(k, t_new[k])) for k in net.names)
            t = t_new
            if change < 0.02:
                return net, t, info
            if change > 0.7 * last:  # (slow or oscillating)
                break
            last = change
        return self._heat_up(speed, losses, enough)

    def _heat_up(self, speed: float, losses: dict, enough=None):
        """The steady state the machine reaches from cold at constant losses: steps in time (each exact at the heat
        transfer of its start) that grow as the temperatures settle, at most 25 K each on the way up. The temperatures
        of the heat transfer follow by halves, which damps the overshoot of long steps."""
        t = initial_state(self, self.network(speed, losses)[0], float(self.ts.ana.get("th_t0", 40.0)))
        t_h, h = t, 60.0
        for _ in range(400):
            net, info = self.network(speed, losses, t_h)
            with np.errstate(all="ignore"):
                t_new = net.step(t, h)
            change = max(abs(t_new[k] - t[k]) for k in net.names)
            if not change <= 25.0 and h > 1.0:  # (also NaN)
                h *= 0.4
                continue
            if not np.isfinite(change) or max(t_new.values()) > T_CEILING:
                break
            t, t_h = t_new, {k: 0.5 * (t_h.get(k, v) + v) for k, v in t_new.items()}
            if enough is not None and enough(t, net.groups):
                return net, t, info
            if change < 0.01 and h > 1e5 and max(abs(t[k] - t_h[k]) for k in net.names) < 0.01:
                return net, t, info
            if change < 12.0:
                h = min(1.6 * h, 1e6)
        return net, dict.fromkeys((*net.names, *net.fixed_names), float("nan")), info

    def time_to_limit(self, speed: float, losses: dict, t_max: float = 1e6) -> tuple[float, str]:
        """Heated up from cold (the initial temperature of the Thermal card) at constant losses: the time [s] until the
        first part reaches its limit (interpolated in steps of at most 5 %) and which one; ``(inf, "")`` never."""
        net, _ = self.network(speed, losses)
        t, now, h = initial_state(self, net, float(self.ts.ana.get("th_t0", 40.0))), 0.0, 1.0
        m = self.margins(t, net.groups)
        while now < t_max and m:
            net, _ = self.network(speed, losses, t)
            t = net.step(t, h)
            m_new = self.margins(t, net.groups)
            key = min(m_new, key=m_new.get)
            if m_new[key] <= 0:
                a = m.get(key, 0.0)
                return now + h * (max(a, 0.0) / (a - m_new[key]) if a > m_new[key] else 0.0), key
            m, now = m_new, now + h
            h = max(1.0, 0.05 * now)
        return float("inf"), ""

    @staticmethod
    def magnet_temp(temps: dict, groups: dict) -> float | None:
        """Mean temperature of the magnets [°C] (all slices; None without magnets)."""
        vals = [t for n, t in temps.items() if groups.get(n) in MAGNET_GROUPS]
        return float(np.mean(vals)) if vals else None

    def coupled(self, base: dict, n: float, tq: float | None, temps: dict | None, groups: dict | None) -> dict:
        """The losses at the magnet temperature of ``temps`` (coupling both ways), else ``base``."""
        if self.mag is None or tq is None or temps is None or groups is None:
            return base
        t_m = self.magnet_temp(temps, groups)
        if t_m is None or self.runaway(temps):
            return base
        self.mag.seen(t_m)
        return self.mag.apply(base, n, tq, t_m)

    def steady_at(self, speed: float, base: dict, torque: float | None, temps: dict | None = None, enough=None):
        """Steady state with the losses at the magnet temperature (coupling both ways: fixed-point iteration of the
        magnet temperature, to 0.1 K); else :meth:`steady`. Returns ``(net, temps, info, losses)``."""
        if self.mag is None or torque is None:
            return (*self.steady(speed, base, temps, enough), base)
        t_m = self.mag.t_ref
        if temps is not None and getattr(self, "_groups", None) and not self.runaway(temps):
            t_m = min(max(self.magnet_temp(temps, self._groups) or t_m, self.mag.t_lo), self.mag.t_hi)
        t, loss = temps, base
        for _ in range(12):
            loss = self.mag.apply(base, speed, torque, t_m)
            net, t, info = self.steady(speed, loss, t)
            self._groups = net.groups
            t_new = self.magnet_temp(t, net.groups)
            if self.runaway(t) or t_new is None:
                break
            done = abs(t_new - t_m) < 0.1
            t_m = t_new
            if done:
                break
        info = dict(info) | {"magnet_temperature_of_losses": t_m}
        return net, t, info, loss

    def runaway(self, temps: dict, net=None) -> bool:
        """No steady state: the copper losses grow faster with the temperature (P·α) than the cooling takes them
        away – the linear solution has temperatures below the coldest boundary (or none at all)."""
        vals = np.fromiter(temps.values(), float)
        if not np.isfinite(vals).all():
            return True
        t_min = min(float(self.ts.cool["th_ambient"]), float(self.ts.cool["th_j_inlet"]),
                    float(self.ts.cool["th_oil_inlet"]), float(self.ts.cool["th_s_inlet"]),
                    float(self.ts.ana.get("th_t0", 40.0)))
        return bool(vals.min() < t_min - 1.0)

    def margins(self, temps: dict, groups: dict) -> dict:
        """Limit − maximum temperature of every limited part [K] (positive: within); −10⁹ for a thermal runaway."""
        if self.runaway(temps):
            return {"winding": -1e9}
        out = {}
        apex = end_winding_apex(temps)
        for key, grp in (("winding", WINDING_GROUPS), ("field", FIELD_GROUPS), ("magnets", MAGNET_GROUPS)):
            vals = [t for n, t in temps.items() if groups.get(n) in grp] + [v for g, v in apex.items() if g in grp]
            if vals:
                out[key] = self.limits[key] - max(vals) - self.hotspot_excess(key, temps)
        return out

    def hotspot_excess(self, key: str, temps: dict) -> float:
        """How much hotter the hottest point of a region is than its mean (FE section, at these temperatures)."""
        return 0.0  # set per point by :func:`hotspots` (the transients use the region means)

    def point(self, speed: float, losses: dict, torque: float | None = None) -> OperatingTemps:
        net, t, info, losses = self.steady_at(speed, losses, torque)
        if self.mag is not None and not self.runaway(t) and "magnet_temperature_of_losses" in info:
            self.mag.seen(info["magnet_temperature_of_losses"])  # (a result: counts for the notes)
        op = OperatingTemps(speed, float("nan") if torque is None else torque, losses, t, dict(net.groups), info)
        if self.runaway(t):
            return op
        hotspots(self, op, net)
        op.hotspots.update(end_winding_apex(t))
        return op


def hotspots(solver: Solver, op: OperatingTemps, net) -> None:
    """Hot spots of the regions in the cross-section from the FE unit fields: per slice the nodal temperatures from
    the region heat (q per metre) and the port temperatures; the slice with the hottest winding."""
    sec = solver.sec
    if sec is None or not getattr(sec, "U", np.zeros(0)).size:
        return
    n_sl = op.info["slices"]
    ls = solver.ts.L / n_sl
    best, best_t = None, -1e9
    temps = op.temps
    mats = {}
    g = np.asarray(sec.G, float)
    n_r = len(sec.regions)
    for s in range(n_sl):
        # the heat every region gives into the cross-section per metre in this slice: what the network's
        # cross-section block takes at the solved temperatures (G·T) – its own losses plus what reaches it axially
        # (e.g. from a hotter end winding); the field then has exactly the region means of the network
        x = np.array([temps[f"{r}.{s}"] for r in sec.regions] + [temps[f"{p}.{s}"] for p in sec.ports])
        q = dict(zip(sec.regions, g[:n_r] @ x, strict=True))
        tp = {p: temps[f"{p}.{s}"] for p in sec.ports}
        field_t = sec.temperatures(q, tp)
        pat = op.info.get("cu_pattern")
        if pat is not None:  # the AC excess among the conductors: its redistribution field
            k = 1.0 if pat["one_way"] else 1.0 + pat["alpha"] * (temps[f"winding.{s}"] - pat["t_ref"])
            field_t = field_t + np.asarray(sec.patterns["V"], float) @ (pat["moved"] * k / ls)
        mats[s] = field_t
        ref = "winding" if "winding" in sec.regions else sec.regions[0]
        hot = sec.region_max(field_t, ref)
        if hot > best_t:
            best, best_t = s, hot
    op.slice_hot = best
    op.section_temps = mats[best]
    op.slice_temps = np.array([mats[s] for s in range(n_sl)])
    op.hotspots = {r: sec.region_max(mats[best], r) for r in sec.regions}


# ---------------------------------------------------------------------------------------------------- S1
def s1_curve(solver: Solver, maps: MapLosses, n_speeds: int = 24) -> dict:
    """Per speed the highest torque (≤ the envelope) whose steady temperatures keep every limit (bisection)."""
    em = maps.em
    n_top = float(em.speed_rpm[-1])
    speeds = np.linspace(n_top / n_speeds, n_top, n_speeds)
    env = np.nan_to_num(maps.envelope(speeds))
    if solver.mag is not None:  # coupling both ways: valid at every magnet temperature of the maps
        env = np.minimum(env, solver.mag.envelope(speeds))
    torque = np.zeros(n_speeds)
    limit = [""] * n_speeds
    t_w, t_m = np.full(n_speeds, np.nan), np.full(n_speeds, np.nan)
    temps = None
    hs = _hotspot_factor(solver)

    def far_beyond(t, groups):  # heated up well beyond a limit: it will not get cooler again
        return min(solver.margins(t, groups).values(), default=1e9) < -30.0

    for i, n in enumerate(speeds):
        def margin(tq):
            nonlocal temps
            loss = maps(n, tq)[0]
            net, t, _, _ = solver.steady_at(n, loss, tq, temps, enough=far_beyond)
            if not solver.runaway(t):
                temps = t  # (start of the next iteration)
            m = _margins_hot(solver, t, net.groups, hs)
            return min(m.values()) if m else 1e9, min(m, key=m.get) if m else "", t, net.groups

        top = env[i]
        if top <= 0:
            continue
        m_top, lim_top, t_top, grp = margin(top)
        if m_top >= 0:
            torque[i], limit[i] = top, "envelope"
            if solver.mag is not None and not solver.runaway(t_top):
                solver.mag.seen(solver.magnet_temp(t_top, grp) or solver.mag.t_ref)
            t_w[i] = max(v for k, v in t_top.items() if grp.get(k) in WINDING_GROUPS)
            t_m[i] = max((v for k, v in t_top.items() if grp.get(k) in MAGNET_GROUPS), default=np.nan)
            continue
        m0, lim0, _, _ = margin(0.0)
        if m0 < 0:
            limit[i] = lim0 + " (already at no load)"
            continue
        lo, hi = 0.0, top
        lim = lim_top
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            m_mid, lim_mid, _, _ = margin(mid)
            if m_mid >= 0:
                lo = mid
            else:
                hi, lim = mid, lim_mid
            if hi - lo < 2e-3 * top:
                break
        torque[i], limit[i] = lo, lim
        _, _, t_lo, grp = margin(lo)
        if solver.mag is not None and not solver.runaway(t_lo):
            solver.mag.seen(solver.magnet_temp(t_lo, grp) or solver.mag.t_ref)
        t_w[i] = max(v for k, v in t_lo.items() if grp.get(k) in WINDING_GROUPS)
        t_m[i] = max((v for k, v in t_lo.items() if grp.get(k) in MAGNET_GROUPS), default=np.nan)
    p_s1 = torque * speeds * math.pi / 30 / 1e3
    return {"speed": speeds, "torque": torque, "envelope": env, "limit": limit, "power": p_s1,
            "t_winding": t_w, "t_magnet": t_m}


def _hotspot_factor(solver: Solver) -> dict:
    """Ratio (hot spot − mean)/(mean − coolant) of the regions at the operating point (FE section), applied to the
    rise of the region mean in the S1 / peak searches – 0 without the FE section."""
    return getattr(solver, "_hs_factor", {})


def _margins_hot(solver: Solver, temps: dict, groups: dict, hs: dict) -> dict:
    """:meth:`Solver.margins` less the hot spots' excess (factors ``hs``)."""
    m = solver.margins(temps, groups)
    return m if solver.runaway(temps) else {k: v - hs.get(k, 0.0) * _rise(temps, groups, k, solver)
                                            for k, v in m.items()}


def _rise(temps: dict, groups: dict, key: str, solver: Solver) -> float:
    grp = {"winding": WINDING_GROUPS, "field": FIELD_GROUPS, "magnets": MAGNET_GROUPS}[key]
    vals = [t for n, t in temps.items() if groups.get(n) in grp] + [v for g, v in end_winding_apex(temps).items()
                                                                    if g in grp]
    ref = float(solver.ts.cool["th_j_inlet"]) if solver.ts.cool["th_jacket"] else float(solver.ts.cool["th_ambient"])
    return max(vals) - ref if vals else 0.0


def calibrate_hotspots(solver: Solver, op: OperatingTemps) -> None:
    """Hot-spot factors from an operating point with its FE fields (see :func:`_hotspot_factor`)."""
    if not op.hotspots:
        return
    f = {}
    for key, region, grp in (("winding", "winding", WINDING_GROUPS), ("field", "field", FIELD_GROUPS),
                             ("magnets", "magnets", MAGNET_GROUPS)):
        if region in op.hotspots:
            rise = _rise(op.temps, op.groups, key, solver)
            if rise > 1.0:
                # the limits compare the hottest node / end-winding apex of the group: only the FE hot spot's excess
                # over that counts (an end winding hotter than the slot hot spot leaves none)
                ref = float(solver.ts.cool["th_j_inlet"]) if solver.ts.cool["th_jacket"] \
                    else float(solver.ts.cool["th_ambient"])
                f[key] = max(op.hotspots[region] - (ref + rise), 0.0) / rise
    solver._hs_factor = f


# ---------------------------------------------------------------------------------------------------- transients
def transient(solver: Solver, times: np.ndarray, speeds: np.ndarray, losses: list[dict], t0: dict | float,
              record=None, stop=None, torques=None) -> dict:
    """Temperatures along samples (piecewise constant operating points between them, exact steps). ``torques``
    (coupling both ways): the losses of every step at the magnet temperature of its start."""
    times = np.asarray(times, float)
    groups = None
    if isinstance(t0, (int, float)):
        net, _ = solver.network(speeds[0], losses[0], None)
        groups = net.groups
        temps = initial_state(solver, net, float(t0))
    else:
        temps = dict(t0)
    rec = {}
    out_t = [times[0]]
    names, lost = record, False
    for i in range(len(times) - 1):
        h = times[i + 1] - times[i]
        loss = losses[i] if torques is None else solver.coupled(losses[i], speeds[i], torques[i], temps, groups)
        net, _ = solver.network(speeds[i], loss, temps)
        groups = net.groups
        if names is None:
            names = list(net.names)
        if i == 0:
            for n in names:
                rec[n] = [temps.get(n, np.nan)]
        if h > 0 and not lost:
            with np.errstate(all="ignore"):
                temps = net.step(temps, h)
            top = max(temps.values())
            if not top <= T_CEILING:  # (also NaN) the losses exceed what the cooling takes away: no values from here
                lost, temps = True, dict.fromkeys(temps, float("nan"))
        for n in names:
            rec[n].append(temps.get(n, np.nan))
        out_t.append(times[i + 1])
        if stop is not None and stop(temps, net.groups):
            break
    groups = dict(net.groups) if len(times) > 1 else {}
    return {"time": np.asarray(out_t), "temps": {n: np.asarray(v) for n, v in rec.items()}, "groups": groups,
            "final": temps}


def initial_state(solver: Solver, net, t0: float) -> dict:
    """Every node at ``t0``, the coolants at their inlet temperature (a machine at rest, the coolant conditioned)."""
    c = solver.ts.cool
    inlet = {"jacket": float(c["th_j_inlet"]), "oil": float(c["th_oil_inlet"]),
             "shaft coolant": float(c["th_s_inlet"])}
    return {n: inlet.get(n.split(".")[0], t0) if net.groups.get(n) == "coolant" else t0 for n in net.names}


def peak_durations(solver: Solver, maps: MapLosses, s1: dict, speed: float, n_levels: int = 8,
                   t_max: float = 3600.0) -> dict:
    """Time to the first limit at torques between S1 and the envelope at ``speed``: from cold (the initial temperature
    of the Thermal card everywhere, coolant at its inlet) and from hot (steady state at the S1 torque)."""
    env = float(np.nan_to_num(maps.envelope(speed))[0])
    if solver.mag is not None:
        env = min(env, float(solver.mag.envelope(speed)[0]))
    t_s1 = float(np.interp(speed, s1["speed"], s1["torque"]))
    torques = np.linspace(t_s1 + (env - t_s1) / n_levels, env, n_levels) if env > t_s1 else np.array([env])
    t_init = float(solver.ts.ana.get("th_t0", 40.0))
    hs = _hotspot_factor(solver)

    def violated(temps, groups):
        return any(v < 0 for v in _margins_hot(solver, temps, groups, hs).values())

    _, hot, _, _ = solver.steady_at(speed, maps(speed, t_s1)[0], t_s1)
    res = {"speed": speed, "torque": torques, "s1": t_s1, "envelope": env}
    for label, start in (("cold", t_init), ("hot", hot)):
        dur = np.full(len(torques), np.inf)
        for j, tq in enumerate(torques):
            base = maps(speed, tq)[0]
            net, _ = solver.network(speed, base, None if isinstance(start, float) else start)
            temps = initial_state(solver, net, start) if isinstance(start, float) else dict(start)
            groups = net.groups
            if violated(temps, net.groups):
                dur[j] = 0.0
                continue
            # geometric time steps, then bisection in the step that crosses the limit
            t, h = 0.0, 0.5
            while t < t_max:
                loss = solver.coupled(base, speed, tq, temps, groups)
                net, _ = solver.network(speed, loss, temps)
                nxt = net.step(temps, h)
                if violated(nxt, net.groups):
                    lo, hi = 0.0, h
                    for _ in range(12):
                        mid = 0.5 * (lo + hi)
                        if violated(net.step(temps, mid), net.groups):
                            hi = mid
                        else:
                            lo = mid
                    dur[j] = t + 0.5 * (lo + hi)
                    break
                temps, t = nxt, t + h
                h = min(h * 1.5, 60.0)
        res[f"t_{label}"] = dur
    return res


def profile_transient(solver: Solver, profile, plosses, demag=None) -> dict:
    """The transient along a load profile with its losses (``ProfileResult``); the magnet temperature against its
    limit and, with the critical current (demagnetisation analysis), the demagnetisation reserve
    I_crit(T_magnet(t)) / |i(t)| (> 1: no irreversible demagnetisation)."""
    time = np.asarray(profile.time, float)
    speed = np.abs(np.asarray(profile.speed_rpm, float))
    ls = plosses.losses
    share, _ = teeth_share(None, solver.ts)
    p_fe = np.nan_to_num(ls["p_fe"])
    # the stator / rotor split of the iron losses along the profile is not kept by the profile evaluation: the map
    # at the samples gives it
    fe_stator = getattr(plosses, "p_fe_stator", None)
    fe_stator = 0.8 * p_fe if fe_stator is None else np.clip(np.nan_to_num(fe_stator), 0.0, p_fe)
    losses = []
    for i in range(len(time)):
        fe_st = float(fe_stator[i])
        losses.append({"p_cu": float(np.nan_to_num(ls["p_cu"][i])), "p_field": float(np.nan_to_num(ls["p_field"][i])),
                       "p_fe_teeth": share * fe_st, "p_fe_yoke": (1 - share) * fe_st,
                       "p_fe_rot": p_fe[i] - fe_st, "p_pm": float(np.nan_to_num(ls["p_pm"][i])),
                       "p_sleeve": float(np.nan_to_num(ls["p_sleeve"][i])),
                       "p_wedge": float(np.nan_to_num(ls["p_wedge"][i]))})
    t0 = float(solver.ts.ana.get("th_t0", 40.0))
    tq = np.nan_to_num(np.asarray(getattr(plosses, "torque", np.zeros(len(time))), float))
    tr = transient(solver, time, speed, losses, t0, torques=tq if solver.mag is not None else None)
    g = tr["groups"]
    pick = lambda groups: np.max([v for n, v in tr["temps"].items() if g.get(n) in groups], axis=0) \
        if any(g.get(n) in groups for n in tr["temps"]) else None
    out = {"time": tr["time"], "temps": tr["temps"], "groups": g, "winding": pick(WINDING_GROUPS),
           "field": pick(FIELD_GROUPS), "magnet": pick(MAGNET_GROUPS), "housing": pick(("housing",)),
           "coolant": pick(("coolant",)), "rotor": pick(("rotor_iron",)), "limits": dict(solver.limits)}
    cur = np.abs(np.nan_to_num(np.asarray(plosses.current, float)))
    if solver.mag is not None:  # the current at the magnet temperature (mean of the magnets) of every sample
        mags = [v for n, v in tr["temps"].items() if g.get(n) in MAGNET_GROUPS]
        if mags:
            t_mean = np.mean(mags, axis=0)
            m = min(len(t_mean), len(cur))
            cur = cur.copy()
            for i in range(m):
                if cur[i] > 0:
                    cur[i] = max(cur[i] + solver.mag.delta(speed[i], tq[i], float(t_mean[i]))["current"], 0.0)
    out["current"] = cur
    if out["magnet"] is not None and demag is not None:
        out["reserve"] = demag_reserve(demag, out["magnet"], cur)
    return out


# the quantities of the graph "Thermal: temperatures along the load profile" (key of profile_transient -> export key,
# label, unit), in its order
CYCLE_SERIES = (("winding", "T_winding", "Winding temperature (hottest node)", "°C"),
                ("field", "T_field", "Field winding temperature", "°C"),
                ("magnet", "T_magnet", "Magnet temperature", "°C"),
                ("rotor", "T_rotor", "Rotor iron temperature", "°C"),
                ("housing", "T_housing", "Housing temperature", "°C"),
                ("coolant", "T_coolant", "Coolant temperature", "°C"),
                ("reserve", "demag_reserve", "Demagnetisation reserve I_crit(T_magnet) / |i|", "-"))


def cycle_series(cycle) -> dict | None:
    """The temperatures along the load profile (``profile_transient``) as quantities of the load-profile export
    (``loadprofile.export_quantities(..., extra=…)``): key -> (label, unit, values at every sample); the
    demagnetisation reserve without a current (infinite) empty. None without the thermal load profile."""
    if not cycle:
        return None
    out = {}
    for src, key, label, unit in CYCLE_SERIES:
        v = cycle.get(src)
        if v is not None:
            v = np.asarray(v, dtype=float)
            out[key] = (label, unit, np.where(np.isfinite(v), v, np.nan))
    return out or None


def demag_reserve(demag, t_magnet: np.ndarray, current: np.ndarray):
    """I_crit(T_magnet) / |i| along the profile from the critical current over the magnet temperature (the most
    critical load case of the demagnetisation analysis); None without it."""
    cases = getattr(demag, "cases", None) or []
    best = None
    for c in cases:
        temps = np.asarray(getattr(c, "temps", []), float)
        crit = np.asarray(getattr(c, "crit_curve", []), float)
        ok = np.isfinite(crit)
        if ok.sum() < 2:
            continue
        i_crit = np.interp(t_magnet, temps[ok], crit[ok])
        r = np.divide(i_crit, current, out=np.full(len(current), np.inf), where=current > 1e-9)
        best = r if best is None else np.minimum(best, r)
    return best
